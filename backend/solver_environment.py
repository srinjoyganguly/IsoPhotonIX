"""Select an explicitly configured native worker in the local IsoPhotonIX state."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import math
import stat
import tempfile
import os
import re
from pathlib import Path
import sys


def worker_guard(solver, device):
    # The Meep adapter owns its lock to protect direct calls as well as workers.
    if device == "gpu" and solver != "meep" and sys.platform.startswith("linux"):
        return native_gpu_lock()
    return nullcontext()


@contextmanager
def native_gpu_lock():
    """Use the same private per-user lock as the native NVIDIA campaigns."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This Meep CUDA worker requires Linux or WSL2.")
    import fcntl
    override = os.getenv("PHOTONICS_GPU_LOCK")
    if override:
        path = Path(override).expanduser()
    else:
        runtime = os.getenv("XDG_RUNTIME_DIR")
        fallback = Path(tempfile.gettempdir())/f"photonics-workbench-{os.getuid()}"
        for parent in ([Path(runtime),fallback] if runtime else [fallback]):
            if parent == fallback:
                parent.mkdir(mode=0o700, exist_ok=True)
            if (parent.is_dir() and not parent.is_symlink() and parent.stat().st_uid==os.getuid()
                    and not parent.stat().st_mode & 0o077):
                path = parent/"photonics-workbench-gpu.lock"
                break
        else:
            raise PermissionError("A private GPU lock directory is required.")
    info = path.parent.lstat()
    if (not path.is_absolute() or not stat.S_ISDIR(info.st_mode) or
            info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise PermissionError("Choose an absolute GPU lock in a private directory.")
    fd = os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise PermissionError("Invalid GPU lock.")
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("NVIDIA GPU is busy. Refresh after the current job finishes.") from exc
        yield
    finally:
        os.close(fd)


def meep_volume_supported(config):
    """Explicitly limit the GPU volume to a plain finite-height Ey sheet."""
    return (config.get("solver")=="meep" and config.get("schema_version")==2
            and config.get("study_type")=="waveguide-3d" and not config.get("experiment")
            and not config.get("sheet_source") and not config.get("sheet_modal_x_um")
            and config.get("sheet_mode_count",1)==1 and config.get("sheet_window_cycles") is None
            and not config.get("sheet_probes_um"))


def meep_volume_steps(resolution, duration_fs):
    """First step reaching PyMeep's run(until=...) stop time from t=0."""
    from ctypes import c_float

    # Simulation._run_until compares binary32 round_time() in units of µm/c.
    # At ≤52 cells/µm and ≤150 fs, rounding shifts a boundary by <0.001
    # step. Only the nearest step or its successor can be first to reach it.
    dt, stop = .5 / resolution, duration_fs * .299792458
    nearest = round(stop / dt)
    return nearest + int(c_float(nearest * dt).value < stop)


SMALL_CELLS = 1_200_000
SMALL_UPDATES = 1_200_000_000
CUDA_CELLS = 4_194_304
CUDA_STEPS = 1152
CUDA_AXES = (256, 160, 160)
CUDA_FREE_MIB = {"host": 8192, "device": 8192, "disk": 1024}


# Measured CPU/CUDA controls in docs/verification/meep-dense-standalone.json.gz.
# These are individual presets, never global axis, cell or time budgets.
DENSE_GUIDES = {36: (288, 144, 144), 40: (320, 160, 160)}
# The 4.5 µm domain has separately measured side clearances and a wider substrate.
BUFFER_GUIDES = {36: (288, 162, 144), 40: (320, 180, 160)}
# The 52-cell starter has a different stopping request. 60 fs gives 1,871 steps.
FINE_GRID = (416, 208, 208)
FINE_DURATION_FS = 18 / .299792458
FINE_DEVICE_MIB = 2 * 4096  # Twice the acceptance ceiling, before runtime and reserve.
DENSE_ERROR = ("Above 32 cells/µm use the unmodified Meep NVIDIA guide starter with its "
               "default Ey sheet, 1.55 µm wavelength and 0.75 µm PML. Choose 36 or 40 at "
               "60 fs on either width, or the 52 preset at 60.04153713566737 fs on the 4 µm width.")


# Repeat the measured queue floors under the native lock even for detached
# study exports. The solver calls check_cuda_capacity with the output path only.
_RESERVED_MIB = {(288,162,144): dict(host=8522,device=9482,disk=1024),
                 (320,180,160): dict(host=11570,device=12530,disk=1250),
                 FINE_GRID: dict(host=22290,device=11520,disk=4096)}
_worker_grid = ContextVar("meep_worker_grid", default=None)


def requires_guide_reservation(grid):
    return grid in _RESERVED_MIB


def guide_free_mib(grid):
    """Minimum recorded by the original qualification for each grid."""
    return dict(_RESERVED_MIB.get(grid, CUDA_FREE_MIB))


# The first narrow guides historically enforced these larger reserves in the
# queue alone. Repeat them under lock for new launches, including exports.
_DENSE_START = {DENSE_GUIDES[36]: dict(host=8192,device=8570,disk=1024),
                DENSE_GUIDES[40]: dict(host=10320,device=11280,disk=1112)}


def launch_free_mib(grid):
    return dict(_DENSE_START[grid]) if grid in _DENSE_START else guide_free_mib(grid)


@contextmanager
def guide_reservation(grid):
    token = _worker_grid.set(grid)
    try:
        yield
    finally:
        _worker_grid.reset(token)


def dense_settings(config):
    """Check the target and settings even before a project has supplied the solids."""
    r = config.get("resolution", 0)
    if r <= 32:
        return False
    duration = FINE_DURATION_FS if r == 52 else 60
    if (type(r) is not int or r not in (*DENSE_GUIDES,52) or config.get("device") != "gpu"
            or not meep_volume_supported(config) or config.get("duration_fs") != duration
            or config.get("wavelength_um") != 1.55 or config.get("pml_um") != .75
            or config.get("cladding_index") != 1 or type(config.get("cladding_index")) is bool
            or config.get("sheet_source") is not None or config.get("experiment") is not None
            or config.get("sheet_modal_x_um", []) != [] or config.get("sheet_probes_um", []) != []
            or type(config.get("sheet_mode_count", 1)) is not int):
        raise ValueError(DENSE_ERROR)
    return True


def dense_grid(config):
    geometry = config.get("geometry") or {}
    solids = geometry.get("objects", [])
    width = (geometry.get("domain") or {}).get("y")
    if width not in (4, 4.5) or geometry["domain"] != dict(x=8, y=width, z=4) or len(solids) != 2:
        raise ValueError(DENSE_ERROR)
    expected = {"substrate": ((8,width,1.75), -1.125, 1.44), "core": ((8,.75,.5), 0., 2.)}
    for obj in solids:
        spec = expected.pop(obj.get("id"), None)
        if spec is None or obj.get("kind") != "box" or obj.get("rotation_deg") != 0:
            raise ValueError(DENSE_ERROR)
        size, z, index = spec
        if (obj.get("position") != dict(x=0,y=0,z=z) or obj.get("size") != dict(zip("xyz",size))
                or obj.get("refractive_index") != index):
            raise ValueError(DENSE_ERROR)
    if config["resolution"] == 52:
        if width != 4:
            raise ValueError(DENSE_ERROR)
        return FINE_GRID
    return (BUFFER_GUIDES if width == 4.5 else DENSE_GUIDES)[config["resolution"]]


def extended_grid(config):
    """Native adapter entry. Enforce the matching per-preset worker reservation."""
    grid = planned_grid(config)
    if (requires_guide_reservation(grid) or grid in _DENSE_START) and _worker_grid.get() != grid:
        raise ValueError("Use the study worker for this guide so its memory limits are enforced.")
    return grid


def planned_grid(config):
    """Return the permitted large XYZ grid, or None for the ordinary volume budget."""
    if config.get("study_type") == "waveguide-3d" and dense_settings(config):
        return dense_grid(config)
    if config.get("device") != "gpu" or not meep_volume_supported(config):
        return None
    resolution = config["resolution"]
    counts = [config["geometry"]["domain"][a]*resolution for a in "xyz"]
    grid = tuple(round(x) for x in counts)
    steps = meep_volume_steps(resolution, config["duration_fs"])
    cells = math.prod(grid)
    if cells <= SMALL_CELLS:
        if cells*steps > SMALL_UPDATES:
            raise ValueError("The requested grid × time steps exceeds the bounded local study budget.")
        return None
    if any(abs(x-n)>1e-10 for x,n in zip(counts,grid)):
        raise ValueError("Choose integer domain cell counts along all axes for Meep CUDA.")
    if cells > CUDA_CELLS or any(n < 1 or n > limit for n,limit in zip(grid,CUDA_AXES)):
        raise ValueError("Large Meep CUDA guides allow up to 4,194,304 cells and X/Y/Z up to 256/160/160.")
    if steps > CUDA_STEPS or steps < 1:
        raise ValueError("Large Meep CUDA guides allow up to 1,152 time steps. Reduce duration or resolution.")
    return grid


def host_memory_bytes(*, use_cgroups=True):
    """Return effective total and current headroom, including ancestor memory limits."""
    lines = Path("/proc/meminfo").read_text().splitlines()
    def read(name):
        line, = (s for s in lines if s.startswith(name + ":"))
        _, count, unit = line.split()
        if unit != "kB":
            raise ValueError("Missing host memory units")
        return int(count)*1024
    total, available = read("MemTotal"), read("MemAvailable")
    # Include every finite ancestor of the process's cgroup v2, including containers.
    root = Path("/sys/fs/cgroup")
    if use_cgroups and (root/"cgroup.controllers").exists():
        path, = (s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::/"))
        if ".." in Path(path).parts:
            raise ValueError("Unknown memory cgroup")
        group = root/path.lstrip("/")
        while True:
            group.stat()
            maximum = group/"memory.max"
            if maximum.exists():
                limit = maximum.read_text().strip()
                if limit != "max":
                    total = min(total, int(limit))
                    available = min(available, int(limit)-int((group/"memory.current").read_text()))
            if group == root:
                break
            group = group.parent
    return total, max(0, available)


def available_host_bytes():
    return host_memory_bytes()[1]


def _sufficient(readings, limits):
    return isinstance(readings,dict) and all(type(readings.get(k)) is int and readings[k]>=n
                                             for k,n in limits.items())


def capacity_ok(readings, grid=None):
    return _sufficient(readings, guide_free_mib(grid))


def check_cuda_capacity(output):
    """Sample headroom under the per-user lock immediately before the large allocation."""
    import shutil
    import subprocess

    try:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        row, = subprocess.check_output([smi,"--query-gpu=memory.total,memory.free",
                                        "--format=csv,noheader,nounits"],text=True,timeout=5).splitlines()
        total, free = map(int,row.split(","))
        if not 0 <= free <= total:
            raise ValueError("Invalid free memory")
        readings = dict(device=free,host=available_host_bytes()//2**20,
                        disk=shutil.disk_usage(output).free//2**20)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Could not verify free memory for one NVIDIA GPU, host RAM and output disk.") from exc
    grid = _worker_grid.get()
    limits = launch_free_mib(grid)
    if not _sufficient(readings, limits):
        raise RuntimeError(f"Large Meep guide requires free MiB {limits}. Observed {readings}.")
    return readings


def meep_volume_clock_matches(config, metadata):
    """Check both the rounded stopping rule and the binary64 elapsed time."""
    resolution, duration = config.get("resolution"), config.get("duration_fs")
    steps = metadata.get("time_steps")
    step_fs, elapsed = metadata.get("time_step_fs"), metadata.get("actual_duration_fs")
    if any(type(n) is not int or n <= 0 for n in (resolution, steps)):
        return False
    try:
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (duration, step_fs, elapsed)):
            return False
        dt = .5 / resolution / .299792458
        return (steps == meep_volume_steps(resolution,duration)
                and math.isclose(step_fs, dt, rel_tol=1e-12)
                and math.isclose(elapsed, steps * dt, rel_tol=1e-12))
    except OverflowError:
        return False


def _buffer_guide_record(metadata, resolution, grid):
    """Reserved volumes require a native timing record and matching sample axes."""
    t = metadata.get("performance")
    if not isinstance(t, dict):
        return False
    for name in ("synchronized_step_seconds","cuda_event_elapsed_seconds","dt_seconds","simulated_time_fs"):
        v = t.get(name)
        if type(v) not in (float,int) or not 0 < v < math.inf:
            return False
    return (metadata.get("field_component")=="Ey" and metadata.get("field_components")==["Ex","Ey","Ez"]
            and t.get("spacing_um")==metadata.get("grid_spacing_um")==1/resolution
            and t.get("grid_shape")==list(grid) and t.get("cells")==math.prod(grid)
            and t.get("pml_cells")==3*resolution/4 and t.get("steps")==36*resolution
            and type(t.get("step_batches")) is int and t["step_batches"]==1
            and t.get("platform")=="gpu" and t.get("device")=="cuda:0"
            and t.get("device_kind")==metadata.get("device_name")
            and isinstance(t.get("acquisition_id"),str) and bool(t["acquisition_id"].strip())
            and math.isclose(t["dt_seconds"],.5/resolution/.299792458*1e-15,rel_tol=1e-12)
            and math.isclose(t["simulated_time_fs"],18/.299792458,rel_tol=1e-12))


def native_target_matches(config, metadata):
    """Accept the native adapter's recorded target and reject inconsistent explicit claims."""
    solver=config['solver']
    device=config['device']
    if config.get("study_type") == "waveguide-3d":
        try:
            if dense_settings(config):
                grid = dense_grid(config)
                expected = dict(component="Ey", x_um=-2.75, y_um=0., z_um=0., width_um=.75,
                                height_um=.5, wavelength_um=1.55, amplitude=1., startup_periods=4,
                                temporal_profile="-cos(2*pi*t/T) * clip(t/(4*T),0,1)")
                source = metadata.get("source")
                if (not isinstance(source, dict) or any(source.get(k) != v or type(source.get(k)) is bool
                        for k,v in expected.items())
                        or metadata.get("field_shape") != list(reversed(grid))
                        or metadata.get("courant_factor") != .5
                        or metadata.get("boundaries") != dict(x="PML both faces",y="PML both faces",
                                                              z="PML both faces",pml_um=.75)):
                    return False
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
    for key in ('device','requested_device'):
        if key in metadata and metadata[key]!=device:
            return False
    for key in ("solver","requested_solver"):
        if key in metadata and str(metadata[key]).casefold()!=solver.casefold():
            return False
    actual=metadata.get('actual_device')
    if not isinstance(actual,str):
        return False
    label=actual.casefold().split(' / ',1)[0]
    if device=='cpu':
        if solver=="meep" and "meep_backend" in metadata:
            return False
        return re.fullmatch(r'cpu(?::[0-9]+)?',label) is not None
    if device!='gpu':
        return False
    if solver == "meep":
        stats = metadata.get("meep_backend")
        slab = config.get("schema_version")==1 and "study_type" not in config and metadata.get("dimensions")!="3D"
        volume = (meep_volume_supported(config) and metadata.get("dimensions")=="3D"
                  and meep_volume_clock_matches(config, metadata)
                  and isinstance(metadata.get("grid_shape"),list) and len(metadata["grid_shape"])==3
                  and all(type(n) is int and n>0 for n in metadata["grid_shape"]))
        if volume and "geometry" in config:
            try:
                domain = config["geometry"]["domain"]
                volume = metadata["grid_shape"] == [round(domain[a]*config["resolution"]) for a in "xyz"]
                grid = planned_grid(config)
                if requires_guide_reservation(grid) and not _buffer_guide_record(metadata, config["resolution"], grid):
                    return False
                if grid:
                    volume = (volume and capacity_ok(metadata.get("free_mib"), grid)
                              and isinstance(metadata.get("versions"),dict)
                              and metadata["versions"].get("meep") == "1.37.0"
                              and isinstance(stats,dict) and stats.get("uploads")==stats.get("downloads")==1)
            except (KeyError, TypeError, ValueError, OverflowError):
                return False
        return ((slab or volume) and actual == "cuda:0"
                and isinstance(stats,dict)
                and all(type(stats.get(k)) is int and stats[k]>=0 for k in ("uploads","downloads","processes"))
                and stats.get("name") == "cuda"
                and stats.get("allow_cpu_fallback") is False
                and type(stats.get("fallback_steps")) is int and stats["fallback_steps"] == 0
                and type(stats.get("backend_steps")) is int and stats["backend_steps"] > 0
                and type(metadata.get("time_steps")) is int and metadata["time_steps"] == stats["backend_steps"]
                and stats.get("precision")=="double" and stats.get("processes")==1
                and "NVIDIA" in str(metadata.get("device_name","")).upper())
    if solver=='angular-spectrum':
        return actual.startswith('NVIDIA ') and len(actual.strip())>6
    return re.fullmatch(r'(?:cuda|gpu)(?::[0-9]+)?',label) is not None


def default_user_state():
    base = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share')
    selected = os.environ.get('ISOPHOTONIX_DATA_DIR') or os.environ.get('PHOTONICS_DATA_DIR')
    if selected:
        return Path(selected).expanduser()
    current, previous = base / 'isophotonix', base / 'photonics-workbench'
    return previous if previous.is_dir() and not current.exists() else current


def solver_interpreter(solver, device, data_dir):
    if solver not in ('meep','fdtdx','beamz','mpb','fourier-modal','angular-spectrum','eigenmode-expansion','vector-eme','electrostatic-fvm','fdfd'):
        raise ValueError('Unknown native solver.')
    if device is not None and device not in ('cpu','gpu'):
        raise ValueError('Choose CPU or NVIDIA GPU explicitly.')
    if solver=='meep' and device=='gpu':
        # Never use the CPU profile or the controller Python for this request.
        override = os.environ.get("MEEP_GPU_PYTHON")
        if override:
            return override
        directory = Path(data_dir)/".local"
        registry = directory/"runtime.json"
        profile = json.loads(registry.read_text()).get("meep_gpu_python") if registry.is_file() else None
        if profile:
            return profile
        isolated = directory/"meep-cuda/bin/python"
        if isolated.is_file():
            return str(isolated)
        raise ValueError("Set MEEP_GPU_PYTHON to a CUDA-enabled Meep 1.37 worker for the slab or straight guide.")
    if solver=='fourier-modal' and device is None:
        raise ValueError('Choose CPU or NVIDIA GPU for Fourier propagation.')
    if solver=='angular-spectrum':
        if device=='cpu':return os.environ.get('ISOPHOTONIX_WAVE_CPU_PYTHON') or sys.executable
        if device=='gpu':return solver_interpreter('fdtdx','gpu',data_dir)
        raise ValueError('Choose CPU or NVIDIA GPU for scalar wave optics.')
    if solver=='fdfd':
        if device!='cpu':raise ValueError('The finite-difference frequency-domain solver requires explicit CPU selection.')
        return os.environ.get('ISOPHOTONIX_FDFD_PYTHON') or solver_interpreter('meep','cpu',data_dir)
    if solver == 'electrostatic-fvm':
        if device != 'cpu':
            raise ValueError('The electrostatic finite-volume solver requires an explicit CPU target.')
        return os.environ.get('ISOPHOTONIX_ELECTROSTATIC_PYTHON') or solver_interpreter('meep', 'cpu', data_dir)
    if solver=='vector-eme':
        if device!='cpu':raise ValueError('Full-vector eigenmode expansion requires an explicit CPU.')
        return os.environ.get('ISOPHOTONIX_VECTOR_EME_PYTHON') or solver_interpreter('mpb','cpu',data_dir)
    if solver=='eigenmode-expansion':
        if device!='cpu':raise ValueError('Finite-wall TE mode matching requires CPU.')
        return os.environ.get('ISOPHOTONIX_EME_PYTHON') or sys.executable
    if solver=='mpb':
        if device!='cpu':raise ValueError('MPB slab modes require CPU.')
        return os.environ.get('MPB_PYTHON') or solver_interpreter('meep','cpu',data_dir)
    if solver == 'fourier-modal':
        return (os.environ.get('ISOPHOTONIX_PERIODIC_CPU_PYTHON') or sys.executable) if device == 'cpu' else solver_interpreter('fdtdx', 'gpu', data_dir)
    override = os.environ.get(f'{solver.upper()}_PYTHON')
    if override:
        return override
    state = Path(data_dir) / '.local'
    registry = state / 'runtime.json'
    settings = json.loads(registry.read_text()) if registry.exists() else {}
    candidates = []
    if solver in ('fdtdx', 'beamz') and device in ('cpu', 'gpu'):
        candidates.append(f'{solver}_{device}_python')
    candidates.append(f'{solver}_python')
    if solver == 'fdtdx' and device == 'cpu':
        # A managed CUDA installation also proves its CPU execution path.
        candidates.append('fdtdx_gpu_python')
    for key in candidates:
        if settings.get(key):
            return settings[key]
    if solver == 'beamz':
        return sys.executable
    legacy = state / ('meep-conda' if solver == 'meep' else 'fdtdx-env') / 'bin/python'
    return str(legacy) if legacy.exists() else sys.executable
