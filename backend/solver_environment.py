"""Select an explicitly configured native worker in the local IsoPhotonIX state."""
from contextlib import contextmanager, nullcontext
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
    # At ≤32 cells/µm and ≤150 fs, rounding shifts a boundary by <0.001
    # step. Only the nearest step or its successor can be first to reach it.
    dt, stop = .5 / resolution, duration_fs * .299792458
    nearest = round(stop / dt)
    return nearest + int(c_float(nearest * dt).value < stop)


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


def native_target_matches(config, metadata):
    """Accept the native adapter's recorded target and reject inconsistent explicit claims."""
    solver=config['solver']
    device=config['device']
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
