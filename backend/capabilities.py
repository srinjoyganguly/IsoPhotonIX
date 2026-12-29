import json
import math
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .runtime import ROOT, clean_log, interpreter, worker_env

_cache = None
_checked = 0.0
_lock = threading.Lock()
_TARGETS=(("meep","cpu"),("fdtdx","cpu"),("fdtdx","gpu"),("meep","gpu"))
_target_locks={key:threading.Lock() for key in (*_TARGETS,('fourier-modal','cpu'),('fourier-modal','gpu'),('mpb','cpu'),('eigenmode-expansion','cpu'),('vector-eme','cpu'),('electrostatic-fvm','cpu'),('fdfd','cpu'),('beamz','cpu'),('beamz','gpu'),('angular-spectrum','cpu'),('angular-spectrum','gpu'))}
_target_cache={}
_gpu_probe_lock = threading.Lock()



def _probe(target):
    solver, device = target
    base = {"solver": solver, "device": device, "available": False}
    # JAX and FDTDX can take more than a minute to initialize when the CPU is
    # simultaneously running simulations. This probe executes one scalar op.
    timeout = 180 if solver == "fdtdx" else 50
    env = {**worker_env(solver, device), "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1"}
    try:
        run = subprocess.run([interpreter(solver, device), "-m", "backend.probe", solver, device],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        lines = [s[11:] for s in run.stdout.splitlines() if s.startswith("PROBE_JSON=")]
        if run.returncode or not lines:
            return {**base, "reason": clean_log((run.stderr or run.stdout)[-1800:]) or "Solver probe failed."}
        result = json.loads(lines[-1])
        if target == ("meep","gpu") and result.get("available"):
            from .solver_environment import native_target_matches
            amplitude = result.get("field_max_abs")
            if (result.get("available") is not True or result.get("actual_platform") != "gpu"
                    or not isinstance(result.get("version"), str) or not result["version"].strip()
                    or type(amplitude) not in (int, float) or not math.isfinite(amplitude) or amplitude <= 0
                    or not native_target_matches(dict(base,schema_version=1),result)):
                return {**base,"reason":"Meep did not verify the CUDA steps and nonzero field."}
            volume = result.get("volume")
            request = dict(base,schema_version=2,study_type="waveguide-3d",resolution=12,duration_fs=20.)
            if isinstance(volume,dict) and volume.get("available") is False:
                result["volume"] = dict(available=False, reason=clean_log(str(volume.get("reason","3D probe failed."))))
            elif (not isinstance(volume,dict) or volume.get("available") is not True
                    or not native_target_matches(request, volume)
                    or volume["grid_shape"] != [72,36,36]
                    or volume.get("device_name") != result.get("device_name")
                    or not isinstance(volume.get("versions"),dict)
                    or volume["versions"].get("meep") != result["version"]
                    or type(volume.get("field_max_abs")) not in (int,float)
                    or not math.isfinite(volume["field_max_abs"]) or volume["field_max_abs"]<=0):
                result["volume"] = dict(available=False,reason="Meep did not verify a 3D CUDA volume.")
        return {**base, **result}
    except subprocess.TimeoutExpired:
        return {**base, "reason": f"The local {solver}/{device} probe did not finish within {timeout} seconds. Retry when the workers are less busy."}
    except FileNotFoundError:
        if target == ("meep","gpu"):
            return {**base,"reason":"Meep CUDA worker not found. Check MEEP_GPU_PYTHON."}
        return {**base, "reason": f"{solver.title()} interpreter not found. Install its documented environment or set {solver.upper()}_PYTHON to its Python executable."}
    except Exception as exc:
        return {**base, "reason": clean_log(str(exc))}


def volume_target(target):
    """The slab probe alone cannot authorise the finite-height study."""
    if not target.get("available"):
        return target
    volume = target.get("volume")
    if not isinstance(volume, dict) or volume.get("available") is not True:
        reason = volume.get("reason") if isinstance(volume, dict) else None
        return dict(target,available=False,reason=reason or "Meep CUDA volume support was not verified.")
    return {**target, **volume}


def _target(key, refresh=False):
    with _target_locks[key]:
        cached=_target_cache.get(key)
        if cached and not refresh and time.monotonic()-cached[0]<60:
            return cached[1]
        if key[1] == "gpu":
            with _gpu_probe_lock:
                measured = _probe(key)
        else:
            measured = _probe(key)
        _target_cache[key]=(time.monotonic(),measured)
        return measured


def capabilities(refresh=False, target=None):
    global _cache, _checked
    if target is not None:
        return {"targets":[_target(target,refresh)]}
    with _lock:
        if _cache is not None and not refresh and time.monotonic()-_checked < 60:
            return _cache
        with ThreadPoolExecutor(max_workers=3) as pool:
            targets = list(pool.map(lambda key:_target(key,refresh),_TARGETS))
        ready = [t for t in targets if t["available"]]
        preferred = next((t for t in ready if t["solver"] == "meep" and t["device"] == "cpu"), next(iter(ready), None))
        recommendation = None
        if preferred:
            fdtdx_ready = any(t["solver"] == "fdtdx" for t in ready)
            alternative = (" FDTDX is an available alternative for explicit JAX execution; select a verified CPU or GPU target below. GPU compilation may outweigh compute savings for this small grid."
                           if fdtdx_ready else " FDTDX is currently unavailable; see its readiness error below.")
            recommendation = {"solver": preferred["solver"], "device": preferred["device"],
                "reason": ("Meep CUDA is available for the 2D slab. Its field probe ran on NVIDIA with CPU fallback disabled."
                if (preferred["solver"],preferred["device"]) == ("meep","gpu") else "Meep CPU is recommended for this small lossless 2D slab: native 2D FDTD, low startup overhead, and an installed CPU backend." + alternative
                if preferred["solver"] == "meep" else "FDTDX is the installed backend for this lossless slab. It uses a three-cell periodic extrusion to model 2D. Select CPU or an individually verified GPU explicitly; compilation can dominate a small run.")}
        _cache = {"targets": targets, "recommendation": recommendation,
                  "note": "Meep CUDA requires a native 2D field probe. JAX targets require a synchronized computation. A solver run is separate evidence."}
        _checked = time.monotonic()
        return _cache
