"""Executed in the chosen solver interpreter; deliberately independent of FastAPI."""
import importlib.metadata
import json
import sys


def probe(solver, target):
    if solver == 'fourier-modal':
        if target == 'cpu':
            import numpy as np
            if not np.allclose(np.linalg.solve([[2.,0.],[0.,3.]],[2.,3.]),[1.,1.]):
                raise RuntimeError('Native spectral linear algebra probe failed.')
            return {'version':np.__version__,'device_name':'CPU / NumPy','actual_platform':'cpu'}
        import jax
        import jax.numpy as jnp
        device=jax.devices('cuda')[0]
        with jax.enable_x64(),jax.default_device(device):
            answer=jnp.linalg.solve(jnp.diag(jnp.array([2.,3.])),jnp.array([2.,3.])).block_until_ready()
        if answer.devices()!={device} or device.platform!='gpu' or list(answer)!=[1.,1.]:
            raise RuntimeError('The complex128-capable NVIDIA linear solve is unavailable.')
        return {'version':jax.__version__,'device_name':device.device_kind,'actual_platform':'gpu'}
    if solver=='beamz':
        if target not in ('cpu','gpu'):raise ValueError('Select a supported BeamZ execution target.')
        import beamz
        import jax
        import jax.numpy as jnp
        device=jax.devices('cuda' if target=='gpu' else 'cpu')[0]
        if device.platform!=target or (target=='gpu' and 'NVIDIA' not in device.device_kind.upper()):raise ValueError('Requested BeamZ target unavailable.')
        with jax.default_device(device):
            value=jnp.array([2.])*jnp.array([3.]);value.block_until_ready()
        if value.device!=device or float(value[0])!=6.:raise ValueError('BeamZ JAX field placement failed.')
        return {'version':importlib.metadata.version('beamz'),'device_name':device.device_kind+' / BeamZ JAX','actual_platform':device.platform}
    if solver=='mpb':
        if target!='cpu':raise ValueError('MPB slab modes require CPU.')
        import meep as mp
        from meep import mpb
        mpb.verbosity(0)
        ms=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,1,0)),k_points=[mp.Vector3(.2)],num_bands=1,resolution=8)
        ms.run_parity(mp.ODD_Z,True)
        if abs(ms.freqs[0]-.2)>1e-6:raise ValueError('Uniform-medium MPB dispersion check failed.')
        return {'version':'.'.join(map(str,mpb.__version__)),'device_name':'CPU / MPB','actual_platform':'cpu'}
    if solver == "meep":
        if target != "cpu":
            raise RuntimeError("Meep GPU is unsupported.")
        import meep
        return {"version": meep.__version__, "device_name": "CPU", "actual_platform": "cpu"}
    import jax
    import jax.numpy as jnp
    import fdtdx
    expected = "gpu" if target == "gpu" else "cpu"
    devices = jax.devices(expected)
    if not devices or devices[0].platform != expected:
        raise RuntimeError(f"Requested {expected} device did not initialize.")
    with jax.default_device(devices[0]):
        value = jax.jit(lambda x: x*x+1)(jnp.array([2.0])).block_until_ready()
    if any(d.platform != expected for d in value.devices()):
        raise RuntimeError("Probe executed on a different device; fallback refused.")
    return {"version": importlib.metadata.version("fdtdx"), "jax_version": jax.__version__,
            "device_name": getattr(devices[0], "device_kind", str(devices[0])), "actual_platform": devices[0].platform}


if __name__ == "__main__":
    try:
        result = {"available": True, **probe(*sys.argv[1:3])}
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        if sys.argv[1:3] == ["fdtdx", "gpu"]:
            detail = "CUDA could not initialize. Check JAX/CUDA packages, the NVIDIA driver, and WSL GPU access. No CPU fallback was attempted. " + detail
        result = {"available": False, "reason": detail}
    print("PROBE_JSON="+json.dumps(result))
