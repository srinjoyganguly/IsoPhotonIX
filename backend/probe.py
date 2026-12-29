"""Executed in the chosen solver interpreter; deliberately independent of FastAPI."""
import importlib.metadata
import json
import sys


def probe(solver, target):
    if solver=='angular-spectrum':
        import numpy as np
        if target=='cpu':
            x=np.zeros((8,8),dtype=complex);x[3,4]=1j
            if not np.allclose(np.fft.ifft2(np.fft.fft2(x)),x):raise RuntimeError('Local NumPy complex FFT failed.')
            return {'version':np.__version__,'device_name':'CPU / NumPy FFT','actual_platform':'cpu'}
        import jax
        import jax.numpy as jnp
        device=jax.devices('cuda')[0]
        with jax.enable_x64(),jax.default_device(device):
            x=jnp.eye(8,dtype=jnp.complex128)*(1+1j)
            y=jnp.fft.ifft2(jnp.fft.fft2(x)).block_until_ready()
        if y.devices()!={device} or 'NVIDIA' not in device.device_kind.upper() or y.dtype!=np.complex128 or not np.allclose(y,x):
            raise RuntimeError('Native complex128 NVIDIA Fourier transforms are unavailable.')
        return {'version':jax.__version__,'device_name':device.device_kind,'actual_platform':'gpu'}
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
    if solver=='fdfd':
        if target!='cpu':raise ValueError('Choose the CPU frequency-domain worker.')
        import numpy as np
        import scipy
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import spsolve
        system=csc_matrix([[2.+1j,1.],[1.,3.-1j]])
        expected=np.array([1.+.5j,-.3j])
        if not np.allclose(spsolve(system,system@expected),expected,rtol=1e-13,atol=1e-13):
            raise ValueError('The native sparse complex linear solve failed.')
        return {'version':scipy.__version__,'device_name':'CPU / SciPy sparse complex128','actual_platform':'cpu'}
    if solver == 'electrostatic-fvm':
        if target != 'cpu':
            raise ValueError('Choose CPU for the electrostatic sparse solve.')
        import scipy
        import numpy as np
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import spsolve
        interior = spsolve(csc_matrix([[2., -1.], [-1., 2.]]), [0., 1.])
        if not np.allclose(interior, [1/3, 2/3], atol=1e-14, rtol=0):
            raise RuntimeError('Native equipotential boundary probe failed.')
        return {'version': scipy.__version__, 'device_name': 'CPU / SciPy sparse direct', 'actual_platform': 'cpu'}
    if solver=='vector-eme':
        if target!='cpu':raise ValueError('Choose the local sparse full-vector CPU solver.')
        import numpy as np
        import scipy
        from scipy.sparse import diags
        from scipy.sparse.linalg import eigs
        a=diags(np.arange(1.,9.)+.02j,format='csc')
        value=eigs(a,k=1,sigma=4.1,v0=np.ones(8),return_eigenvectors=False)[0]
        if abs(value-(4+.02j))>1e-10:raise RuntimeError('Complex shift-invert eigenvalue probe failed.')
        return {'version':scipy.__version__,'device_name':'CPU / SciPy complex eigensolver','actual_platform':'cpu'}
    if solver=='eigenmode-expansion':
        if target!='cpu':raise ValueError('Finite-wall TE mode matching requires CPU.')
        import numpy as np
        d,u=np.linalg.eigh(np.array([[2.,-1.],[-1.,2.]]))
        if not np.allclose(d,[1.,3.]) or not np.allclose(u.T@u,np.eye(2)):
            raise ValueError('Native CPU eigensystem probe failed.')
        return {'version':np.__version__,'device_name':'CPU / NumPy LAPACK','actual_platform':'cpu'}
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
        from .adapters.meep_adapter import _selection, probe_cuda
        if target == "gpu":
            result = probe_cuda()
            try:
                from .adapters.meep3d_adapter import probe_volume
                result["volume"] = dict(available=True, **probe_volume())
            except Exception as exc:
                result["volume"] = dict(available=False, reason=str(exc)[-500:])
            return result
        if target != "cpu":
            raise RuntimeError("Select a Meep CPU or GPU explicitly.")
        import meep
        _selection(meep, target)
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
        from .solver_environment import worker_guard
        with worker_guard(*sys.argv[1:3]):
            result = {"available": True, **probe(*sys.argv[1:3])}
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        if sys.argv[1:3] == ["fdtdx", "gpu"] and not detail.startswith("NVIDIA GPU is busy"):
            detail = "CUDA could not initialize. Check JAX/CUDA packages, the NVIDIA driver, and WSL GPU access. No CPU fallback was attempted. " + detail
        result = {"available": False, "reason": detail}
    print("PROBE_JSON="+json.dumps(result))
