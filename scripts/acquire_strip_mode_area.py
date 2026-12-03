"""Acquire CPU-local Tidy3D strip modes and preserve the native fields and physical quadrature grid."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import subprocess
import sys
import resource
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/strip-mode-area-protocol.json'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(out,resolution,lossless):
    import tidy3d as td
    from tidy3d.plugins import waveguide
    protocol=PROTOCOL if resolution<=90 else ROOT/'docs/verification/strip-mode-area-refinement-protocol.json'
    if td.__version__!='2.11.2' or resolution not in (15,30,60,90,120,150) or lossless and resolution!=90:
        raise ValueError('Use the registered Tidy3D 2.11.2 strip grid and loss-removal control.')
    if os.environ.get('JAX_PLATFORMS')!='cpu' or os.environ.get('OPENBLAS_NUM_THREADS')!='1':
        raise ValueError('Run within the reserved one-thread CPU environment.')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    out.mkdir(parents=True,exist_ok=True);name=f"tidy-r{resolution}"+("-lossless" if lossless else "-native")
    archive=out/(name+'.npz');target=out/(name+'.json')
    if target.exists():
        old=json.loads(target.read_bytes())
        if old['array_sha256']!=digest(archive) or old['protocol_sha256']!=digest(protocol):
            raise ValueError('Existing measurement differs from its registered archive.')
        print(name,'verified existing');return
    core=td.material_library['cSi']['Li1993_293K'];clad=td.material_library['SiO2']['Horiba']
    eps=[complex(m.eps_model(td.C_0/1.55)) for m in (core,clad)]
    # Omit grid_resolution for the published default invocation.
    setup={} if resolution==15 else {'grid_resolution':resolution}
    guide=waveguide.RectangularDielectric(wavelength=1.55,core_width=.5,core_thickness=.22,
                 core_medium=core,clad_medium=clad,mode_spec=td.ModeSpec(num_modes=2,group_index_step=resolution==15),**setup)
    assert guide.grid_resolution==resolution
    solver=guide.mode_solver
    if lossless:
        sim=solver.simulation
        def real_medium(m):
            return td.Medium(permittivity=float(np.real(m.eps_model(td.C_0/1.55))))
        structures=[s.updated_copy(medium=real_medium(s.medium)) for s in sim.structures]
        adjusted=sim.updated_copy(medium=real_medium(sim.medium),structures=structures,grid_spec=td.GridSpec.from_grid(sim.grid))
        for axis in 'xyz':
            np.testing.assert_array_equal(getattr(sim.grid.boundaries,axis),getattr(adjusted.grid.boundaries,axis))
        solver=solver.updated_copy(simulation=adjusted)
    before=time.perf_counter()
    data=solver.solve()
    wall=time.perf_counter()-before
    native=data._colocated_fields
    vectors=[]
    for component in ('Ex','Ey','Ez'):
        f=native[component].squeeze(dim=('x','f'),drop=True).transpose('mode_index','y','z')
        vectors.append(np.asarray(f))
    electric=np.stack(vectors,axis=1)
    bounds=np.asarray(data.monitor.bounds)[:,1:].T
    area=np.asarray(data.mode_area).ravel()
    cube=dict(electric=electric, y_um=np.asarray(f.y), z_um=np.asarray(f.z),monitor_bounds_yz_um=bounds,
              vendor_differential_area_um2=np.asarray(data._diff_area.transpose('y','z')),
              neff=np.asarray(data.n_complex).ravel(),native_mode_area_um2=area)
    if resolution==15:cube['group_index']=np.asarray(data.n_group).ravel()
    if not np.isfinite(electric).all() or list(electric.shape[:2])!=[2,3]:
        raise ValueError('Expected two finite native three-component transverse fields.')
    temp=out/(name+'-partial.npz');np.savez_compressed(temp,**cube);temp.replace(archive)
    try:extra=version('tidy3d-extras')
    except PackageNotFoundError:extra=None
    geometry={'core_thickness_um':.22,'core_width_um':.5,'wavelength_um':1.55,'propagation':'+x',
              'core':'cSi/Li1993_293K','clad':'SiO2/Horiba','native_epsilon':[[z.real,z.imag] for z in eps]}
    desired=getattr(td.config.simulation,'use_local_subpixel')
    from tidy3d.components.mode.mode_solver import tidy3d_extras
    source=Path(td.__file__).parent/'components/mode/mode_solver.py'
    record={'schema':'isophotonix-strip-local-mode-sample','protocol_sha256':digest(protocol),
            'geometry':geometry,'grid_resolution':resolution,'lossless_fixed_grid':lossless,
            'selected_solver':'tidy3d.plugins.mode.ModeSolver.solve local CPU','solver_package':td.__version__,
            'installed_solver_source_sha256':digest(source),'subpixel_smoothing_active':bool(tidy3d_extras['use_local_subpixel']),'tidy3d_extras_version':extra,'local_subpixel_setting':desired,
            'peak_worker_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'worker_affinity_count':len(os.sched_getaffinity(0)),'blas_threads':1,'wall_s':wall,
            'native_grid_yz':list(electric.shape[-2:]),'native_field_dtype':str(electric.dtype),
            'monitor_bounds_yz_um':bounds.tolist(),'array_file':archive.name,'array_sha256':digest(archive),
            'array_bytes':archive.stat().st_size,'native_area_um2':area.tolist(),
            'neff':[[z.real,z.imag] for z in cube['neff'].tolist()],
            'group_index':cube['group_index'].tolist() if resolution==15 else None}
    tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    print(name,record['native_grid_yz'],record['native_area_um2'],wall,flush=True)


def run_refinements(out,worker):
    for n in (120,150):
        proc=subprocess.Popen([str(worker),str(Path(__file__).absolute()),'--out',str(out),'--resolution',str(n)])
        try:
            while proc.poll() is None:
                status=Path(f'/proc/{proc.pid}/status')
                if status.exists():
                    lines=[l.split() for l in status.read_text().splitlines() if l.startswith('VmRSS:')]
                    used=int(lines[0][1]) if lines else 0
                    available=next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
                    if used>6*1024**2 or available<3*1024**2:
                        raise RuntimeError(f'Registered memory limit at grid {n}, worker RSS {used} KiB, available {available} KiB.')
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        if proc.returncode:raise RuntimeError(f'Grid {n} returned {proc.returncode}.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--resolution',type=int);group.add_argument('--fine-worker',type=Path)
    p.add_argument('--lossless',action='store_true')
    a=p.parse_args()
    if a.fine_worker:run_refinements(a.out.absolute(),a.fine_worker)
    else:main(a.out,a.resolution,a.lossless)
