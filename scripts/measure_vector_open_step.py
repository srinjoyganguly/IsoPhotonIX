"""Run actual normal-project six-port step simulations at two meshes and two transverse terminations."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from backend.vector_eme_project import vector_example
from backend.project import normalize_project


def run(raw):
    raw.mkdir(parents=True,exist_ok=True);out=[]
    for r in (20,24):
        for pml in (0.,.5):
            key=f'r{r}-p{pml}';cfg=vector_example('step',resolution=r,modes=3).model_dump()
            cfg['geometry']['domain'].update(y=6.,z=6.);cfg['pml_um']=pml
            project=normalize_project(cfg);path=raw/(key+'.json');text=project.model_dump_json(indent=2)
            if path.exists():
                old=normalize_project(json.loads(path.read_bytes())).compile().model_dump()
                if old!=project.compile().model_dump():raise ValueError('Prior project has changed.')
            else:path.write_text(text)
            folder=raw/key
            if not (folder/'metadata.json').exists():
                result=subprocess.run([sys.executable,'-m','isophotonix','run',str(path),'--output',str(folder)],capture_output=True,text=True)
                (raw/(key+'.log')).write_text(result.stdout+result.stderr)
                if result.returncode:
                    if 'amplify a passive mode' not in result.stdout+result.stderr and 'Unresolved forward or reactive flux' not in result.stdout+result.stderr:
                        raise ValueError('Native solver failed unexpectedly; inspect the local log.')
                    out.append(dict(mesh=r,pml_um=pml,admitted=False,reason='Native passive-port phase/flux acceptance failed.'));continue
            m=json.loads((folder/'metadata.json').read_bytes());w=m['wavelengths'][0]
            with np.load(folder/'arrays.npz',allow_pickle=False) as f:
                b=f['beta'][0]*1.55/(2*np.pi);S=f['S'][0];spec=np.abs(np.diag(S[3:,:3]))**2
                rt=f['power_rt'][0]
            row=dict(mesh=r,pml_um=pml,admitted=True,grid=m['grid_shape'],n_eff_re=b.real.tolist(),n_eff_im=b.imag.tolist(),
                     both_end_modes=w['modes'],all_incidence_continuity=w['native_continuity_residuals'][0],port_power_rt=rt.tolist(),
                     direct_through=spec.tolist(),reverse_through=(abs(np.diag(S[:3,3:]))**2).tolist(),
                     actual_cpu_wall_s=m['timings']['total_s'],native_checks=w['gates'],implementation_sha256=m['implementation_snapshot']['sha256'])
            out.append(row);print(key,row['all_incidence_continuity'],row['direct_through'],flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});a.output.write_text(json.dumps(run(a.raw),separators=(',',':'),allow_nan=False)+'\n')
