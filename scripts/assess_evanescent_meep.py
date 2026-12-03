"""Compare measured transient TE phasors at reflecting and evanescent optical interfaces."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.audit_fdfd_evanescent import continuum
from scripts.measure_evanescent_meep import BETA,PERIOD,WAVE,HIGH,PROTOCOL


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def axial(n,dt,mesh):
    dx=1/mesh;omega=2*np.pi/WAVE
    mass=(2*n*np.sin(omega*dt/2)/dt)**2-(2*np.sin(BETA*dx/2)/dx)**2
    return 2*np.arcsin(.5*dx*np.sqrt(mass+0j))/dx


def fit(index,depth,values,face,dt,mesh):
    k=axial(index,dt,mesh)
    q=np.column_stack([np.exp(1j*k*(depth-face)),np.exp(-1j*k*(depth-face))])
    coef=np.linalg.solve(q[[0,2]],values[[0,2]])
    error=abs((q[1]@coef-values[1]))/max(float(np.max(abs(values))),1e-16)
    return coef,float(error)


def capture(folder):
    meta=json.loads((folder/'metadata.json').read_bytes());m=meta['resolution'];kind=meta['case']
    if sha(folder/'arrays.npz')!=meta['sha256'] or meta['protocol_sha256']!=sha(PROTOCOL):
        raise ValueError('The recorded field either changed or used a different acquisition protocol.')
    n2=1. if kind=='TIR' else HIGH
    windows=[]
    with np.load(folder/'arrays.npz',allow_pickle=False) as raw:
        for w in (0,1):
            fields=[];depth=[];measure=[]
            for j in range(6):
                q=f'window{w}_plane{j}_'
                x,y,weight,e,h=(raw[q+k] for k in 'xywEH')
                if len(y)!=1 or not np.isclose(sum(weight),PERIOD,rtol=0,atol=3e-15):
                    raise ValueError('Modal quadrature does not span a registered plane.')
                depth.append(y[0]);fields.append(sum(weight*e*np.exp(-1j*BETA*x))/sum(weight))
                measure.append(float(sum(.5*weight*(e*h.conjugate()).real)))
            z=np.array(depth);ef=np.asarray(fields)
            inc,ferr=fit(HIGH,z[:3],ef[:3],-.115,meta['actual_dt_um_c'],m)
            out,rerr=fit(n2,z[3:],ef[3:],.115,meta['actual_dt_um_c'],m)
            flux=raw[f'window{w}_flux']
            windows.append(dict(inc=inc[0],r=inc[1]/inc[0],t=out[0]/inc[0],rear_in=abs(out[1]/out[0]),
                front_residual=ferr,rear_residual=rerr,native_front=float(flux[1]),native_rear=float(flux[4]),
                projected_front=measure[1],projected_rear=measure[4]))
    return meta,windows


def serial(v):
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [serial(x) for x in v]
    if isinstance(v,(np.complexfloating,complex)):return [float(v.real),float(v.imag)]
    if isinstance(v,(np.floating,float)):return float(v)
    if isinstance(v,np.bool_):return bool(v)
    return v


def main(data,fdfd,output):
    f=json.loads(fdfd.read_bytes())
    refdata={};rows=[];proof=[]
    for mesh in (40,80):
        for kind in ('reference','TIR','tunnelling'):
            meta,windows=capture(data/f'{kind}-{mesh}');proof.append(meta)
            if kind=='reference':
                refdata[mesh]=windows
                continue
            ref=refdata[mesh]
            idx=(HIGH,HIGH,1.) if kind=='TIR' else (HIGH,1.,HIGH)
            r,t=continuum(idx,BETA,2*np.pi/WAVE,.23)
            prev=next(s for s in f['results'] if (s['case'],s['angle_deg'],s['nx'])==(kind,41,128))
            for w,(a,b) in enumerate(zip(windows,ref)):
                a['incident_ratio']=a['inc']/b['inc']
                a['R']=1-a['native_front']/b['native_front'];a['T']=a['native_rear']/b['native_front']
                a['EH_R']=1-a['projected_front']/b['projected_front'];a['EH_T']=a['projected_rear']/b['projected_front']
                a['energy_error']=abs(a['R']+a['T']-1)
                a['max_complex_error_continuum']=max(abs(a['r']-r),abs(a['t']-t))
                a['max_complex_error_FDFD128']=max(abs(a['r']-complex(*prev['r'])),abs(a['t']-complex(*prev['t'])))
                a['max_power_error_FDFD128']=max(abs(a['R']-prev['R']),abs(a['T']-prev['T']))
                a['max_power_error_continuum']=max(abs(a['R']-abs(r)**2),abs(a['T']-(1-abs(r)**2)))
            drift=max(abs(windows[0][k]-windows[1][k]) for k in ('r','t'))
            last=windows[-1]
            gates={'incident':all(abs(v['incident_ratio']-1)<=.01 for v in windows),
                'untouched_plane':max(max(v['front_residual'],v['rear_residual']) for v in windows)<=.01,
                'settled_complex':drift<=.008,
                'rear_growing_or_incoming':max(v['rear_in'] for v in windows)<=.01,
                'EH_flux':max(max(abs(v['R']-v['EH_R']),abs(v['T']-v['EH_T'])) for v in windows)<=.015}
            if kind=='TIR':
                gates['TIR']=all(abs(v['T'])<=.003 and abs(v['R']-1)<=.01 and abs(v['t'])>.1 for v in windows)
            else:gates['barrier']=all(.01<v['T']<1 and v['energy_error']<=.012 for v in windows)
            if 'maximum_bulk_epsilon_error' in meta:
                gates['bulk_including_outer_edges']=meta['maximum_bulk_epsilon_error']<=1e-8
            if mesh==80:
                gates['fine_complex']=max(last[k] for k in ('max_complex_error_continuum','max_complex_error_FDFD128'))<=.035
                gates['fine_power']=max(last[k] for k in ('max_power_error_continuum','max_power_error_FDFD128'))<=.015
            rows.append(dict(case=kind,resolution_cells_per_um=mesh,windows=windows,max_complex_window_change=drift,
                gates=gates,optical_gates_pass=all(v for k,v in gates.items() if k!='bulk_including_outer_edges'),qualified=all(gates.values())))
    result=dict(protocol_sha256=sha(PROTOCOL),FDFD_receipt_sha256=sha(fdfd),raw_root=str(data),stage_ids=proof,
        native_CPU_wall_s=sum(x['cpu_wall_s'] for x in proof),controls=rows,source_sha256=sha(Path(__file__)))
    output.write_text(json.dumps(serial(result),indent=2,allow_nan=False)+'\n')
    for r in rows:
        w=r['windows'][-1]
        print(r['case'],r['resolution_cells_per_um'],r['qualified'],w['R'],w['T'],w['max_complex_error_continuum'],w['max_power_error_continuum'],r['gates'])


def pair(previous,current,output):
    branches={}
    for name,report in (("initial",previous),("bounded",current)):
        data=json.loads(report.read_bytes());branches[name]={"detailed_path":str(report),"detailed_sha256":sha(report),
            "total_native_CPU_wall_s":data["native_CPU_wall_s"],"native_ids":[],"optical_controls":[]}
        for m in data["stage_ids"]:
            branches[name]["native_ids"].append({k:m[k] for k in ("case","resolution","source_sha256","sha256","cpu_wall_s","cells","windows")})
        for r in data["controls"]:
            a=r["windows"][-1]
            sm={k:a[k] for k in ("r","t","R","T","EH_R","EH_T","incident_ratio","rear_in",
                "max_complex_error_continuum","max_complex_error_FDFD128","max_power_error_FDFD128")}
            obs=next(m for m in data["stage_ids"] if (m["case"],m["resolution"])==(r["case"],r["resolution_cells_per_um"]))
            for key in ("bulk_errors_y_expected_measured","unchanged_front_PML_epsilon","maximum_bulk_epsilon_error","checked_bulk_locations"):
                if key in obs:sm[key]=obs[key]
            sm.update(case=r["case"],resolution=r["resolution_cells_per_um"],gates=r["gates"],qualified=r["qualified"],
                max_complex_window_change=r["max_complex_window_change"],
                max_held_plane_residual=max(max(w["front_residual"],w["rear_residual"]) for w in r["windows"]))
            branches[name]["optical_controls"].append(sm)
    result={"protocol_sha256":sha(PROTOCOL),"boundary_protocol_sha256":sha(Path("docs/verification/fdfd-evanescent-meep-boundary-protocol.json")),
        "source_sha256":sha(Path(__file__)),"branches":branches,
        "interpretation":"Truncating the rear dielectric at the outer boundary restored incident normalization. In TIR the two outermost half-cell scalar dielectric samples mix the opposite indices and fail the registered all-bulk requirement. All other registered optical checks pass in the bounded pair. Both finite-barrier cases pass every gate. Preserve original and bounded TIR failures independently."}
    output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path);p.add_argument('--fdfd',type=Path)
    p.add_argument('--paired-reports',type=Path,nargs=2)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.paired_reports:pair(*a.paired_reports,a.output)
    elif a.data and a.fdfd:main(a.data,a.fdfd,a.output)
    else:p.error('Specify an acquisition and FDFD reference, or initial and bounded detailed reports.')
