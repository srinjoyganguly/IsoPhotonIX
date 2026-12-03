"""Apply the preregistered time, energy, mesh and independent diffraction gates to raw FDTDX E/H fields."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.measure_rectilinear_tooth import powers, ROOT, PROTOCOL

GOLD = ROOT/'docs/verification/finite-fiber-periodic-tooth.json'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sample(root,case,wave,mesh,t,device='cpu'):
    angle = 0. if case=='flat' else 14.5
    pair={}
    records={}
    for kind in ('air',case):
        stem=f'{kind}-{angle:g}deg-{mesh}nm-w{round(1000*wave)}-t{t}-{device}'
        archive,meta=root/(stem+'.npz'),root/(stem+'.json')
        m=json.loads(meta.read_bytes())
        if (sha(archive)!=m['raw_sha256'] or m['identity']['protocol_sha256']!=sha(PROTOCOL)
            or m['fdtdx_version']!='0.6.3' or m['identity']['target']!=device
            or m['identity']['case']!=kind or m['identity']['mesh_nm']!=mesh
            or m['identity']['angle_degrees']!=angle or m['identity']['wavelength_um']!=wave):
            raise ValueError('Native material, coordinates, device, source or provenance mismatch: '+stem)
        pair[kind]=archive
        records[kind]=dict(raw_sha256=m['raw_sha256'],metadata_sha256=sha(meta),identity=m['identity'],
            grid_shape=m['shape'],steps=m['native_steps'],dt_seconds=m['dt_seconds'],actual_device=m['actual_device'],
            seconds=m['performance']['synchronized_step_seconds'],cuda_elapsed_seconds=m['performance']['cuda_event_elapsed_seconds'],
            pml_cells=m['performance']['pml_cells'])
    if records['air']['identity']['worker_sha256']!=records[case]['identity']['worker_sha256']:
        raise ValueError('Reference and device must use identical native workers.')
    r=powers(pair['air'],pair[case])
    r.update(air_gate=bool(max(abs(np.asarray(r['air_flux_ratio'])-1))<=.015),
             time_gate=bool(max(abs(np.asarray(r['time_difference'])))<=.003),
             closure_gate=bool(abs(r['closure'][-1])<=.015),native=records)
    return r


def run_once(directory,wave,mesh,t,case):
    subprocess.run([sys.executable,'-m','scripts.measure_rectilinear_tooth','--device','cpu','--case',case,'--mesh-nm',str(mesh),
                    '--wave',str(wave),'--postpulse',str(t),'--output',str(directory)],check=True)


def campaign(directory):
    # Complete the coarse campaign before the fine runs so late settling is carried forward.
    for wave in (1.55,1.50,1.60):
        run_once(directory,wave,20,240,'tooth')
        coarse=sample(directory,'tooth',wave,20,240)
        if not coarse['time_gate']:
            run_once(directory,wave,20,480,'tooth')
    for wave in (1.55,1.50,1.60):
        coarse=sample(directory,'tooth',wave,20,240)
        t=240 if coarse['time_gate'] else 480
        run_once(directory,wave,10,t,'tooth')
        if t==240 and not sample(directory,'tooth',wave,10,t)['time_gate']:
            run_once(directory,wave,10,480,'tooth')


def report(directory):
    gold=json.loads(GOLD.read_bytes())
    flat=sample(directory,'flat',1.55,20,240)
    expected=((1-3.47)/(1+3.47))**2
    error=flat['signed_R_T'][-1][0]-expected
    flat.update(fresnel_R=expected,signed_fresnel_error=error,
                qualified=abs(error)<=.015 and flat['time_gate'] and flat['air_gate'] and flat['closure_gate'])
    rows=[]
    for wave in (1.5,1.55,1.6):
        stages={}
        for mesh in (20,10):
            windows={}
            for t in (240,480):
                stem=f'tooth-14.5deg-{mesh}nm-w{round(1000*wave)}-t{t}-cpu.json'
                if (directory/stem).exists():
                    windows[str(t)]=sample(directory,'tooth',wave,mesh,t)
            if not windows:
                raise ValueError(f'Missing native dataset, {wave} µm at {mesh} nm.')
            stages[mesh]=windows
        latest={mesh:values[next(reversed(values))] for mesh,values in stages.items()}
        measured=np.array(latest[10]['signed_R_T'][-1])
        expected=np.array(gold['continuous']['25']['R_T'][int(np.argmin(abs(np.array(gold['wavelength_um'])-wave)))])
        vs=measured-expected
        dm=measured-np.array(latest[20]['signed_R_T'][-1])
        native=all(v[k] for v in latest.values() for k in ('time_gate','air_gate','closure_gate'))
        rows.append(dict(wavelength_um=wave,fixed_angle_deg=14.5,continuum_R_T=expected.tolist(),measurements=stages,
            fine_minus_continuum=vs.tolist(),fine_minus_coarse=dm.tolist(),qualified=bool(native and max(abs(vs))<=.015 and max(abs(dm))<=.015)))
    return dict(scope='Independent rectilinear FDTDX simulation of one repeated tooth and two native flux integrals; finite-beam port transfer requires the full finite device.',
                protocol_sha256=sha(PROTOCOL),continuum_proof_sha256=sha(GOLD),fresnel_limit=flat,wavelengths=rows,
                all_qualified=bool(flat['qualified'] and all(r['qualified'] for r in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.run:
        campaign(a.data)
    with a.output.open('x') as out:
        json.dump(report(a.data),out,indent=2,allow_nan=False)
        out.write('\n')
