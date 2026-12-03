"""Save a native center-plane Ey field and independently remeasure the original four-port column."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.calibrate_multiport import build_simulation, project, run_until_settled


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def measure(native, output):
    import meep as mp
    from meep.simulation import FluxData
    mp.verbosity(0)
    started=time.monotonic()
    spec=json.loads((native/'config.json').read_bytes())
    report=json.loads((native/'report.json').read_bytes())
    if not report['all_stages_settled'] or mp.__version__!=spec['version']:
        raise ValueError('Use the original native Meep environment and a settled full-device recording.')
    model=spec['model']
    source='left_lower'
    launch=spec['input_ports'].index(source)
    port=model['ports'][launch]
    mesh=spec['resolution']
    raw=native/(source+'-reference.npz')
    receipt=json.loads((native/(source+'-reference.json')).read_bytes())
    if digest(raw)!=receipt['archive_sha256'] or not receipt['reference']['settled']:
        raise ValueError('The source reference must agree with the completed native acquisition.')
    saved=native/(source+'-monitors.npz')
    if digest(saved)!=report['native_monitor_sha256'][saved.name]:
        raise ValueError('The original signed native-column checksum differs.')
    with np.load(raw,allow_pickle=False) as archive:
        reference=FluxData(E=archive['E'],H=archive['H'])
        incident=archive['incident']
    center=np.flatnonzero(np.isclose(report['wavelength_um'],1.55,rtol=0,atol=1e-12)).item()
    sim,ports=build_simulation(mp,model,launch,mesh,False)
    sim.load_minus_flux_data(ports[launch],reference)
    span=2*max(abs(p['x']) for p in model['ports'])
    plane=sim.add_dft_fields([mp.Ey],1/1.55,0,1,center=mp.Vector3(),size=mp.Vector3(span,4.5,0),
                             decimation_factor=1)
    stage=run_until_settled(mp,sim,ports,model,spec['max_after_source_time'],spec['minimum_ringdown'])
    if not stage['settled']:
        raise ValueError('Independent spatial-field acquisition failed the original stopping rule.')
    x,y,z,weights=sim.get_array_metadata(dft_cell=plane)
    x,y,z,weights=map(np.asarray,(x,y,z,weights))
    field=np.asarray(sim.get_dft_array(plane,mp.Ey,0))
    if field.shape!=(len(x),len(y)) or weights.shape!=field.shape or z.shape!=(1,) or abs(z[0])>1e-12:
        raise ValueError('Native coordinates must match the physical central XY field.')
    if not np.isfinite(field).all() or not np.all(np.diff(x)>0) or not np.all(np.diff(y)>0):
        raise ValueError('Missing or non-finite native spatial or coordinate samples.')
    # This is the total physical field. The reference subtraction applies solely to the incoming port monitor.
    normalized=field/incident[center]
    values=[]
    for i,p in enumerate(model['ports']):
        amplitude,*_=project(mp,sim,ports[i],p,model,-p['inward_sign'],mesh)
        values.append(amplitude/incident)
    measured=np.array(values).T
    with np.load(saved,allow_pickle=False) as a:
        expected=a['s']
    peak_error=float(np.max(abs(measured-expected)))
    if not np.allclose(measured,expected,atol=1e-10,rtol=1e-9):
        raise ValueError(f'New field recorder changed the registered signed optical column by {peak_error}.')
    sim.reset_meep()
    output.mkdir(parents=True,exist_ok=False)
    arrays=output/'plane.npz'
    np.savez_compressed(arrays,x_um=x,y_um=y,z_um=z,weights=weights,Ey=field,
                        Ey_per_incident_mode=normalized,S=measured,incident=incident)
    info=dict(schema='isophotonix-hierarchy-native-plane-v1',engine='Meep',version=mp.__version__,device='CPU',
              resolution=mesh,wavelength_um=1.55,source=port['name'],component='Ey',phase_convention=report['phase_convention'],
              plane='XY',z_um=float(z[0]),field_units='complex electric amplitude per incident unit-power guided modal amplitude',
              stored_total_field=True,native_shape_xy=list(field.shape),signed_column_samples=measured.size,
              maximum_complex_remeasurement_error=peak_error,source_reference_sha256=digest(raw),original_column_sha256=digest(saved),
              config_sha256=digest(native/'config.json'),arrays_sha256=digest(arrays),steps=stage['steps'],
              settled=stage['settled'],simulation_duration_fs=stage['elapsed_fs'],worker_elapsed_s=time.monotonic()-started)
    (output/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(json.dumps(info,allow_nan=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('native',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    measure(args.native,args.output)
