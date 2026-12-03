"""Observe two settling windows of an independent Meep TE diffraction measurement on the registered cell."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import meep as mp
import numpy as np
import measure_periodic_te as native

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/fdfd-periodic-protocol.json'
DIGEST='7103098017470d2d12b304bba04364d88ab41fcaf589fb0d0127cc1cbd07bf88'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(case,mesh,directory,windows):
    directory.mkdir(parents=True,exist_ok=True)
    prefix=f"{case['id']}-nx{mesh}"
    record=directory/(prefix+'.json');raw=directory/(prefix+'-windows.npz')
    proof=directory/(prefix+'-capture.json')
    if proof.exists():
        p=json.loads(proof.read_bytes())
        if (digest(record),digest(raw),digest(PROTOCOL),digest(Path(__file__)))!=(p['receiver_sha256'],p['windows_sha256'],p['protocol_sha256'],p['capture_source_sha256']):
            raise ValueError('Existing independent capture differs from its input or source.')
        return json.loads(record.read_bytes())
    if record.exists() or raw.exists():raise ValueError('Incomplete earlier evidence exists; use a fresh attempt directory.')
    # An observation-only subclass snapshots the native coordinates and interpolated
    # complex Yee fields. The existing receiver makes all source/geometry/DFT decisions.
    captures={};instances=[]
    class WindowObserver(mp.Simulation):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.monitors=[];self.flux_monitors=[];self.stage=len(instances);self.window=0
            instances.append(self)

        def add_dft_fields(self,*args,**kwargs):
            monitor=super().add_dft_fields(*args,**kwargs);self.monitors.append(monitor)
            return monitor

        def add_flux(self,*args,**kwargs):
            flux=super().add_flux(*args,**kwargs);self.flux_monitors.append(flux)
            return flux

        def run(self,*args,**kwargs):
            result=super().run(*args,**kwargs)
            root=f'stage{self.stage}_window{self.window}_'
            for side,monitor in enumerate(self.monitors):
                x,_,_,weights=self.get_array_metadata(dft_cell=monitor)
                captures[root+f'x{side}']=np.asarray(x).ravel()
                captures[root+f'w{side}']=np.asarray(weights).ravel()
                for name,component in [('E',mp.Ez),('H',mp.Hx)]:
                    captures[root+f'{name}{side}']=np.stack([self.get_dft_array(monitor,component,i).ravel() for i in range(len(case['wavelength_um']))])
            captures[root+'flux']=np.array([mp.get_fluxes(f) for f in self.flux_monitors])
            captures[root+'time_steps']=np.array(self.fields.t)
            self.window+=1
            return result
    class ObservedMeep:
        Simulation=WindowObserver
        def __getattr__(self,name):return getattr(mp,name)
    with patch.object(native,'mp',ObservedMeep()):
        native.run(case,mesh,case['wavelength_um'],directory,*windows,DIGEST)
    if [sim.window for sim in instances]!=[2,2]:raise ValueError('Both native stages must contain both full DFT windows.')
    with raw.open('xb') as buffer:np.savez_compressed(buffer,**captures)
    with proof.open('x') as f:json.dump({'schema':'isophotonix-fdfd-independent-meep-capture','version':1,
        'protocol_sha256':DIGEST,'capture_source_sha256':digest(Path(__file__)),'receiver_source_sha256':digest(Path(native.__file__)),
        'receiver_sha256':digest(record),'windows_sha256':digest(raw),'coordinates':'native x transverse; native y increases with physical depth',
        'stage_names':['uniform incident','device'],'windows_um_c':windows},f,indent=2)
    return json.loads(record.read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    args=p.parse_args()
    if digest(PROTOCOL)!=DIGEST:raise ValueError('The registered independent grating protocol changed.')
    case=json.loads(PROTOCOL.read_bytes())['controls']['asymmetric']
    mp.verbosity(0)
    for n in case['meep_normal_meshes']:
        result=collect(case,n,args.state/'primary',case['meep_windows_um_c'])
        if max(max(v['dft_drift']) for v in result['stages'].values())>1e-4:
            collect(case,n,args.state/'long',[320,80])
