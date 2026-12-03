"""Physical energy and three-window convergence gates for the finite rectilinear reference and device."""
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import normal_flux,return_window_status
from scripts.qualify_finite_metric import sdk_basis,spectral,widths
from scripts.measure_finite_metric import sha


class Duration:
    def __init__(self,role,m,coords,output,stem):
        self.role=role;self.metadata=m;self.coords=coords;self.incident=None;self.basis=None
        if role=='device':
            fname=stem.replace('-device-','-reference-')
            report=output/(fname+'.json');archive=output/(fname+'.npz')
            if not report.exists() or not archive.exists():
                raise ValueError('The finite device requires its previously settled matched incident field.')
            ref=json.loads(report.read_bytes())
            for k in ('geometry','domain','local_tooth_nm','dt_seconds','upper_z_colocated_um','output_x_lower_edge_um','represented_shape',
                      'source_eh_sha256','source_delay_sha256','worker_sha256','grid_implementation_sha256','observation_implementation_sha256'):
                if ref[k]!=m[k]:
                    raise ValueError('Registered incident fields differ from the device at '+k)
            for key in ('protocol_sha256','physical_study','study_implementation_sha256','study_dispatch_sha256','base_grating_protocol_sha256'):
                if ref.get(key)!=m.get(key):
                    raise ValueError('Matched source uses a different terminal or duration study.')
            if sha(archive)!=ref['raw_sha256'] or not ref.get('duration',{}).get('qualified'):
                raise ValueError('The native reference must pass its measured duration and provenance gates.')
            with np.load(archive,allow_pickle=False) as raw:
                self.incident=raw['upper'][-1]
                for k in ('upper_x_edges_um','upper_y_edges_um','edges_z_um','wavelength_um'):
                    np.testing.assert_array_equal(raw[k],coords[k])
            self.reference_drift=ref['duration']['max_incident_relative_l2']
            self.reference_sha256=ref['raw_sha256']
            self.basis,_=sdk_basis(coords,m["geometry"])

    def evaluate(self,checkpoint):
        rows=checkpoint.summaries()
        if len(rows)<3:
            return {'qualified':False,'reason':'Three measured windows are required.'}
        sl=rows[-3:]
        data={}
        for row in sl:
            with np.load(checkpoint.root/row['file'],allow_pickle=False) as raw:
                for k in raw.files:
                    data.setdefault(k,[]).append(raw[k])
        data.update({k:np.stack(v) for k,v in data.items()})
        energy=[]
        times=self.coords['energy_time_fs']
        for j,row in enumerate(sl):
            end=row['end']*self.metadata['dt_seconds']*1e15
            use=times<end
            last=times[use][-1]
            recent=use&(times>=last-60)
            trace=data['energy_history'][j]
            if not np.isfinite(trace[use]).all() or np.max(trace[use])<=0:
                raise ValueError('Native energy samples were nonfinite or zero.')
            energy.append(float(np.max(trace[recent])/np.max(trace[use])))
        late=all(r['end']*self.metadata['dt_seconds']*1e15>self.metadata['source_ends_fs'] for r in sl[-2:])
        energy_ok=late and max(energy[-2:])<1e-4
        fields=data['upper'][...,0]
        scale=np.sqrt(widths(self.coords['upper_x_edges_um'],True)[:,None]*widths(self.coords['upper_y_edges_um'],True)[None,:])
        if self.role=='reference':
            vectors=fields*scale
            norm=lambda v:np.sqrt((abs(v.astype(np.complex128))**2).sum(axis=(2,3,4)))
            drift=np.max(norm(np.diff(vectors,axis=0))/norm(vectors[1:]),axis=0)
            powers=np.stack([-normal_flux(v,1.) for v in vectors])
            changes=np.max(abs(np.diff(powers,axis=0)),axis=1)/np.max(abs(powers[1:]),axis=1)
            return dict(qualified=bool(energy_ok and max(drift)<=.002 and max(changes)<.002),
                        energy_tail_fractions=energy,max_incident_relative_l2=drift.tolist(),relative_power_changes=changes.tolist())
        inc={'upper':np.broadcast_to(self.incident,(len(sl),*self.incident.shape)),**self.coords}
        obs=spectral({'reference':(None,inc),'device':(None,{**self.coords,**data})},self.basis)
        changes=np.max(abs(np.diff(obs['s21'],axis=0)),axis=1)/np.max(abs(obs['s21'][1:]),axis=1)
        returns=return_window_status(obs['s11'],self.reference_drift)
        return dict(qualified=bool(energy_ok and max(changes)<.002 and all(returns['amplitude_qualified'])),
                    energy_tail_fractions=energy,relative_guide_changes=changes.tolist(),return_gate=returns,
                    normalization_reference_sha256=self.reference_sha256)
