"""Prove the dense reducer on both authentic legacy GPU recordings before the new optical runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from backend.dataset_catalog import analysis_archive
from scripts.loaded_ring_x_registration import archive,digest
from scripts.loaded_ring_x_spectra import FRACTIONS,MODE_WAVELENGTH,spectra
from scripts.phase_component_comparison import fixed_mode_ring_spectrum
from scripts.phase_ring_basis import central_overlaps,project_modes


def verify(project):
    cases={}
    for mesh in (20,24):
        j,jpath=archive(mesh)
        path=analysis_archive(jpath.with_name(j['arrays_file']))
        assert digest(path)==j['arrays_sha256']
        with np.load(path,allow_pickle=False) as raw:
            waves=raw['wavelength_um'];signals={};fixed_error={}
            for role in ('reference','device'):
                t=raw[role+'_time_um_c'];p=raw[role+'_projections'];basis=raw['basis_wavelength_um']
                normal,fixed=spectra(dict(time_um_c=t,projections=p,projection_wavelengths_um=basis),waves,True)
                signals[role]=normal
                ix=np.array([2,29,113,127,210])
                errs=[]
                for i,window in enumerate(FRACTIONS):
                    old=fixed_mode_ring_spectrum(t,p,basis,MODE_WAVELENGTH,waves[ix],window)
                    # Normalize absolute projection discrepancies to the peak native coefficient.
                    errs.append(float(np.max(abs(old-fixed[i,ix]))/np.max(abs(old))))
                fixed_error[role]=errs
            ref=signals['reference'][-1];inc=ref[:,0,0];dev=signals['device']
            errors={}
            for i,oldkey in ((0,'s_early'),(-1,'s')):
                d=dev[i];new=np.stack((d[:,0,1]-ref[:,0,1],d[:,1,0],d[:,2,1],d[:,3,0]),axis=-1)/inc[:,None]
                errors[oldkey]=float(np.max(abs(new-raw[oldkey])))
            profiles=central_overlaps(project_modes(project),j['physical_model'],raw)
        if max(errors.values())>1e-9 or max(max(vals) for vals in fixed_error.values())>1e-9:
            raise ValueError('Historical complex coefficient reduction regression.')
        cases[str(mesh)]={'archive_sha256':j['arrays_sha256'],'native_data_bins':len(waves),
              'direct_max_complex_S_error_for_original_full_and_early_using_its_full_reference':errors,
              'fixed_profile_peak_normalized_projection_errors':fixed_error,'central_project_mode_overlaps':profiles}
    return {'schema':1,'scope':'Independent blocked Fourier summation applied to archived native r20/r24 E/H projection time series. The historical early S uses the full recorded incident reference; that convention is reproduced here only to check the legacy reduction. New qualification additionally checks truncated reference windows. No new Maxwell field calculation.', 'files':{'commercial_fsp_sha256':digest(project)},'cases':cases}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(verify(a.project),indent=2,allow_nan=False)+'\n')
