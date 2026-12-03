"""Retain fixed-profile power masks and share duplicate native identities in the ring receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

from scripts.loaded_ring_x_registration import digest, key, read
from scripts.loaded_ring_x_spectra import CHANNELS, EXACT_ANSYS, WAVES, extract, native, straight
from scripts.qualify_loaded_ring_x_registration import OFFSETS, SPECIAL, ranges

ROOT=Path(__file__).resolve().parents[1]


def fingerprint(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def power_budget(s):
    """Signed residual after counting the four measured fundamental guided powers."""
    power=np.abs(s)**2
    if power.shape!=(4,) or not np.isfinite(power).all():
        raise ValueError('Provide four measured finite complex scattering amplitudes.')
    return {**dict(zip(CHANNELS,power.tolist(),strict=True)),
            'uncollected':float(1-power.sum())}


def compare_budgets(local,external):
    change={k:local[k]-external[k] for k in local}
    other=('reflection','through','add_side','uncollected')
    if abs(sum(change[k] for k in other)+change['drop'])>1e-12:
        raise ValueError('Selected modal powers do not balance the signed drop change.')
    return change


def peak_budgets(fixed,external,inside,gauge,lower_signals=None):
    band=np.flatnonzero((WAVES>=1.535)&(WAVES<=1.562))
    local=np.asarray(fixed['s_vendor_planes'])
    ids=band[np.argmax(abs(local[:,band,2])**2,axis=1)]
    ix=int(ids[-1])
    pub=int(np.flatnonzero(WAVES==EXACT_ANSYS).item())
    sampled=np.flatnonzero(WAVES==EXACT_ANSYS)
    if len(sampled)!=1 or not inside[[ix,pub]].all() or np.argmax(abs(external[band,2]))!=np.flatnonzero(band==pub).item():
        raise ValueError('Commercial peak or common physical band differs from the registered reference.')
    def same_frequency(j):
        local_budget=power_budget(local[-1,j])
        filed_budget=power_budget(external[j])
        summary={'wavelength_um':float(WAVES[j]),'native':local_budget,'public':filed_budget,
                 'native_minus_public':compare_budgets(local_budget,filed_budget),
                 'local_power_valid':fixed['power_valid'][j].tolist(),
                 'incident_device_over_reference_power':float(abs(fixed['loading'][-1,j])**2),
                 'incident_device_over_reference_phase_rad':float(np.angle(fixed['loading'][-1,j])),
                 'measured_max_power_window_drift':fixed['power_window_error'][j].tolist()}
        if lower_signals is not None:
            b=lower_signals[-1,j]
            base=np.array([b[0,1],b[1,0],b[2,1],b[3,0]])/b[0,0]
            summary['bare_straight_reference_powers']=dict(zip(CHANNELS,(abs(base)**2).tolist(),strict=True))
            raw=fixed['s_native'][-1,j,0]+base[0]
            summary['uncorrected_device_input_return_power']=float(abs(raw)**2)
            summary['coherent_subtraction_change_in_return_power']=local_budget['reflection']-abs(raw)**2
        return summary
    different=compare_budgets(power_budget(local[-1,ix]),power_budget(external[pub]))
    positions=WAVES[ids]
    local_windows=[power_budget(local[f,j]) for f,j in enumerate(ids)]
    qual=bool(gauge and np.all(fixed['power_valid'][[ix,pub]]) and
              np.all((ids!=band[0])&(ids!=band[-1])) and np.ptp(positions)*1000<=.30+1e-10 and
              np.ptp([g['drop'] for g in local_windows])<=.02)
    return {'same_frequency_at_native_sampled_peak':same_frequency(ix),
            'same_frequency_at_public_sampled_peak':same_frequency(pub),
            'local_peak_minus_public_peak_at_their_own_wavelengths':different,
            'local_matched_mode_peak_wavelengths_um_by_window':positions.tolist(),
            'local_own_peak_budgets_by_window':local_windows,'matched_power_accounting_qualified':qual}


def finalize(path,data,public):
    from scripts.phase_component_comparison import optical_sfile
    original=path.read_bytes()
    report=json.loads(original)
    stored=report["portable_spectra"]
    cache=ROOT/stored["cache_path"]
    if digest(cache)!=stored["sha256"]:raise ValueError("Portable spectrum checksum changed.")
    filed=public/"ansys-four-port.txt"
    public_s,_,inside=optical_sfile(filed,"ring",WAVES)
    if digest(filed)!=report["source_files"][filed.name]:raise ValueError("Original public S file changed.")
    with np.load(cache,allow_pickle=False) as bundle:
        if not np.array_equal(bundle["wavelength_um"],WAVES):raise ValueError("Different registered wavelengths.")
        if not np.array_equal(bundle["commercial_sampled_s"],public_s):raise ValueError("Published band mapping changed.")
        registered=bundle["commercial_fixed_mode_s"];meshes=bundle["meshes"].tolist();positions=bundle["position"].tolist()
    if tuple(positions)!=OFFSETS or meshes!=[20,24]:raise ValueError("Unexpected registration order.")
    for i,mesh in enumerate(meshes):
        low=native(data,mesh,"bottom-reference");high=native(data,mesh,"top-reference")
        refs=[straight(dict(stage,signals=stage["fixed_signals"])) for stage in (low,high)]
        for j,pos in enumerate(positions):
            name=key(mesh,pos);stage=native(data,mesh,pos)
            fixed=extract(dict(stage,signals=stage["fixed_signals"]),*refs)
            if not np.array_equal(fixed["s_vendor_planes"],registered[i,j]):
                raise ValueError("Recomputed fixed-profile port amplitudes differ from the original acquisition.")
            target=report["cases"][name]["commercial_fixed_profile_check"]
            target['central_peak_power_budget']=peak_budgets(fixed,public_s,inside,target['all_four_basis_checks'],low['fixed_signals'])
            for c,channel in enumerate(CHANNELS):
                traced=fixed["power_valid"][:,c]&inside
                row=target["channels"][channel]
                if (int(traced.sum())!=row["power_qualified_count"] or
                    any(bool(traced[k])!=o["power_valid"] for k,o in zip(SPECIAL,row["selected"],strict=True))):
                    raise ValueError("The portable mask disagrees with the original public comparison.")
                row["power_qualified_ranges"]=ranges(traced)
    identifiers=report.get('shared_native_identities',{})
    fields=('numerical_sources','basis_sha256','source_and_offsets_sha256')
    for name,entry in report['native_acquisitions'].items():
        metadata,_=read(data,name)
        entry['native_stage_receipt_sha256']=digest(data/(name+'.json'))
        operator=metadata['native'].get('reciprocal_operator')
        if operator:
            entry['reciprocal_curved_wall_operator']={k:operator[k] for k in ('links_sha256','active_candidate_links','links_limited','inverse_lower','inverse_upper')}
            entry['reciprocal_curved_wall_operator']['bounded_link_fraction']=operator['links_limited']/operator['active_candidate_links']
        for field in fields:
            payload=metadata[field]
            code=fingerprint(payload)
            if field in entry and entry.pop(field)!=payload:raise ValueError('Published native identity differs.')
            if entry.get(field+'_key',code)!=code:raise ValueError('Saved identity key differs.')
            entry[field+'_key']=code
            pool=identifiers.setdefault(field,{})
            if pool.setdefault(code,payload)!=payload:raise ValueError('Shared identity hash collision.')
    report['shared_native_identities']=identifiers
    report['fixed_profile_mask_provenance']={
        'source_sha256':digest(__file__),'raw_cache_sha256':stored['sha256'],
        'mapping':'Reported ranges use inclusive integer indices into wavelength_um. The fixed central TE port projection linearly interpolates the native 1520/1550 nm spatial profiles at the 1548.387 nm Ansys mode. The fundamental fields are acquired on the local mesh. Every fixed-profile amplitude was checked bitwise against the archived spectrum before copying its native power mask.',
        'field':'commercial_fixed_mode_s','elapsed_gpu_s':0,
        'budget_scope':'One incident lower-left fundamental mode, four fixed TE guided outputs at the commercial planes. The signed residual is one minus the measured guided powers; radiation, other modes, finite duration and normalization errors can contribute. Native and published central peaks are reported both at common physical frequencies and at their own sampled peak wavelengths. All budgets retain negative residuals and failed native gates.',
    }
    updated=(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n').encode()
    if original!=updated:
        with NamedTemporaryFile(dir=path.parent,prefix='loaded-ring-final-',delete=False) as f:
            tmp=Path(f.name)
            try:
                f.write(updated);f.flush();os.fsync(f.fileno())
                os.chmod(tmp,path.stat().st_mode&0o777);tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    print(len(original),len(updated))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--receipt',required=True,type=Path);cli.add_argument('--data',required=True,type=Path)
    cli.add_argument("--public",required=True,type=Path)
    a=cli.parse_args();finalize(a.receipt,a.data,a.public)
