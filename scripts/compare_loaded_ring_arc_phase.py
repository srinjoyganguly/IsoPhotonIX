"""Compare unshifted loaded peak motion with a conditional round trip built only from measured bends."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes
from scripts import differential_bend as bend
from scripts import loaded_ring_x_registration as loaded
from scripts.qualify_loaded_ring_poles import finite_json
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_wall_tensor import wall_inverse

ROOT=Path(__file__).resolve().parents[1]
WAVES=bend.WAVES


def constitutive(mesh,ring_dir,arc_dir):
    """Check every registered material row and signed reciprocal edge in the shared curved regions."""
    from scripts import calibrate_loaded_ring3d as ring
    g=loaded.configuration(mesh,'zero')['geometry']
    native=loaded.read(ring_dir,loaded.key(mesh,'zero'))[0]['native']
    material=wall_inverse(g,False,ring.disk_fractions,ring.lateral_fraction,ring.permittivity)
    if ring.fingerprint(material)!=native['material_sha256']:
        raise ValueError('Rebuilt full-ring material differs from the immutable stage.')
    links=reciprocal_links(material,1/g['silicon_index']**2,1/g['top_index']**2)[0]
    results=[]
    for angle in (90,270):
        case=bend.name('lumerical',mesh,angle,'arc','nominal')+'-matched-loss'
        m=json.loads((arc_dir/(case+'.json')).read_bytes())
        a=m['config']['geometry']
        for name in ('resolution','radius_um','width_um','height_um','silicon_index','substrate_index','top_index'):
            if g[name]!=a[name]:raise ValueError('The physical waveguide models differ.')
        if m['performance']['dt_seconds']!=native['performance']['dt_seconds']:
            raise ValueError('The native Maxwell steps differ.')
        arm=bend.inverse_material(a,'bend')
        if ring.fingerprint(arm)!=m['material_sha256']:
            raise ValueError('Rebuilt isolated arc material differs from the native stage.')
        arm_links=reciprocal_links(arm,1/a['silicon_index']**2,1/a['top_index']**2)[0]
        origin=np.asarray(a['origin_um'])*mesh
        ring_origin=-np.asarray(g['shape'])/2
        shift=origin-ring_origin
        if np.max(abs(shift-np.rint(shift)))>1e-12:
            raise ValueError('The selected WSL grids have different registration.')
        axes=[(origin[d]+np.arange(a['shape'][d]))/mesh for d in range(3)]
        x,y=axes[0][:,None],axes[1][None,:]
        radial=abs(np.hypot(x,y)-g['radius_um'])<=g['width_um']/2+2/mesh
        away=(abs(x)>.75)&(abs(y)>.75)&(abs(y)<g['bus_y_um']-g['width_um']/2-3/mesh)
        quadrant=(x>0)&(y<0)
        ix,iy=np.where(radial&away&(quadrant if angle==90 else ~quadrant))
        iz=np.flatnonzero(abs(axes[2])<=g['height_um']/2+2/mesh)
        if not len(ix) or not len(iz):raise ValueError('Empty tensor comparison.')
        i,j,k=ix[:,None],iy[:,None],iz[None,:]
        sx,sy,sz=np.rint(shift).astype(int)
        def difference(first,second):
            aa=first[:,i,j,k];bb=second[:,i+sx,j+sy,k+sz]
            return {'samples':aa.size,'equal':np.count_nonzero(aa==bb),
                    'max_abs_by_component':np.max(abs(aa-bb),axis=(1,2)).tolist()}
        results.append({'angle':angle,'common_cell_count':len(ix)*len(iz),
              'native_material_sha256':m['material_sha256'],'loaded_native_material_sha256':native['material_sha256'],
              'dt_s':m['performance']['dt_seconds'],'tensor':difference(arm,material),'links':difference(arm_links,links)})
        del arm,arm_links
    return results


def mask_ranges(ranges):
    out=np.zeros(len(WAVES),bool)
    for lo,hi in ranges:out[lo:hi+1]=True
    return out


def equivalent_phase(q0,q1,w0,usable,step=1,offset=0):
    # One physical band, two native half-arc transfer functions, positive Fourier transform.
    idx=np.flatnonzero((WAVES>=w0-.0035)&(WAVES<=w0+.0035))[::-1]
    if len(idx)<5 or not usable[idx].all():return None,'local_or_winding_mask'
    idx=idx[offset::step]
    k=2*np.pi/WAVES[idx];k0=2*np.pi/w0
    ph=[np.unwrap(np.angle(q[idx])) for q in (q0,q1)]
    if any(np.any(np.diff(p)<=0) or np.max(np.diff(p))>=np.pi for p in ph):
        return None,'nonpositive_group_delay_or_unresolved_increment'
    p0,p1=[np.interp(k0,k,p) for p in ph]
    offset=np.angle(np.exp(1j*(p1-p0)))
    delta=2*(ph[1]-p1+offset)
    if not delta[0]<=0<=delta[-1]:return None,'no_equal_phase_root_in_band'
    root=2*np.pi/np.interp(0.,delta,k)
    return (1000*(root-w0),2*offset),'valid'


def get_windows(data,mesh,placement,receipt):
    from scripts.differential_bend_analysis import evaluate
    required=receipt['cases'][f'lumerical-r{mesh}-{placement}']['required_extensions']
    scales={(int(s.split('-')[0]),s.split('-')[1]):2 for s in required}
    base=evaluate(data,'lumerical',mesh,placement)
    extra=evaluate(data,'lumerical',mesh,placement,scales) if scales else None
    return base['window_samples']+(extra['window_samples'] if extra else [])


def compare(arc_dir,ring_dir,poles,output):
    path=ROOT/'docs/verification/differential-bend.json'
    raw=required_report_bytes(path)
    arc=json.loads(raw)
    methods=[constitutive(mesh,ring_dir,arc_dir) for mesh in (20,24)]
    tolerance=3e-7  # float32 material scale, around unity for the vacuum background
    front_ok=all(max(max(v[f]['max_abs_by_component']) for f in ('tensor','links'))<=tolerance
                 for rows in methods for v in rows)
    m=arc['mesh_comparisons']['lumerical']
    local=mask_ranges(m['joint_local_pass_ranges'])&mask_ranges(m['conditional_winding_consistent_ranges'])
    mesh_gate=mask_ranges(m['joint_mesh_pass_ranges'])
    peak_wave=[];peak_brackets=[];case_hash=[]
    for mesh in (20,24):
        p=poles/(loaded.key(mesh,'zero')+'-case.json')
        case=json.loads(p.read_bytes());case_hash.append(loaded.digest(p))
        stage,_=loaded.read(ring_dir,loaded.key(mesh,'zero'))
        if stage['arrays_sha256']!=case['native_raw_sha256']['device']:
            raise ValueError('The loaded spectral peak came from a different field acquisition.')
        if not case['standalone_FWHM_qualified']:raise ValueError('Loaded peak has unresolved linewidth.')
        wave=np.array([v['peak_um'] for v in case['window_DFT_half_max']])
        peak_wave.append(wave)
        portable=poles/case['raw_spectra']['name']
        if loaded.digest(portable)!=case['raw_spectra']['sha256']:raise ValueError('Changed native spectral inputs.')
        with np.load(portable,allow_pickle=False) as arr:
            grid=arr['wavelength_um'];power=abs(arr['drop'])**2
            ix=power.argmax(axis=1)
            if not np.array_equal(grid[ix],wave) or np.any((ix<=0)|(ix>=len(grid)-1)):
                raise ValueError('The peak is not bracketed by native measurements.')
            peak_brackets.append([float(min(grid[ix-1])),float(max(grid[ix+1]))])
    statuses={};by_term={};sensitivity=[]
    for term in ('nominal','moved'):
        lw,hw=[get_windows(arc_dir,r,term,arc) for r in (20,24)]
        value=[]
        for p,a,b in product(peak_wave[0],lw,hw):
            pair,reason=equivalent_phase(a['ratio'],b['ratio'],p,local)
            statuses[reason]=statuses.get(reason,0)+1
            if pair is not None:value.append(pair)
        # Cover the observed neighbor-bracket of the sampled coarse peak and check both
        # origins of a coarser spectral interpolation. The native optical solve is unchanged.
        for p,a,b,coarsening in product(sorted(set([*peak_wave[0],*peak_brackets[0]])),lw,hw,((1,0),(2,0),(2,1))):
            pair,reason=equivalent_phase(a['ratio'],b['ratio'],p,local,*coarsening)
            if pair is None:raise ValueError('Endpoint or coarse interpolation control failed: '+reason)
            sensitivity.append(1000*p+pair[0])
        if value:
            v=np.array(value)
            by_term[term]={'equivalent_peak_displacement_nm':[v[:,0].min(),v[:,0].max()],
                           'full_roundtrip_phase_change_rad':[v[:,1].min(),v[:,1].max()],
                           'n':len(value)}
    observed=[1000*(y-x) for x,y in product(*peak_wave)]
    predicted=[n for term in by_term.values() for n in term['equivalent_peak_displacement_nm']]
    bins=sorted(set(j for vals in peak_wave for v in vals for j in (np.searchsorted(WAVES,v)-1,np.searchsorted(WAVES,v))))
    result={'schema':1,'source_sha256':loaded.digest(__file__),'differential_receipt_sha256':sha256(raw).hexdigest(),
        'loaded_linewidth_receipts_sha256':case_hash,'geometric_controls':dict(r20=methods[0],r24=methods[1]),
        'constitutive_absolute_gate':tolerance,'shared_constitutive_gate':front_ok,
        'shared_volume':'Within 2 mesh cells of the annulus and both horizontal interfaces, beyond 0.75 µm from either tangent plane and at least 3 cells from the nearer bus core. Signed reciprocal edges and all nine Yee rows tested against actual whole-grid native material identities on every mesh.',
        'peak_wavelengths_nm_by_mesh_and_window':(1000*np.array(peak_wave)).tolist(),'observed_loaded_mesh_displacement_nm':[min(observed),max(observed)],
        'per_placement':by_term,'evaluations':statuses,
        'raw_peak_neighbor_wavelength_brackets_nm':(1000*np.array(peak_brackets)).tolist(),
        'continuous_peak_location_assumption':'A smooth single local maximum lies between the two adjacent lower-power samples. The true maximum is not required to lie within half a grid step.',
        'equivalent_fine_wavelength_over_coarse_neighbors_and_both_strides_nm':[min(sensitivity),max(sensitivity)],
        'fine_measured_minus_predicted_with_neighbor_and_interpolation_controls_nm':[
            1000*peak_brackets[1][0]-max(sensitivity),1000*peak_brackets[1][1]-min(sensitivity)],
        'bend_qualified_at_both_bracketing_wavelengths':[{'wavelength_nm':1000*WAVES[i],'local':local[i],'mesh':mesh_gate[i]} for i in bins],
        'all_bend_local_masks_and_tensor_checks':front_ok and bool(predicted) and all(k=='valid' for k in statuses),
        'signed_observed_minus_uncoupled_prediction_nm':[min(observed)-max(predicted),max(observed)-min(predicted)] if predicted else None,
        'scope':'Secondary diagnostic devised after viewing the two unshifted loaded peak wavelengths. Interpolate unwrapped measured phase linearly in vacuum wavenumber over a fixed ±3.5 nm interval, gated on the original arc winding, loss, time and termination controls. Find the finer wavelength with the same two-half-circle phase as the coarser peak. The registered raw traces and independent finite windows determine the envelope. Bus loading, radiation, exact external coupling phase, and position of a power maximum relative to its pole are absent from the phase-only predictor. Differences cannot be attributed uniquely to any of them. Half-cell devices have another azimuthal material registration and are excluded.'}
    output.write_text(json.dumps(finite_json(result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('arc-dir','ring-dir','poles','output'):parser.add_argument('--'+name,required=True,type=Path)
    a=parser.parse_args();compare(a.arc_dir,a.ring_dir,a.poles,a.output)
