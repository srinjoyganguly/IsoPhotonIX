"""Check native fabricated-profile volumes, point signals, analytical occupancy, and independent guided modes."""
import argparse
import math
from pathlib import Path
import numpy as np
from qualify_fabricated_circuit import load,save,sha
from qualify_etched_profile import PROTOCOL,DIGEST


def analytic_mask(r,x,y,z):
    top=r['film_height_um']/2;bottom=-top;ledge=top-r['etch_depth_um']
    X=x[None,:];Y=y[:,None];tol=1e-10
    in_plane=(Y>=bottom-tol)&(Y<=ledge+tol)&(np.abs(X)<=r['wafer_width_um']/2+tol) if ledge>bottom else np.zeros((len(y),len(x)),bool)
    for rail in r['rails']:
        half=rail['mask_width_um']/2+r['side_bias_um']+(top-Y)*np.tan(np.deg2rad(r['sidewall_angle_deg']))
        in_plane=in_plane|((Y>=ledge-tol)&(Y<=top+tol)&(np.abs(X-rail['center_um'])<=half+tol))
    return in_plane[None,:,:]&(np.abs(z)<=r['length_um']/2+tol)[:,None,None]


def polygon_measure(scene):
    area=0.;volume=0.
    for solid in scene['objects']:
        if solid['kind']=='box':a=solid['size']['x']*solid['size']['y']
        else:
            xy=np.asarray([[p['x'],p['y']] for p in solid['vertices']])
            a=.5*abs(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)))
        area+=float(a);volume+=float(a)*solid['size']['z']
    return area,volume


def period_response(times,E,period):
    # Unit-amplitude harmonic convention E(t)=Re(A exp(-iωt)); a fitted offset absorbs any remaining DC.
    end=times[-1];rows=[];w=2*np.pi/period
    for i in range(3):
        lo=end-(3-i)*period;hi=lo+period;mask=(times>lo)&(times<=hi+1e-12)
        if mask.sum()<8:return {'qualified':False,'reason':'Fewer than 8 actual field samples per cycle.'}
        design=np.column_stack([np.cos(w*times[mask]),np.sin(w*times[mask]),np.ones(mask.sum())])
        a,b,offset=np.linalg.lstsq(design,E[mask],rcond=None)[0]
        rows.append(complex(a,b))
    peak=max(abs(v) for v in rows);spread=max(abs(v-rows[-1]) for v in rows)/max(peak,1e-30)
    return {'three_cycle_re_im':[[v.real,v.imag] for v in rows],'relative_cycle_spread':spread,
            'starts_after_four_cycle_source_ramp':bool(end-3*period>=4*period),
            'qualified':bool(end-3*period>=4*period and peak>1e-8 and spread<=.02)}


def analyze(state):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Changed prospectively agreed optics protocol.')
    control=load(PROTOCOL);limits=control['geometry']['gates'];cases={};raw={};probes={}
    for angle,r in ((0,24),(15,24),(15,32)):
        key=f'a{angle}-r{r}';marker=load(state/(key+'.json'));native=load(state/(key+'-hashes.json'))
        d=state/'runs'/marker['job'];m=load(d/'metadata.json');c=m['config'];p=marker['recipe'];profile=marker['profile']
        geo_area,geo_volume=polygon_measure(c['geometry'])
        with np.load(d/'arrays.npz') as a:
            z,y,x=[a[s+'_um'] for s in 'zyx']
            ix=analytic_mask(p,a['design_x_um'],a['design_y_um'],a['design_z_um'])
            n2,clad=p['material']['n']**2,p['cladding_index']**2
            design=a['design_epsilon'];design_high=design>(clad+n2)/2
            actual=analytic_mask(p,x,y,z);classic=clad+actual*(n2-clad);native_eps=a['epsilon']
            # Normalize both by retained dielectric contrast and by the full absolute material distribution.
            material_l1=float(np.sum(abs(native_eps-classic))/np.sum(abs(classic-clad)))
            all_l1=float(np.sum(abs(native_eps-classic))/np.sum(abs(classic)))
            volume=float(design_high.sum()/r**3);volume_error=abs(volume/profile['retained_volume_um3']-1)
            field=a['fields'];t=a['probe_times_fs'];E=a['probe_electric'];period=c['wavelength_um']/.299792458
            gates={'analytic_volume_vs_drawn_polygon':abs(geo_volume/profile['retained_volume_um3']-1)<=1e-12,
                   'all_input_voxels_match_exact_profile':bool(np.array_equal(ix,design_high)),
                   'finite_nonzero_native_fields_and_probe':bool(np.isfinite(field).all() and np.isfinite(E).all() and np.linalg.norm(E)>0 and np.linalg.norm(field)>0),
                   'normal_native_material_relative_l1':material_l1<=limits['normal_native_sampled_material_relative_l1_vs_binary']}
            if r==32:gates['fine_occupied_volume']=volume_error<=limits['maximum_fine_relative_occupied_volume_error']
            raw[key]=field.copy() if r==24 else None;probes[key]=period_response(t,E[:,1],period)
            cases[key]={**native,'real_grid_zyx':list(field.shape[1:]),'native_steps':m['time_steps'],
                    'native_seconds':m['timings']['total_s'],'film_profile':profile,'modeled_cross_section_um2':geo_area,
                    'analytic_volume_um3':profile['retained_volume_um3'],'design_voxel_volume_um3':volume,'relative_voxel_volume_error':volume_error,
                    'binary_voxel_membership_mismatches':int(np.count_nonzero(ix!=design_high)),
                    'native_epsilon_vs_analytic_L1_per_core_contrast':material_l1,'native_epsilon_vs_analytic_L1_per_full_domain':all_l1,
                    'native_bulk_material_check':m['material_grid_check'],'field_peak':float(abs(field).max()),
                    'probe_Ey_harmonic':probes[key],'gates':gates}
    reference=raw['a0-r24'].astype(np.float64)
    difference=raw['a15-r24'].astype(np.float64)-reference
    delta=float(np.sqrt(np.sum(difference**2,dtype=np.float64)/np.sum(reference**2,dtype=np.float64)))
    phase=None;coarse=probes['a15-r24'];fine=probes['a15-r32']
    if 'three_cycle_re_im' in coarse and 'three_cycle_re_im' in fine:
        phase=float(np.angle(complex(*fine['three_cycle_re_im'][-1])/complex(*coarse['three_cycle_re_im'][-1])))
    phase_qualified=bool(phase is not None and coarse['qualified'] and fine['qualified'] and abs(phase)<=.1)
    mpb,tidy=load(state/'mpb.json'),load(state/'tidy3d.json')
    modes={};p=control['modes']['gates']
    for angle in control['fixed']['sidewall_angles_deg']:
        left=[r for r in mpb if r['angle_deg']==angle];right=[r for r in tidy if r['angle_deg']==angle]
        fine_delta=abs(left[-1]['n_eff']-right[-1]['n_eff']);lm=abs(left[-1]['n_eff']-left[0]['n_eff']);rt=abs(right[-1]['n_eff']-right[0]['n_eff'])
        modes[str(angle)]={'mpb':left,'tidy3d':right,'fine_absolute_n_difference':fine_delta,
            'mpb_refinement_change':lm,'tidy3d_refinement_change':rt,
            'gates':{'fine_agreement':fine_delta<=p['largest_fine_absolute_index_disagreement'],'mpb_mesh':lm<=p['maximum_MPB_coarse_to_fine_change'],
                     'tidy3d_mesh':rt<=p['maximum_Tidy3D_coarse_to_fine_change'],'bound_quasi_TE':all(v['lateral_ex_fraction']>.60 and 1.44<v['n_eff']<3.48 for v in left+right)}}
    ordering={k:all(modes[str(a)][k][-1]['n_eff']<modes[str(b)][k][-1]['n_eff'] for a,b in zip((-12,0),(0,15))) for k in ('mpb','tidy3d')}
    mask_record=load(state/'mask-lineage.json')
    actual_mask=load(state/'a15-r24.json')['recipe']['rails'][0]['mask_width_um']
    nominal=control['fixed']['mask_width_um']
    return {'schema':'isophotonix-etched-profile-native','version':1,'protocol_sha256':DIGEST,'mask':mask_record,
        'mask_coordinate_precision':{'nominal_width_um':nominal,'actual_imported_width_um':actual_mask,
            'difference_um':actual_mask-nominal,'database_unit_um':mask_record['import_report']['precision_um'],
            'comparison_basis':'All native fields and both independent local mode engines used the imported width after GDS coordinate rounding.'},
        'native_3d_cases':cases,'same_grid_15_vs_0_degree_relative_field_L2':delta,'measurable_sidewall_field_effect':delta>=.005,
        'coarse_vs_fine_Ey_phase_difference_rad':phase,'coarse_vs_fine_Ey_phase_qualified':phase_qualified,
        'probe_qualification':'Last three complete cycles each fitted with cosine, sine, DC. Requires >8 samples/cycle, nonzero field, post-ramp data and <=2% complex movement.',
        'guided_modes':modes,'native_mode_angle_ordering':ordering,
        'all_geometry_field_and_mode_gates_pass':all(all(row['gates'].values()) for row in cases.values()) and delta>=.005 and
                       all(all(row['gates'].values()) for row in modes.values()) and all(ordering.values())}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',required=True,type=Path);ap.add_argument('--output','-o',required=True,type=Path)
    a=ap.parse_args();save(a.output,analyze(a.state))
