"""Independently integrate the saved local Tidy3D and MPB fields on their physical transverse grids."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.mode_area import dual_widths, electric_mode_area

PROTOCOL=ROOT/'docs/verification/strip-mode-area-protocol.json'
FINE=ROOT/'docs/verification/strip-mode-area-refinement-protocol.json'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rel(actual,reference):
    return (np.abs(np.asarray(actual)-reference)/np.abs(reference)).tolist()


def stored(folder,n,lossless=False):
    stem=f'tidy-r{n}'+('-lossless' if lossless else '-native')
    origin=folder/(stem+'.json');doc=read(origin);raw=folder/doc['array_file']
    if doc['array_sha256']!=sha(raw) or doc['protocol_sha256']!=sha(PROTOCOL if n<=90 else FINE):
        raise ValueError('Saved field identity changed for '+stem)
    with np.load(raw,allow_pickle=False) as a:
        weights=[dual_widths(a[k],edge) for k,edge in zip(('y_um','z_um'),a['monitor_bounds_yz_um'],strict=True)]
        area=weights[0][:,None]*weights[1][None,:]
        fields=a['electric']
        own=electric_mode_area(fields,area)
        one=electric_mode_area(np.ones_like(fields[0]),area)
        aperture=np.prod(np.diff(a['monitor_bounds_yz_um'],axis=1))
        scaled=electric_mode_area(fields*(2-1.5j),area)
        native=a['native_mode_area_um2']
        np.testing.assert_array_equal(native,doc['native_area_um2'])
        power=(np.abs(fields.astype(complex))**2*area).sum(axis=(-2,-1))
        fractions=power/power.sum(axis=1,keepdims=True)
        assert list(fractions.argmax(axis=1))==[1,2]
        corrections={'uniform_aperture_relative_error':float(abs(one-aperture)/aperture),
                     'complex_scaling_relative_error':max(rel(scaled,own)),
                     'vendor_differential_area_max_absolute_um2':float(abs(area-a['vendor_differential_area_um2']).max()),
                     'reconstructed_native_relative_error':rel(own,native)}
        coords=hashlib.sha256(a['y_um'].tobytes()+a['z_um'].tobytes()+a['monitor_bounds_yz_um'].tobytes()).hexdigest()
        return {**doc,'local_array_record_sha256':sha(origin),'axes_sha256':coords,'reconstructed_area_um2':own.tolist(),
                'component_l2_fraction_Ex_Ey_Ez':fractions.tolist(),'aperture_area_um2':float(aperture),
                'dual_width_range_um':[[float(np.min(w)),float(np.max(w))] for w in weights],**corrections}


def historical(path, folder):
    case=next(v for v in read(path)['cases'] if v['id']=='tidy3d-strip-plugin')
    rows=[]
    for control in [*case['refinement'],case['domain_check']]:
        row={'resolution_cells_per_um':control['resolution_cells_per_um'],'span_um':control['transverse_span_um']}
        for key in ('te','tm'):
            checkpoint=next(i for i in control['modes'][key] if i['frequency_ratio']==1)
            archive=folder/checkpoint['field_file']
            if sha(archive)!=checkpoint['field_sha256']:
                raise ValueError('Historical native MPB fields differ from the original recorded digest.')
            with np.load(archive,allow_pickle=False) as a:
                f=np.moveaxis(a['electric'],-1,0)
                widths=[]
                for name,span in zip(('y_um','z_um'),row['span_um']):
                    x=a[name];delta=span/len(x)
                    np.testing.assert_allclose(np.diff(x),delta,rtol=0,atol=1e-12)
                    widths.append(dual_widths(x,[x[0]-delta/2,x[-1]+delta/2]))
                measurement=float(electric_mode_area(f,widths[0][:,None]*widths[1][None,:]))
            row[key]={'raw_file':archive.name,'raw_sha256':sha(archive),'neff':checkpoint['neff'],
                      'native_area_um2':checkpoint['mode_area_um2'],'reconstructed_area_um2':measurement,
                      'relative_error':abs(measurement-checkpoint['mode_area_um2'])/checkpoint['mode_area_um2']}
        rows.append(row)
    return rows


def summary(records,published,mpb):
    areas=np.asarray([r['reconstructed_area_um2'] for r in records]);indices=np.asarray([[z[0] for z in r['neff']] for r in records])
    return {'grids':[r['grid_resolution'] for r in records],
            'area_um2':areas.tolist(),'neff_real':indices.tolist(),
            'area_relative_error_to_published_by_grid':[rel(a,published['published_area_um2']) for a in areas],
            'neff_relative_error_to_published_by_grid':[rel(n,published['published_neff']) for n in indices],
            'adjacent_area_relative_change_finer_denominator':[rel(a,b) for a,b in zip(areas[:-1],areas[1:])],
            'finest_relative_difference_to_mpb':rel(areas[-1],mpb),
            'mpb_relative_error_to_published':rel(mpb,published['published_area_um2'])}


def analyze(args):
    protocol=read(PROTOCOL);published=protocol['references'];g=protocol['gates']
    orig=ROOT/'docs/verification/public-component-comparisons.json'
    mpb=historical(orig,args.mpb);native=[stored(args.fields,n) for n in (15,30,60,90)]
    loss=stored(args.fields,90,True)
    np.testing.assert_array_equal(native[-1]['axes_sha256'],loss['axes_sha256'])
    fine_mpb=[mpb[-2][k]['reconstructed_area_um2'] for k in ('te','tm')]
    values=summary(native,published,fine_mpb)
    gates={'uniform_aperture':max(r['uniform_aperture_relative_error'] for r in native+[loss])<=g['analytical_relative'],
           'complex_scaling':max(r['complex_scaling_relative_error'] for r in native+[loss])<=g['analytical_relative'],
           'all_integrated_tidy_fields':max(max(r['reconstructed_native_relative_error']) for r in native+[loss])<=g['reconstructed_solver_relative'],
           'all_integrated_mpb_fields':max(r[k]['relative_error'] for r in mpb for k in ('te','tm'))<=g['reconstructed_solver_relative'],
           'finest_area_vs_published':[x<=g['relative_to_published'] for x in values['area_relative_error_to_published_by_grid'][-1]],
           'adjacent_60_to_90_area':[x<=g['last_two_adjacent_mesh_relative'] for x in values['adjacent_area_relative_change_finer_denominator'][-1]],
           'mpb_vs_finest_local_area':[x<=g['mpb_vs_finest_relative'] for x in values['finest_relative_difference_to_mpb']]}
    report={'schema':'isophotonix-strip-area-qualification','version':1,'protocol_sha256':sha(PROTOCOL),
            'method':'Integrate colocated (Ex,Ey,Ez) using clipped nonuniform dual widths for Tidy3D and the periodic cross-sectional area per cell for MPB.',
            'sources':{'published':protocol['source'],'official_lines':'95–105 and 119–122','historical_mpb_receipt_sha256':sha(orig)},
            'published':published,'local_solver_environment':'Tidy3D 2.11.2 CPU. Optional tidy3d-extras absent; the native solver warned about unavailable local subpixel averaging. The published output does not identify its version or discretization backend.',
            'order':['quasi-TE Ey-dominant','quasi-TM Ez-dominant'],'original':values,'thresholds':g,'original_gates':gates,
            'native_field_records':native,'mpb_reconstructed':mpb,'loss_removal_control':loss,
            'lossless_minus_complex_area_um2':(np.array(loss['reconstructed_area_um2'])-native[-1]['reconstructed_area_um2']).tolist(),
            'limitations':'The same operator and independently reconstructed quadrature agree on each saved field. This does not supply the missing published vector fields or establish the origin of their difference.'}
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.fine_report:
        extras=[stored(args.fields,n) for n in (120,150)];s=summary([native[-1],*extras],published,fine_mpb)
        ok={'quadrature':[max(x['reconstructed_native_relative_error'])<=g['reconstructed_solver_relative'] for x in extras],
            'two_consecutive_area_changes':[all(step[m]<=g['last_two_adjacent_mesh_relative'] for step in s['adjacent_area_relative_change_finer_denominator']) for m in (0,1)],
            'finest_area_vs_published':[x<=g['relative_to_published'] for x in s['area_relative_error_to_published_by_grid'][-1]],
            'finest_area_vs_mpb':[x<=g['mpb_vs_finest_relative'] for x in s['finest_relative_difference_to_mpb']]}
        addition={'schema':'isophotonix-strip-area-refinement','version':1,'protocol_sha256':sha(FINE),'primary_receipt_sha256':sha(args.report),
                  'summary':s,'supplemental_gates':ok,'native_field_records':extras}
        args.fine_report.write_text(json.dumps(addition,indent=2,allow_nan=False)+'\n')
        print('Fine:',s['area_um2'],ok)
    print('Primary:',values['area_um2'],gates)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fields',type=Path,required=True);p.add_argument('--mpb',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--fine-report',type=Path);analyze(p.parse_args())
