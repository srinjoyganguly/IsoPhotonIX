"""Collect settled direct-circuit comparisons with their native per-launch measurements."""
import argparse
import json
from pathlib import Path

from scripts.qualify_cascade_hierarchy import compare, cross_mesh


SUMMARY_KEYS = ('status','limits','qualification_counts','max_abs_delta_power','max_abs_delta_complex',
                'max_abs_delta_phase_rad','phase_pass_count','weak_pass_count','power_pass_count','complex_pass_count')


def compact(result):
    trimmed={k:result[k] for k in SUMMARY_KEYS}
    for key in ('reference_planes_um','external_ports','direct_source','component_sources',
                'maximum_native_mode_index_change','native_model_sources'):
        if key in result:
            trimmed[key]=result[key]
    trimmed['samples']=[[r['wavelength_um'],r['channel'],r['compact'],r['direct'],r['status']] for r in result['rows']]
    return trimmed


def acquisition(directory):
    report=json.loads((directory/'report.json').read_bytes())
    stages={}
    for name in report['input_ports']:
        measurement=json.loads((directory/(name+'.json')).read_bytes())
        reference=json.loads((directory/(name+'-reference.json')).read_bytes())
        stages[name]={kind:{k:measurement[kind][k] for k in ('settled','elapsed_fs','steps')}
                      for kind in ('reference','device')}
        stages[name]['recorded_total_seconds']=measurement['seconds']
        stages[name]['recorded_reference_seconds']=reference['seconds']
    return dict(solver=report['solver'],version=report['version'],device=report['actual_device'],
                all_stages_settled=report['all_stages_settled'],valid_bins=report['valid_bins'],stages=stages)


def assess(root, meshes, cap):
    comparisons={}
    for mesh in meshes:
        samples=compare(root,mesh,cap)
        samples={k:compact(v) for k,v in samples.items()}
        samples['acquisition']={label:acquisition(root/(f'r{mesh}-n{n}'+(f'-cap{cap}' if n==2 and cap!=140 else '')))
                                for label,n in [('child',1),('direct',2)]}
        comparisons[str(mesh)]=samples
    matched=compact(cross_mesh(root,cap)) if meshes==[16,20] else None
    return dict(schema='isophotonix-hierarchical-four-port-evidence-v1',protocol='cascaded-four-port-protocol.json',
                sample_columns=['wavelength_um','channel','composed_Re_Im','direct_Re_Im','status'],
                meshes=comparisons,cross_mesh=matched,
                cross_mesh_sample_columns=['wavelength_um','channel','direct_r16_Re_Im','direct_r20_Re_Im','status'],
                scope='Four single-mode ports at three wavelengths. At each mesh each source has independent finite-height device and straight-reference fields.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--meshes',nargs='+',type=int,choices=(16,20),default=[16,20])
    parser.add_argument('--cap',type=int,choices=(140,300),default=300)
    parser.add_argument('--studio',type=Path,help='completed desktop and phone browser receipt')
    args=parser.parse_args()
    record=assess(args.root,sorted(set(args.meshes)),args.cap)
    if args.studio:
        receipts=json.loads(args.studio.read_bytes())
        if (sorted(row['viewport_css_px'] for row in receipts)!=[390,1440]
                or any(not all(row.get(k) is True for k in ('positive_lvs','swapped_lvs_rejected',
                             'displaced_reference_rejected','reopened_model_identical','hierarchy_python_and_notebook_exported'))
                       or row['errors'] or row['external'] for row in receipts)):
            raise ValueError('Incomplete circuit Studio browser evidence.')
        record['studio']=receipts
    with args.output.open('x') as f:
        json.dump(record,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
