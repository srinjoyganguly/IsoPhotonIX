"""Check user mask rules against analytic fixtures and a second native KLayout GDS reader."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.gds_worker import dispatch

MACRO = """include RBA
require 'json'
cases = JSON.parse(File.read($cases))
out = []
cases.each do |c|
  d = RBA::Layout.new
  d.read(c['file'])
  top = d.cell(c['top'])
  counts = []
  c['rules'].each do |rule|
    idx = d.find_layer(rule['layer'],rule['datatype'])
    region = idx.nil? ? RBA::Region.new : RBA::Region.new(top.begin_shapes_rec(idx))
    region.min_coherence = true
    region.merge
    w = (rule['min_width_um'] / d.dbu).round
    g = (rule['min_space_um'] / d.dbu).round
    counts << [region.width_check(w).size, region.space_check(g).size, region.count, region.area * d.dbu**2]
  end
  out << {name:c['name'],native_counts:counts,cell_count:d.cells,reference_count:d.each_cell.map{|v| v.each_inst.count}.sum,dbu_um:d.dbu}
end
File.write($output,JSON.generate({version:RBA::Application.instance.version,cases:out}))
"""


def fixtures():
    example=json.loads((ROOT/'examples/process-mask-project.json').read_bytes())
    seed=example['geometry']['objects'][0]
    material=example['geometry']['materials'][0]
    seed=deepcopy(seed)
    seed.pop('component_id',None)
    material=next(m for m in example['geometry']['materials'] if m['id']==seed['material_id'])
    process={**example['process'],'layers':[deepcopy(example['process']['layers'][0])]}
    scene={**example['geometry'],'objects':[],'materials':[material],'components':[]}
    scene.pop('connections',None)
    def solid(identity,x,y,width=.2,length=1.,rotation=0):
        return {**seed,'id':identity,'name':identity,'kind':'box','position':dict(x=x,y=y,z=0.),'size':dict(x=length,y=width,z=.22),'rotation_deg':rotation}
    def rules(w,s,t=.22,tag=(7,3)):
        return {'schema':'isophotonix-mask-rules','schema_version':1,'layers':[dict(layer=tag[0],datatype=tag[1],min_width_um=w,min_space_um=s,min_thickness_um=t)]}
    strips=[solid('strip-a',.5,.1),solid('strip-b',.5,.4)]
    def case(name,objects,deck,expected):return (name,{**scene,'name':name,'objects':objects},process,deck,expected)
    yield case('rectangular-equality',strips,rules(.2,.1),[(0,0,0,2)])
    yield case('one-dbu-over-width-space-thickness',strips,rules(.201,.101,.221),[(2,1,1,2)])
    yield case('common-edge-join',[strips[0],solid('strip-b',1.5,.1)],rules(.2,.1),[(0,0,0,1)])
    yield case('corner-contact',[strips[0],solid('strip-b',1.5,.3)],rules(.2,.1),[(0,2,0,2)])
    points=lambda p:[dict(x=x,y=y) for x,y in p]
    annulus={**solid('rectangular-annulus',0,0,2,3),'kind':'polygon',
             'vertices':points([(-1.5,-1),(1.5,-1),(1.5,1),(-1.5,1)]),
             'holes':[points([(-.2,-.8),(-.2,.8),(.2,.8),(.2,-.8)])]}
    yield case('hole-rim-and-opening-equality',[annulus],rules(.2,.4),[(0,0,0,1)])
    yield case('hole-rim-and-opening-under-limit',[annulus],rules(.201,.401),[(2,1,0,1)])
    angled=[solid('oblique-strip',0,0,rotation=30)]
    exact=[solid('grid-exact-oblique-strip',0,0,rotation=math.degrees(math.atan2(3,4)))]
    yield case('three-four-five-rotation-width-equality',exact,rules(.2,.1),[(0,0,0,1)])
    yield case('three-four-five-rotation-subminimum',exact,rules(.201,.1),[(1,0,0,1)])
    # At 30°, rounding vertices to integer nm gives edge vectors (866,500) and (-100,174).
    # An independent dot product predicts two acute inside corners (native zero-distance markers).
    # The parallel edges also violate 202 nm but do not violate 198 nm.
    assert 0 < 866*(-100)+500*174 and 198 < abs(866*174+500*100)/math.hypot(866,500) < 202
    yield case('thirty-degree-grid-acute-corners',angled,rules(.198,.1),[(2,0,0,1)])
    yield case('thirty-degree-grid-acute-corners-and-width',angled,rules(.202,.1),[(3,0,0,1)])
    complex_deck=rules(.501,.2)
    complex_deck['layers']+=rules(.2,.2,tag=(30,1))['layers']
    yield 'hierarchy-two-rotations-and-upper-ring',example['geometry'],example['process'],complex_deck,[(2,0,0,2),(0,0,0,2)]
    unused=deepcopy(process);unused['layers'].append({**unused['layers'][0],'name':'Unoccupied mask','layer':90,'z_min_um':2.,'z_max_um':2.22})
    yield 'unoccupied-layer', {**scene,'name':'Empty layer control','objects':strips},unused,rules(.2,.1,tag=(90,3)),[(0,0,0,0)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--klayout',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--scratch-parent',type=Path)
    args=parser.parse_args()
    def native(path):
        return subprocess.check_output(['wslpath','-w',str(path)],text=True).strip() if args.klayout.suffix.lower()=='.exe' else str(path)
    def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with tempfile.TemporaryDirectory(dir=args.scratch_parent,prefix='isophotonix-mask-drc-audit-') as temp:
        root=Path(temp);before=root.stat().st_blocks*512
        audit=[];reports=[]
        for name,geometry,process,deck,expected in fixtures():
            src=dict(geometry=geometry,process=process)
            out=dispatch('export',src);mask=root/(name+'.gds')
            mask.write_bytes(base64.b64decode(out['gds_base64'],validate=True))
            report=dispatch('drc',{**src,'rules':deck})
            rows=report['layers']
            got=[tuple(l['checks'].get(k,{}).get('violations',0) for k in ('width','space','thickness'))+(l['merged_polygons'],) for l in rows]
            if got!=expected:raise AssertionError((name,got,expected))
            assert report['total_violations']==sum(sum(x[:3]) for x in expected)
            assert report['status']==('fail' if report['total_violations'] else 'inconclusive' if any(r[3]==0 for r in expected) else 'pass')
            assert report['gds_sha256']==hashlib.sha256(mask.read_bytes()).hexdigest()
            assert report['cell_count']==out['report']['cell_count'] and report['reference_count']==out['report']['reference_count']
            if name.startswith('thirty-degree-'):assert sum(v['distance_dbu']==0 for v in report['markers'])==2
            if name=='corner-contact':assert all(m['distance_dbu']==0 for m in report['markers'])
            if name=='one-dbu-over-width-space-thickness':
                assert sorted(m['distance_dbu'] for m in report['markers'])==[100,200,200]
            audit.append({'name':name,'file':native(mask),'top':report['top_cell'],'rules':deck['layers']})
            reports.append({'case':name,'expected_width_space_thickness_and_polygons':expected,'measured':rows,'status':report['status'],
                            'gds_sha256':report['gds_sha256'],'rules':deck,'edges':report['markers'],'source_grid_um':report['precision_um'],
                            'reference_count':report['reference_count'],'cell_count':report['cell_count']})
        inputs=root/'cases.json';dump(inputs,audit);ruby=root/'check.rb';ruby.write_text(MACRO);output=root/'native.json'
        subprocess.run([str(args.klayout),'-b','-r',native(ruby),'-rd','cases='+native(inputs),'-rd','output='+native(output)],check=True,timeout=75)
        native_report=json.loads(output.read_bytes())
        for case,other in zip(reports,native_report['cases'],strict=True):
            assert case['case']==other['name'] and case['reference_count']==other['reference_count'] and case['cell_count']==other['cell_count']
            for row,n in zip(case['measured'],other['native_counts'],strict=True):
                assert n[:3]==[row['checks']['width']['violations'],row['checks']['space']['violations'],row['merged_polygons']]
                assert abs(row['mask_area_um2']-n[3])<1e-9
        allocated=sum(e.stat().st_blocks*512 for e in [root,*root.rglob('*')])
    assert not root.exists()
    result={'schema':'isophotonix-mask-drc-qualification-v1','source':'scripts/verify_mask_drc.py','cases':reports,'native_batch':native_report,
            'analytic_controls':'Explicit rectangle widths, gaps, shared edges, corner contact, inner wall, hole dimensions and process thickness. An integer-grid 3:4:5 rotation preserves the exact width. At 30 degrees independent quantized-edge dot products predict two acute-corner markers; a third marker appears only when the interior normal width falls below the rule. The separate installed KLayout reader checks the same exported hierarchy without using the Python binding.',
            'scratch_allocated_bytes':{'initial':before,'before_cleanup':allocated,'after_cleanup':0},'passed':True}
    dump(args.receipt,result);print(len(reports),'analytical cases and native batch reader passed')


if __name__=='__main__':main()
