"""Bind an actual two-coupler hierarchical mask to its electromagnetic and schematic comparisons."""
import argparse
import json
from pathlib import Path

from backend.calibrated_network import compare_hierarchy,model_from_calibration,reduce_hierarchy
from backend.layout_lvs import compare_layout


def circuit(unit, swapped=False):
    names=[p['name'] for p in unit['ports']]
    connections=[dict(a=['first','right_'+lane],b=['second','left_'+other],length_um=0.)
                 for lane,other in zip(('lower','upper'),('upper','lower') if swapped else ('lower','upper'),strict=True)]
    return dict(schema='isophotonix-circuit',schema_version=1,models={'coupler':unit},
                instances=[{'id':name,'model':'coupler'} for name in ('first','second')],connections=connections,
                external_ports=[dict(name=n,endpoint=['first' if n.startswith('left') else 'second',n]) for n in names])


def schematic(model,graph):
    half=abs(model['ports'][0]['x'])
    return dict(schema='isophotonix-abutment-lvs-v1',top_cell='NETWORK',layer=[1,0],
                cells={'COUPLER':[dict(name=p['name'],outward='-x' if p['inward_sign']==1 else '+x',
                                       center_um=[p['x'],p['y']],width_um=model['width']) for p in model['ports']]},
                instances=[dict(id=name,cell='COUPLER',origin_um=[origin,0.],angle_deg=0,mirror_x=False)
                           for name,origin in [('first',-half),('second',half)]],
                connections=[{'a':e['a'],'b':e['b']} for e in graph['connections']],
                external_ports=[e['endpoint'] for e in graph['external_ports']])


def dump(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


def inspect(root,out):
    import klayout.db as db
    from tempfile import TemporaryDirectory
    unit=model_from_calibration(root/'r16-n1')
    mask=(root/'mask-2'/'design.gds').read_bytes()
    model=json.loads((root/'mask-1'/'model.json').read_bytes())
    nominal=circuit(unit);swapped=circuit(unit,True)
    good=schematic(model,nominal)
    bad=schematic(model,swapped)
    half=abs(model['ports'][0]['x'])
    origins={'first':-half,'second':half}
    normal=compare_layout(mask,good)
    negative=compare_layout(mask,bad)
    # A physical conductor omitted at one declared pin is incompatible even if instances touch by name.
    layout=db.Layout()
    layout.read_bytes(mask)
    child=layout.cell('COUPLER')
    layer=layout.find_layer(1,0)
    eps=layout.dbu
    missing=db.Box(round((half-.10)/eps),round(-1.6/eps),round((half+.1)/eps),round(-.9/eps))
    cut=db.Region(child.begin_shapes_rec(layer))-db.Region(missing)
    child.shapes(layer).clear()
    child.shapes(layer).insert(cut)
    with TemporaryDirectory() as temp:
        edited=Path(temp)/'physical-cut.oas'
        layout.write(str(edited))
        open_pin=compare_layout(edited.read_bytes(),good)
    if normal['status']!='pass' or negative['status']!='fail' or open_pin['status']!='fail':
        raise ValueError('The registered connectivity controls did not distinguish the physical defects.')
    for name,doc in [('schematic',good),('swapped-schematic',bad),('placements',origins),('network-r16',nominal),
                     ('hierarchical-model-r16',reduce_hierarchy(nominal,origins)),
                     ('lvs',{'nominal':normal,'swapped':negative,'incomplete_physical_pin':open_pin})]:
        dump(out/(name+'.json'),doc)


def compare(root,mesh,cap):
    child=model_from_calibration(root/f'r{mesh}-n1')
    direct=model_from_calibration(root/(f'r{mesh}-n2'+(f'-cap{cap}' if cap!=140 else '')))
    half=abs(child['ports'][0]['reference_plane_um'])
    placements={'first':-half,'second':half}
    return {name:compare_hierarchy(circuit(child,swap),direct,placements) for name,swap in [('correct',False),('swapped',True)]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',type=int,choices=(16,20))
    parser.add_argument('--cap',type=int,choices=(140,300),default=300)
    args=parser.parse_args()
    if args.compare:
        dump(args.output,compare(args.root,args.compare,args.cap))
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        inspect(args.root,args.output)
