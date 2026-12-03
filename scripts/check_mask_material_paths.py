"""Read the same hierarchical controls in KLayout and independent gdstk mask booleans."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.layout_lvs import compare_layout


def independent(path,spec):
    import gdstk
    import math
    lib=(gdstk.read_oas if path.suffix=='.oas' else gdstk.read_gds)(path,unit=1e-6)
    polygons=lib[spec['top_cell']].get_polygons(layer=spec['layer'][0],datatype=spec['layer'][1])
    components=gdstk.boolean(polygons,[],'or',precision=lib.precision/lib.unit)
    points={}
    for inst in spec['instances']:
        angle=math.radians(inst['angle_deg'])
        for pin in spec['cells'][inst['cell']]:
            x,y=pin['center_um']
            x+= (-1 if pin['outward']=='+x' else 1)*lib.precision/lib.unit
            if inst['mirror_x']:
                y=-y
            points[(inst['id'],pin['name'])]=(inst['origin_um'][0]+x*math.cos(angle)-y*math.sin(angle),
                                          inst['origin_um'][1]+x*math.sin(angle)+y*math.cos(angle))
    groups=[]
    for island in components:
        inside=gdstk.inside(list(points.values()),[island])
        pins=tuple(sorted(pin for pin,hit in zip(points,inside,strict=True) if hit))
        if pins:
            groups.append(pins)
    return sorted(groups)


def evaluate():
    import gdstk
    import klayout.db as db
    fixture=Path(__file__).resolve().parents[1]/'examples/hierarchical-coupler'
    base=(fixture/'design.gds').read_bytes()
    schematic=json.loads((fixture/'schematic.json').read_bytes())
    rows=[]
    with TemporaryDirectory() as temp:
        for name,expected in [('nominal','pass'),('rotate-and-mirror','pass'),('interior-open','fail'),
                              ('internal-bridge','fail'),('top-level-bridge','fail'),('swapped-internal-paths','fail')]:
            design=db.Layout()
            design.read_bytes(base)
            spec=deepcopy(schematic)
            layer=design.find_layer(1,0)
            child=design.cell('COUPLER')
            top=design.cell('NETWORK')
            if name=='interior-open':
                rails=db.Region(child.begin_shapes_rec(layer))-db.Region(db.Box(-25,-800,25,0))
                child.shapes(layer).clear()
                child.shapes(layer).insert(rails)
            elif name=='internal-bridge':
                child.shapes(layer).insert(db.Box(-25,-500,25,500))
            elif name=='top-level-bridge':
                top.shapes(layer).insert(db.Box(575,-1500,625,1500))
            elif name=='swapped-internal-paths':
                spec['conductor_groups']['COUPLER']=[['left_lower','right_upper'],['left_upper','right_lower']]
            elif name=='rotate-and-mirror':
                tr=db.Trans(1,True,1200,-800)
                top.transform(tr)
                for inst in spec['instances']:
                    p=tr*db.Point(*(round(v/design.dbu) for v in inst['origin_um']))
                    inst.update(origin_um=[p.x*design.dbu,p.y*design.dbu],angle_deg=90,mirror_x=True)
            for ext in ('.gds','.oas'):
                path=Path(temp)/(name+ext)
                design.write(str(path))
                raw=path.read_bytes()
                result=compare_layout(raw,spec)
                other=independent(path,spec)
                info=result['material_continuity']
                if (result['status']!=expected or other!=info['actual_top_material_paths']
                        or (name=='top-level-bridge' and {x['scope'] for x in info['issues']}!={'NETWORK'})):
                    raise ValueError(f'{name}{ext}: independent physical topology or negative control disagrees.')
                rows.append(dict(case=name,format=ext[1:],expected=expected,observed=result['status'],
                                 native_pin_groups=info['actual_top_material_paths'],gdstk_groups_identical=True,
                                 discrepancies=[q.get('scope',q['type']) for q in result['issues']]))
    return dict(schema='isophotonix-material-path-controls-v1',input_gds_sha256=hashlib.sha256(base).hexdigest(),
                native_klayout=db.__version__,independent_gdstk=gdstk.__version__,cases=rows,
                physical_grid_nm=1,scope='Physical connectivity of optical silicon between the named pins on the mapped layer.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    options=p.parse_args()
    record=evaluate()
    with options.output.open('x') as f:
        json.dump(record,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
