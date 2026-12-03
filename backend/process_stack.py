"""Bounded, explicit GDS layer-to-material mapping and portable cell hierarchy."""
import copy
import hashlib
import json
import math
import re

from .geometry_draft import EPS, _name, _number, _record, validate_geometry, validate_material


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _integer(value,limit,label):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f'{label} must be an integer from zero to {limit}.')
    return value


def validate_process(value):
    _record(value,{'schema','schema_version','layers'},label='Process stack')
    if value['schema']!='isophotonix-process' or type(value['schema_version']) is not int or value['schema_version']!=1:
        raise ValueError('Expected an isophotonix-process v1 stack.')
    if not isinstance(value['layers'],list) or not 1<=len(value['layers'])<=64:
        raise ValueError('A process stack requires 1–64 layer/datatype mappings.')
    seen,materials,layers=set(),{},[]
    for row in value['layers']:
        _record(row,{'name','layer','datatype','material','z_min_um','z_max_um'},label='Process layer')
        pair=(_integer(row['layer'],65535,'GDS layer'),_integer(row['datatype'],65535,'GDS datatype'))
        material=validate_material(row['material'])
        if pair in seen or materials.get(material['id'],material)!=material:
            raise ValueError('Each layer/datatype pair and each material identity must have one definition.')
        seen.add(pair);materials[material['id']]=material
        low,high=(_number(row[k],-500,500,k) for k in ('z_min_um','z_max_um'))
        if high-low<.001-EPS:
            raise ValueError('Every mapped layer must have positive height of at least 0.001 µm.')
        if any(l['material']['id']==material['id'] and abs(l['z_min_um']-low)<=EPS and
               abs(l['z_max_um']-high)<=EPS for l in layers):
            raise ValueError('Two GDS pairs have indistinguishable material and height. Use distinct physical layer definitions.')
        layers.append(dict(name=_name(row['name']),layer=pair[0],datatype=pair[1],z_min_um=low,z_max_um=high,material=material))
    return {'schema':'isophotonix-process','schema_version':1,'layers':layers}


def suggest_process(geometry):
    scene=validate_geometry(geometry)
    materials={m['id']:m for m in scene.get('materials',[])}
    unique={}
    for obj in scene['objects']:
        mat=materials.get(obj.get('material_id'))
        if mat is None:
            n=obj['refractive_index']
            mat={'id':'scalar-'+hashlib.sha256(str(float(n)).encode()).hexdigest()[:10],'name':f'Scalar n={n:g}',
                 'model':'constant-nk','n':n,'k':0.,'reference_wavelength_um':1.55,'source':'Original scene scalar index.',
                 'notes':'Scalar lossless geometry value, with no broadband characterization.'}
        z,h=obj['position']['z'],obj['size']['z']
        unique[(mat['id'],z-h/2,z+h/2)] = mat
    layers=[{'name':f'{m["name"][:68]} layer {i}','layer':i,'datatype':0,'material':copy.deepcopy(m),
             'z_min_um':key[1],'z_max_um':key[2]} for i,(key,m) in enumerate(sorted(unique.items()),1)]
    return validate_process({'schema':'isophotonix-process','schema_version':1,'layers':layers})


def mapped_layer(obj, scene_materials, process):
    z,h=obj['position']['z'],obj['size']['z']
    def match(row):
        m=row['material']
        same=(m==scene_materials[obj['material_id']] if 'material_id' in obj else
              m['model']=='constant-nk' and m['k']==0 and abs(m['n']-obj['refractive_index'])<=EPS)
        return same and abs(row['z_min_um']-(z-h/2))<=EPS and abs(row['z_max_um']-(z+h/2))<=EPS
    rows=[r for r in process['layers'] if match(r)]
    if len(rows)!=1:
        raise ValueError(f'Object {obj["id"]} needs one explicit matching material and Z range in the process stack.')
    return rows[0]


def _cell_name(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_?$-]{1,32}',value):
        raise ValueError('Supported GDS cell names use 1–32 ASCII letters, digits, _, ?, $, or -.')
    return value


def _xy(value):
    if not isinstance(value,(list,tuple)) or len(value)!=2:
        raise ValueError('Expected an XY pair in µm.')
    return [float(_number(x,-2000,2000,'cell coordinate')) for x in value]


def validate_hierarchy(value):
    _record(value,{'schema','schema_version','top_cell','cells','precision_um'},label='GDS hierarchy')
    if value['schema']!='isophotonix-gds-hierarchy' or type(value['schema_version']) is not int or value['schema_version']!=1:
        raise ValueError('Expected an isophotonix-gds-hierarchy v1 record.')
    top=_cell_name(value['top_cell']);prec=_number(value['precision_um'],.000001,.1,'database unit in µm')
    if not isinstance(value['cells'],list) or not 1<=len(value['cells'])<=512:
        raise ValueError('GDS exchange supports 1–512 cells.')
    cells=[];items=0;vertices=0
    for cell in value['cells']:
        _record(cell,{'name','polygons','references'},label='GDS cell')
        name=_cell_name(cell['name'])
        poly,refs=[],[]
        if not all(isinstance(cell[k],list) for k in ('polygons','references')):
            raise ValueError('Cell polygons and references must be arrays.')
        items+=len(cell['polygons'])+len(cell['references'])
        if items>4096:raise ValueError('GDS library exceeds 4,096 stored elements.')
        for row in cell['polygons']:
            _record(row,{'layer','datatype','points'},label='GDS boundary')
            pts=row['points']
            if not isinstance(pts,list) or not 3<=len(pts)<=8190:raise ValueError('Unsupported GDS boundary vertex count.')
            vertices+=len(pts)
            if vertices>80000:raise ValueError('GDS exchange exceeds 80,000 stored boundary vertices.')
            poly.append({'layer':_integer(row['layer'],65535,'layer'),'datatype':_integer(row['datatype'],65535,'datatype'),
                         'points':[_xy(p) for p in pts]})
        for row in cell['references']:
            _record(row,{'cell','origin','rotation_rad','magnification','x_reflection'},label='GDS reference')
            if type(row['x_reflection']) is not bool:raise ValueError('GDS reflection flag must be boolean.')
            refs.append(dict(cell=_cell_name(row['cell']),origin=_xy(row['origin']),rotation_rad=_number(row['rotation_rad'],-4*math.pi,4*math.pi),
                             magnification=_number(row['magnification'],.001,1000),x_reflection=row['x_reflection']))
        cells.append(dict(name=name,polygons=poly,references=refs))
    by_name={c['name']:c for c in cells}
    if len(by_name)!=len(cells) or top not in by_name:raise ValueError('GDS cell names must be unique and include the selected root.')
    memo={}
    def count(name,active):
        if name in active or len(active)>32:raise ValueError('Cycles and hierarchies deeper than 32 levels are unsupported.')
        if name not in by_name:raise ValueError('GDS reference points to an undefined cell.')
        if name in memo:return memo[name]
        cell=by_name[name];n=len(cell['polygons'])+len(cell['references'])
        for ref in cell['references']:
            n+=count(ref['cell'],active|{name})
            if n>4096:raise ValueError('Expanded cell hierarchy exceeds 4,096 boundaries.')
        memo[name]=n
        return n
    if count(top,set())<1 or len(memo)!=len(cells) or not any(c['polygons'] for c in cells):
        raise ValueError('The selected root must reach all cells and contain at least one mask boundary.')
    return dict(schema='isophotonix-gds-hierarchy',schema_version=1,top_cell=top,cells=cells,precision_um=prec)
