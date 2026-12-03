"""Metric, bounded GDSII exchange. Native gdstk is loaded only for import/export."""
import base64
from collections import defaultdict
from datetime import datetime
import hashlib
import math
from pathlib import Path
import tempfile

from .geometry_draft import EPS, material_reference_index, geometry_bounds, validate_geometry, validate_polygon
from .process_stack import canonical_sha, mapped_layer, validate_hierarchy, validate_process

MAX_GDS_BYTES=4*1024*1024
DBU=.001  # µm; the default stream uses µm user units and nm database units.


def _native():
    try:
        import gdstk
    except ImportError as exc:
        raise ValueError('GDS exchange requires the optional gds package or a registered local interpreter containing gdstk.') from exc
    return gdstk


def _mask(obj,tag,precision):
    gd=_native()
    kwargs={'layer':tag[0],'datatype':tag[1]}
    if obj['kind']=='box':
        a,b=obj['size']['x']/2,obj['size']['y']/2
        polys=[gd.rectangle((-a,-b),(a,b),**kwargs)]
    elif obj['kind']=='polygon':
        polys=[gd.Polygon([(p['x'],p['y']) for p in obj['vertices']],**kwargs)]
        if obj['holes']:
            holes=[gd.Polygon([(p['x'],p['y']) for p in hole]) for hole in obj['holes']]
            polys=gd.boolean(polys,holes,'not',precision=precision,**kwargs)
    elif obj['kind']=='cylinder':
        polys=[gd.ellipse((0,0),obj['radius'],tolerance=precision/2,**kwargs)]
    else:
        # Four separate annular sectors avoid keyhole bridges in the output.
        polys=[gd.ellipse((0,0),obj['radius'],inner_radius=obj['inner_radius'],initial_angle=i*math.pi/2,
                          final_angle=(i+1)*math.pi/2,tolerance=precision/2,**kwargs) for i in range(4)]
    if not polys:
        raise ValueError(f'Object {obj["id"]} vanished at the selected mask precision.')
    for poly in polys:
        poly.rotate(math.radians(obj['rotation_deg'])).translate(obj['position']['x'],obj['position']['y'])
    return polys


def _polygon_record(poly):
    return {'layer':poly.layer,'datatype':poly.datatype,'points':poly.points.tolist()}


def scene_hierarchy(scene,process,precision=DBU):
    materials={m['id']:m for m in scene.get('materials',[])}
    components={c['id']:c for c in scene.get('components',[])}
    members=defaultdict(list)
    for obj in scene['objects']:
        layer=mapped_layer(obj,materials,process)
        members[obj.get('component_id')].extend(_mask(obj,(layer['layer'],layer['datatype']),precision))
    top={'name':'TOP','polygons':[_polygon_record(p) for p in members[None]],'references':[]}
    cells={'TOP':top}
    for cid,c in components.items():
        pl=c['placement'];rotation=math.radians(pl['rotation_deg'])
        local=[]
        for p in members[cid]:
            q=p.copy().translate(-pl['x'],-pl['y']).rotate(-rotation)
            record=_polygon_record(q)
            # Floating-point noise from inverse rigid transforms cannot distinguish masks on this DBU.
            record['points']=[[round(x,12),round(y,12)] for x,y in record['points']]
            local.append(record)
        name='C_'+canonical_sha(local)[:24]
        cells.setdefault(name,{'name':name,'polygons':local,'references':[]})
        top['references'].append(dict(cell=name,origin=[pl['x'],pl['y']],rotation_rad=rotation,magnification=1.,x_reflection=False))
    return validate_hierarchy({'schema':'isophotonix-gds-hierarchy','schema_version':1,'top_cell':'TOP',
                               'precision_um':precision,'cells':list(cells.values())})


def _library(hierarchy):
    gd=_native()
    lib=gd.Library(name='IsoPhotonIX',unit=1e-6,precision=hierarchy['precision_um']*1e-6)
    cells={c['name']:lib.new_cell(c['name']) for c in hierarchy['cells']}
    for source in hierarchy['cells']:
        cell=cells[source['name']]
        for p in source['polygons']:
            cell.add(gd.Polygon(p['points'],layer=p['layer'],datatype=p['datatype']))
        for ref in source['references']:
            cell.add(gd.Reference(cells[ref['cell']],**{k if k!='rotation_rad' else 'rotation':v
                                                      for k,v in ref.items() if k!='cell'}))
    return lib,cells[hierarchy['top_cell']]


def _groups(cell):
    groups=defaultdict(list)
    for p in cell.get_polygons():groups[(p.layer,p.datatype)].append(p)
    return groups


def _unions(cell,process,precision):
    gd=_native()
    definitions={(r['layer'],r['datatype']):r for r in process['layers']}
    groups=_groups(cell)
    if set(groups)-set(definitions):
        raise ValueError('Process stack lacks a mapping for layer/datatype '+str(sorted(set(groups)-set(definitions))))
    unions={}
    for tag,group in groups.items():
        union=gd.boolean(group,[],'or',precision=precision)
        if not union or any(p.area()<=0 for p in group):
            raise ValueError(f'Layer {tag} contains geometry below the database-unit resolution.')
        unions[tag]=union
    for i,(tag,polys) in enumerate(unions.items()):
        a=definitions[tag]
        for other in list(unions)[:i]:
            b=definitions[other]
            if (a['material']['id']!=b['material']['id'] and
                min(a['z_max_um'],b['z_max_um'])-max(a['z_min_um'],b['z_min_um'])>EPS and
                gd.boolean(polys,unions[other],'and',precision=precision)):
                raise ValueError(f'Overlapping Z layers {tag} and {other} contain conflicting materials on the same mask area.')
    return groups,unions


def _verify_masks(expected,observed,grid,tolerance_um2=0.):
    gd=_native()
    if set(expected)!=set(observed):
        raise ValueError('Editor geometry and GDS hierarchy use different material-mask layers.')
    differences={}
    for tag,polys in expected.items():
        delta=gd.boolean(polys,observed[tag],'xor',precision=grid)
        area=sum(p.area() for p in delta)
        differences[f'{tag[0]}/{tag[1]}']=area
        if area>tolerance_um2:
            raise ValueError(f'Editor geometry and GDS hierarchy differ on {tag} by {area:.8g} µm².')
    return differences


def _stream(lib, stream_format="gds"):
    with tempfile.TemporaryDirectory(prefix='isophotonix-gds-') as tmp:
        path=Path(tmp)/'mask.gds'
        if stream_format == 'oasis':
            path = path.with_suffix('.oas')
            lib.write_oas(path, compression_level=6, validation='crc32')
        elif stream_format == 'gds':
            lib.write_gds(path,max_points=199,timestamp=datetime(2000,1,1))
        else:
            raise ValueError('Choose GDSII or OASIS exchange.')
        if path.stat().st_size>MAX_GDS_BYTES:
            raise ValueError('GDS exchange is limited to 4 MiB.')
        return path.read_bytes()


def _read_gds(data):
    gd=_native()
    if not isinstance(data,bytes) or not 6<=len(data)<=MAX_GDS_BYTES:
        raise ValueError('Expected a GDS file between 6 bytes and 4 MiB.')
    # Native parsers can ignore valid but unsupported stream elements; reject before reading.
    offset=0;records=0;ended=False
    while offset<len(data):
        if offset+4>len(data):raise ValueError('Truncated GDS record.')
        size=int.from_bytes(data[offset:offset+2],'big')
        if size<4 or size%2 or offset+size>len(data):raise ValueError('Malformed GDS record length.')
        kind=data[offset+2]
        if records==0 and (kind!=0 or size!=6):raise ValueError('Missing GDSII header.')
        if kind in (9,11,12,20,21,45):
            raise ValueError('GDS import supports BOUNDARY and single-cell SREF; PATH, AREF, TEXT, NODE and BOX require conversion to boundaries.')
        if kind in (43,44):
            raise ValueError('GDS properties are unsupported; remove or separately preserve them before import.')
        if kind==26 and size==6 and int.from_bytes(data[offset+4:offset+6],'big') & 6:
            raise ValueError('Absolute magnification or angle flags are unsupported in cell references.')
        if kind==4:
            ended=True
            if any(data[offset+size:]):raise ValueError('Unexpected records after GDS ENDLIB.')
            break
        records+=1;offset+=size
    if not ended:raise ValueError('Missing GDS ENDLIB.')
    with tempfile.TemporaryDirectory(prefix='isophotonix-gds-') as tmp:
        path=Path(tmp)/'input.gds';path.write_bytes(data)
        native_units=gd.gds_units(path)
        lib=gd.read_gds(path,unit=1e-6)
    return lib, native_units


def _decode(data, top_cell=None, stream_format='gds'):
    if stream_format == 'gds':
        lib, native_units = _read_gds(data)
    elif stream_format == 'oasis':
        if not isinstance(data, bytes) or len(data) > MAX_GDS_BYTES or not data.startswith(b'%SEMI-OASIS\r\n'):
            raise ValueError('Expected an OASIS stream up to 4 MiB.')
        gd = _native()
        with tempfile.TemporaryDirectory(prefix='isophotonix-oasis-') as tmp:
            path = Path(tmp) / 'mask.oas'
            path.write_bytes(data)
            valid, _ = gd.oas_validate(path)
            if valid is False:
                raise ValueError('OASIS validation signature does not match the file.')
            native_units = (1e-6, gd.oas_precision(path))
            lib = gd.read_oas(path, unit=1e-6)
        # These standard writer hints describe layout bounds, table offsets and storage.
        # gdstk and KLayout regenerate them. Physical and custom properties require mapping.
        library_hints = {'S_TOP_CELL', 'S_PATH_MAX_VERTICES', 'S_POLYGON_MAX_VERTICES',
                         'S_MAX_STRING_LENGTH', 'S_MAX_UNSIGNED_INTEGER_WIDTH',
                         'S_MAX_SIGNED_INTEGER_WIDTH', 'S_BOUNDING_BOXES_AVAILABLE'}
        cell_hints = {'S_CELL_OFFSET', 'S_BOUNDING_BOX'}
        if (any(p[0] not in library_hints for p in lib.properties) or
                any(p[0] not in cell_hints for cell in lib.cells for p in cell.properties)):
            raise ValueError('OASIS custom library or cell properties need a separate metadata mapping.')
    else:
        raise ValueError('Choose GDSII or OASIS exchange.')
    roots=[c.name for c in lib.top_level()]
    if top_cell is None:
        if len(roots)!=1:raise ValueError('Select one GDS top cell explicitly: '+', '.join(roots[:20]))
        top_cell=roots[0]
    by={c.name:c for c in lib.cells}
    if len(by)!=len(lib.cells) or top_cell not in by:raise ValueError('Choose a unique existing GDS cell.')
    cells=[];seen=set();pending=[top_cell]
    total_vertices = 0
    while pending:
        name=pending.pop()
        if name in seen:continue
        if name not in by:raise ValueError('Unresolved GDS cell reference.')
        seen.add(name);cell=by[name]
        if cell.labels or cell.paths:raise ValueError('Convert labels and paths explicitly before importing.')
        refs, polygons = [], []
        for ref in cell.references:
            if ref.properties:
                raise ValueError('Reference properties require explicit metadata mapping.')
            repetitions = ref.repetition.size
            if repetitions and stream_format == 'gds':
                raise ValueError('Cell arrays require expansion before import.')
            if len(refs) + max(1, repetitions) > 4096:
                raise ValueError('The reference array exceeds the supported hierarchy budget.')
            offsets = ref.repetition.get_offsets() if repetitions else [(0., 0.)]
            for dx, dy in offsets:
                refs.append(dict(cell=ref.cell_name, origin=[float(ref.origin[0]+dx), float(ref.origin[1]+dy)],
                                 rotation_rad=ref.rotation, magnification=ref.magnification, x_reflection=ref.x_reflection))
            pending.append(ref.cell_name)
        for poly in cell.polygons:
            if poly.properties:
                raise ValueError('Polygon properties require explicit metadata mapping.')
            repetitions = poly.repetition.size
            total_vertices += max(1, repetitions)*poly.size
            if len(polygons) + max(1, repetitions) > 4096 or total_vertices > 80000:
                raise ValueError('The polygon repetition exceeds the supported mask budget.')
            base = poly.copy()
            copies = base.apply_repetition() if repetitions else []
            polygons.extend(_polygon_record(p) for p in [base, *copies])
        cells.append(dict(name=name,polygons=polygons,references=refs))
    h=validate_hierarchy(dict(schema='isophotonix-gds-hierarchy',schema_version=1,top_cell=top_cell,
                              precision_um=native_units[1]*1e6,cells=cells))
    return h,by[top_cell],native_units[0]*1e6


def _report(h,cell,process,unit,restored):
    groups,unions=_unions(cell,process,h['precision_um'])
    return {'gdstk_version':_native().__version__,'top_cell':h['top_cell'],'cell_count':len(h['cells']),
        'reference_count':sum(len(c['references']) for c in h['cells']),
        'precision_um':h['precision_um'],'unit_um':unit,'identity_restored':restored,
        'layer_areas_um2':{f'{t[0]}/{t[1]}':sum(p.area() for p in polys) for t,polys in unions.items()},
        'layer_summed_polygon_areas_um2':{f'{t[0]}/{t[1]}':sum(p.area() for p in polys) for t,polys in groups.items()},
        'layer_polygon_counts':{f'{t[0]}/{t[1]}':len(polys) for t,polys in groups.items()}}


def export_mask(geometry,process,hierarchy=None,*,stream_format='gds'):
    scene=validate_geometry(geometry);stack=validate_process(process)
    precision=validate_hierarchy(hierarchy)['precision_um'] if hierarchy is not None else DBU
    generated=scene_hierarchy(scene,stack,precision)
    original_lib,original=_library(generated)
    # Check each source boundary independently. A collapsing fine feature must not
    # disappear silently just because another feature survives on the same mask.
    for poly in original.get_polygons():
        if not _native().boolean(poly,[],'or',precision=precision):
            raise ValueError('A source mask feature vanishes at the selected database precision.')

    if hierarchy is None:
        lib,h=original_lib,generated
    else:
        h=validate_hierarchy(hierarchy)
        lib,chosen=_library(h)
        _,a=_unions(original,stack,precision);_,b=_unions(chosen,stack,precision)
        _verify_masks(a,b,precision)
    data=_stream(lib,stream_format)
    h,stored,unit=_decode(data,h['top_cell'],stream_format)
    report=_report(h,stored,stack,unit,False)
    if stream_format == 'oasis':
        report['stream_format'] = 'OASIS'
    sidecar={'schema':f'isophotonix-{stream_format}-identity','schema_version':1,stream_format+'_sha256':hashlib.sha256(data).hexdigest(),
             'geometry_sha256':canonical_sha(scene),'process_sha256':canonical_sha(stack),'top_cell':h['top_cell'],
             'geometry':scene}
    return {stream_format+'_base64':base64.b64encode(data).decode(),'sidecar':sidecar,'report':report}

def _simple_boundaries(poly,precision):
    """Canonical draft contours must be simple. Split GDS keyhole bridges into filled vertical slabs."""
    gd=_native()
    def vertices(p):
        points=[{'x':float(x),'y':float(y)} for x,y in p.points]
        return validate_polygon(points,[])[0]
    try:
        return [vertices(poly)]
    except ValueError:
        pass
    xs=sorted(set(round(float(x)/precision)*precision for x in poly.points[:,0]))
    if len(xs)>513:raise ValueError('GDS boundary needs more than 512 draft pieces; simplify it first.')
    # Cut at interior vertex X positions. The intersections of a simple mask with the
    # open strips contain convex trapezoids, including separate material above/below holes.
    pieces=[p for group in gd.slice(poly,xs[1:-1],'x',precision=precision)
            for p in gd.boolean(group,[],'or',precision=precision)]
    if not pieces or len(pieces)>512:raise ValueError('GDS boundary cannot be represented within the draft limits.')
    try:
        outlines=[vertices(p) for p in pieces]
    except ValueError as exc:
        raise ValueError('GDS boundary has an unsupported self-intersection or collapsed edge.') from exc
    delta=gd.boolean([poly],pieces,'xor',precision=precision)
    if delta:raise ValueError('Converting the GDS boundary to editable solid pieces changed its occupied mask.')
    return outlines


def _scene(cell,h,stack):
    layers={(r['layer'],r['datatype']):r for r in stack['layers']}
    objects=[];materials={}
    for p in cell.get_polygons():
        row=layers[(p.layer,p.datatype)]
        material=row['material'];materials[material['id']]=material
        for contour in _simple_boundaries(p,h['precision_um']):
            xmin,xmax=min(v['x'] for v in contour),max(v['x'] for v in contour)
            ymin,ymax=min(v['y'] for v in contour),max(v['y'] for v in contour)
            x,y=(xmin+xmax)/2,(ymin+ymax)/2
            local=[{'x':v['x']-x,'y':v['y']-y} for v in contour]
            low,high=row['z_min_um'],row['z_max_um']
            objects.append({'id':f'boundary-{len(objects)+1}','name':row['name'],'kind':'polygon','visible':True,
                  'position':dict(x=x,y=y,z=(low+high)/2),'size':dict(x=max(xmax-xmin,.001),y=max(ymax-ymin,.001),z=high-low),
                  'radius':1.,'inner_radius':0.,'rotation_deg':0.,'material_id':material['id'],
                  'refractive_index':material_reference_index(material),
                  'vertices':local,'holes':[]})
            if len(objects)>512:raise ValueError('Flattened GDS exceeds the editable limit of 512 solids.')
    bounds=[geometry_bounds(o) for o in objects]
    domain={k:max(2., 2*max(abs(b[e][k]) for b in bounds for e in ('min','max'))) for k in 'xyz'}
    return validate_geometry(dict(schema='isophotonix-geometry',schema_version=2,name=h['top_cell'],mode='draft-3d',
                             units='um',domain=domain,materials=list(materials.values()),components=[],objects=objects))


def import_mask(gds_base64,process,sidecar=None,top_cell=None,*,stream_format='gds'):
    import binascii
    if not isinstance(gds_base64,str) or len(gds_base64)>4*((MAX_GDS_BYTES+2)//3):
        raise ValueError('GDS base64 exceeds the 4 MiB raw-file limit.')
    try:data=base64.b64decode(gds_base64,validate=True)
    except (ValueError,binascii.Error) as exc:raise ValueError('The GDS upload is not valid base64.') from exc
    stack=validate_process(process)
    h,cell,unit=_decode(data,top_cell,stream_format)
    report=_report(h,cell,stack,unit,sidecar is not None)
    if stream_format == 'oasis':
        report['stream_format'] = 'OASIS'
    if sidecar is None:
        scene=_scene(cell,h,stack)
        _,rebuilt=_library(scene_hierarchy(scene,stack,h['precision_um']))
    else:
        if not isinstance(sidecar,dict) or set(sidecar)!={'schema','schema_version',stream_format+'_sha256','process_sha256','geometry_sha256','geometry','top_cell'}:
            raise ValueError('Expected the complete versioned identity sidecar.')
        if (sidecar['schema']!=f'isophotonix-{stream_format}-identity' or type(sidecar['schema_version']) is not int or
            sidecar['schema_version']!=1 or sidecar['top_cell']!=h['top_cell'] or
            sidecar[stream_format+'_sha256']!=hashlib.sha256(data).hexdigest() or sidecar['process_sha256']!=canonical_sha(stack)):
            raise ValueError('Identity sidecar does not match this mask, process stack or top cell.')
        scene=validate_geometry(sidecar['geometry'])
        if sidecar['geometry_sha256']!=canonical_sha(scene):raise ValueError('Sidecar geometry checksum differs.')
        # Compare the original editable contours after exactly the same DBU quantization as export.
        native,_=_library(scene_hierarchy(scene,stack,h['precision_um']))
        _,rebuilt,_=_decode(_stream(native,stream_format),stream_format=stream_format)
    _,expected=_unions(cell,stack,h['precision_um']);_,actual=_unions(rebuilt,stack,h['precision_um'])
    report['geometry_sha256']=canonical_sha(scene)
    report['geometry_xor_area_um2']=_verify_masks(expected,actual,h['precision_um'])
    return {'geometry':scene,'process':stack,'hierarchy':h,'report':report}
