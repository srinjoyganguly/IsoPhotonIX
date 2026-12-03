"""Compare a declared optical netlist with physical abutting pins in a hierarchical mask."""
import hashlib


def compare_layout(raw,spec):
    import klayout.db as db
    from .compact_network import _id, _number
    if not isinstance(raw,bytes) or not 0<len(raw)<=4*1024*1024:
        raise ValueError('The native mask must be at most 4 MiB.')
    versions=('isophotonix-abutment-lvs-v1','isophotonix-abutment-lvs-v2')
    if not isinstance(spec,dict) or spec.get('schema') not in versions:
        raise ValueError('Use a versioned physical pin schematic.')
    material_paths=spec['schema']==versions[1]
    keys={'schema','top_cell','layer','cells','instances','connections','external_ports'}
    if material_paths:
        keys.add('conductor_groups')
    if set(spec)!=keys:
        raise ValueError('Supply the cells, pins, placements and connections required by this schematic version.')
    layout=db.Layout()
    layout.read_bytes(raw)
    top=layout.cell(spec['top_cell'])
    if top is None:
        raise ValueError('The named top cell is absent from the stream.')
    if (len(spec['layer'])!=2 or any(type(v) is not int or not 0<=v<=65535 for v in spec['layer'])
            or not 1<=len(spec['instances'])<=128 or not 1<=len(spec['cells'])<=32):
        raise ValueError('Use one mapped layer and a bounded physical cell hierarchy.')
    layer=layout.find_layer(*spec['layer'])
    if layer is None:
        raise ValueError('The mapped physical layer is absent.')
    def coordinate(v):
        _number(v,-1e4,1e4,'Pin or width in µm')
        nominal=v/layout.dbu
        if abs(nominal-round(nominal))>1e-6:
            raise ValueError('Pin coordinates and half-widths must lie on the actual mask grid.')
        return round(nominal)
    physical={}
    for instance in top.each_inst():
        if instance.is_regular_array():
            raise ValueError('Expand the top-level instance array into named placements before LVS.')
        tr=instance.cplx_trans
        if tr.mag!=1 or abs(tr.angle/90-round(tr.angle/90))>1e-8:
            raise ValueError('Use rigid orthogonal transforms for physical abutment LVS.')
        key=(instance.cell.name,tr.disp.x,tr.disp.y,round(tr.angle)%360,bool(tr.is_mirror()))
        if key in physical:
            raise ValueError('Coincident identical child placements are ambiguous.')
        physical[key]=tr
    actual_by_point={}
    found_placements={}
    interior_probes={}
    child_regions={}
    pins={}
    issues=[]
    names=set()
    for placement in spec['instances']:
        label=_id(placement['id']);cell_name=placement['cell']
        if label in names or cell_name not in spec['cells']:
            raise ValueError('Duplicate instance or undefined cell-port declaration.')
        names.add(label)
        key=(cell_name,*(coordinate(v) for v in placement['origin_um']),placement['angle_deg'],placement['mirror_x'])
        tr=physical.pop(key,None)
        if tr is None:
            issues.append({'type':'missing-placement','instance':label})
            continue
        found_placements[label]=(cell_name,tr)
        if cell_name not in child_regions:
            child_regions[cell_name]=db.Region(layout.cell(cell_name).begin_shapes_rec(layer)).merged()
        region=child_regions[cell_name]
        for port in spec['cells'][cell_name]:
            name=_id(port['name']);endpoint=(label,name)
            if endpoint in pins or port['outward'] not in ('-x','+x'):
                raise ValueError('Pin names must be unique in each cell and have declared local outward axes.')
            x,y=map(coordinate,port['center_um']);half=coordinate(port['width_um']/2)
            if half<1:
                raise ValueError('Pin widths must span at least two database units.')
            direction=1 if port['outward']=='+x' else -1
            xinside=x-direction
            interior_probes.setdefault(cell_name,{})[name]=db.Point(xinside,y)
            box=db.Box(min(x,xinside),y-half,max(x,xinside),y+half)
            broader=db.Box(box.left,y-half-1,box.right,y+half+1)
            if not ((region & db.Region(broader)) ^ db.Region(box)).is_empty():
                issues.append({'type':'pin-mask-width-or-open','endpoint':list(endpoint)})
            centre=tr*db.Point(x,y)
            step=tr*db.Point(x+direction,y)
            point=(centre.x,centre.y)
            pins[endpoint]=(point,(step.x-centre.x,step.y-centre.y),half)
            actual_by_point.setdefault(point,[]).append(endpoint)
    issues.extend({'type':'unlisted-placement','cell':k[0],'origin_dbu':list(k[1:3])} for k in physical)
    observed=set()
    exposed=set()
    for point,endpoints in actual_by_point.items():
        if len(endpoints)==1:
            exposed.add(endpoints[0])
        elif len(endpoints)==2:
            ea,eb=endpoints
            _,a,wa=pins[ea];_,b,wb=pins[eb]
            if a==(-b[0],-b[1]) and wa==wb:
                observed.add(tuple(sorted(endpoints)))
            else:
                issues.append({'type':'facing-or-width-mismatch','endpoints':list(endpoints)})
        else:
            issues.append({'type':'multiple-pins-on-one-junction','endpoints':list(endpoints)})
    def ep(v):
        if not isinstance(v,list) or len(v)!=2:
            raise ValueError('Use [instance, port] endpoint pairs.')
        return tuple(_id(f) for f in v)
    expected=set()
    consumed=[]
    for edge in spec['connections']:
        a,b=ep(edge['a']),ep(edge['b'])
        expected.add(tuple(sorted([a,b])));consumed.extend((a,b))
    ext={ep(p) for p in spec['external_ports']}
    if len(ext)!=len(spec['external_ports']) or len(consumed)!=len(set(consumed)) or set(consumed)&ext:
        raise ValueError('Each schematic pin may occur once as a connection or an external port.')
    for tag,items in [('missing-join',expected-observed),('unexpected-join',observed-expected),
                      ('unlisted-open-pin',exposed-ext),('missing-external-pin',ext-exposed)]:
        issues.extend({'type':tag,'endpoints':item} for item in sorted(items))
    continuity=None
    if material_paths:
        from .mask_continuity import evaluate
        continuity=evaluate(spec,layout,top,layer,found_placements,interior_probes)
        issues.extend(continuity['issues'])
    result=dict(schema='isophotonix-abutment-lvs-result-v2' if material_paths else 'isophotonix-abutment-lvs-result-v1',status='fail' if issues else 'pass',issues=issues,
                dbu_um=layout.dbu,top_cell=top.name,mask_sha256=hashlib.sha256(raw).hexdigest(),
                physical_joins=sorted(observed),physical_external_pins=sorted(exposed),verified_pin_count=len(pins),
                scope='Rigidly placed cells, declared physical single-layer pins and direct abutments. Optical coupling inside a cell is represented by its compact model.')
    if continuity is not None:
        result['material_continuity']=continuity
    return result
