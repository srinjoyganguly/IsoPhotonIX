"""Insert one physical constant-width in-plane route between fixed opposing access faces."""
import math

from .geometry_draft import EPS, _edges, _inside, _intersects, geometry_bounds
from .library_layout import (
    _endpoint, _existing_connection, _facing, connect_ports, connection_status,
    disconnect_ports, place_component, upgrade_geometry,
)


def _point(x, y):
    return {'x': x, 'y': y}


def _contours(obj):
    """World-space straight edges of a rectangle or extruded polygon, including holes."""
    if obj['kind'] == 'box':
        a, b = obj['size']['x']/2, obj['size']['y']/2
        rings = [[_point(x,y) for x,y in ((-a,-b),(a,-b),(a,b),(-a,b))]]
    else:
        rings = [obj['vertices'], *obj['holes']]
    angle = math.radians(obj['rotation_deg'])
    c, s = math.cos(angle), math.sin(angle)
    return [[_point(obj['position']['x'] + c*p['x'] - s*p['y'],
                    obj['position']['y'] + s*p['x'] + c*p['y']) for p in ring] for ring in rings]


def _frame(port):
    angle = math.radians(port['angle_deg'])
    return math.cos(angle), math.sin(angle)


def _terminal(geometry, component, port):
    """Require one filled, full-width end face in the reference plane and a one-sided owner."""
    c,s = _frame(port)
    half = port['width_um']/2
    face = [_point(port['x']-t*s, port['y']+t*c) for t in (-half, half)]
    matches = []
    for obj in geometry['objects']:
        if obj['id'] not in component['object_ids'] or obj['kind'] not in ('box','polygon'):
            continue
        if obj.get('material_id') != component['material_id'] or abs(obj['position']['z']-port['z']) > EPS:
            continue
        boundary = _contours(obj)[0]
        # A single finite edge must end at both width endpoints. A wider slab or a
        # pair of disjoint slot rails is not a compatible rectangular access face.
        def same(a,b):
            return math.hypot(a['x']-b['x'], a['y']-b['y']) <= EPS
        if not any((same(a,face[0]) and same(b,face[1])) or (same(a,face[1]) and same(b,face[0]))
                   for a,b in _edges(boundary)):
            continue
        if max((p['x']-port['x'])*c + (p['y']-port['y'])*s for p in boundary) <= EPS:
            matches.append(obj)
    if len(matches) != 1:
        raise ValueError('A routed port needs one matching full-width rectangular material face with its solid behind the port plane.')
    return matches[0]


def _distance_to_edge(p, a, b):
    dx,dy = b['x']-a['x'], b['y']-a['y']
    u = min(1.,max(0.,((p['x']-a['x'])*dx + (p['y']-a['y'])*dy)/(dx*dx+dy*dy)))
    return math.hypot(p['x']-a['x']-u*dx,p['y']-a['y']-u*dy)


def _collides(route, bounds, obj):
    other = geometry_bounds(obj)
    if min(bounds['max']['z'],other['max']['z']) - max(bounds['min']['z'],other['min']['z']) <= EPS:
        return False  # A coplanar surface contact, e.g. a supporting substrate, has no shared thickness.
    if any(bounds['max'][k] < other['min'][k]-EPS or other['max'][k] < bounds['min'][k]-EPS for k in 'xy'):
        return False
    if obj['kind'] in ('cylinder','ring'):
        center = obj['position']
        minimum = 0. if _inside(center,route) else min(_distance_to_edge(center,a,b) for a,b in _edges(route))
        maximum = max(math.hypot(v['x']-center['x'],v['y']-center['y']) for v in route)
        inner = obj['inner_radius'] if obj['kind']=='ring' else 0.
        return minimum <= obj['radius']+EPS and maximum >= inner-EPS
    outer,*holes = _contours(obj)
    if any(_intersects(a,b,c,d) for ring in (outer,*holes) for c,d in _edges(ring) for a,b in _edges(route)):
        return True
    # Disjoint boundaries: one region can still be completely contained by the other.
    return (_inside(route[0],outer) and not any(_inside(route[0],hole) for hole in holes)) or _inside(outer[0],route)


def _length(span, offset):
    if offset == 0.:
        return span
    # Composite Simpson integration of sqrt(1 + (dy/dx)^2) along the analytic centerline.
    def integrate(n):
        def ds(i):
            return math.hypot(span, offset*math.pi/2*math.sin(i*math.pi/n))
        return (ds(0)+ds(n)+sum((4 if i%2 else 2)*ds(i) for i in range(1,n)))/(3*n)
    previous = integrate(32)
    for n in (64,128,256,512):
        current = integrate(n)
        if abs(current-previous) <= 1e-11*max(1.,current):
            return current
        previous = current
    raise ValueError('The centerline length did not converge within the routing integration budget.')


def route_ports(geometry, moving_component, moving_port, fixed_component, fixed_port, min_radius_um=2.):
    """Leave both components fixed; return a new geometry with a strip/S-bend, two links and µm metrics.

    A direct pending link between the endpoints is replaced. Port profiles must match physically.
    The obstacle check detects core contact at overlapping heights; it does not impose a foundry clearance.
    """
    if type(min_radius_um) not in (int,float) or not math.isfinite(min_radius_um) or not 0 < min_radius_um <= 1000:
        raise ValueError('Minimum bend radius must be a positive finite number up to 1000 µm.')
    if moving_component == fixed_component:
        raise ValueError('Route between ports on two distinct components.')
    original = upgrade_geometry(geometry)
    first, a = _endpoint(original,moving_component,moving_port)
    second, b = _endpoint(original,fixed_component,fixed_port)
    ends = [{'component_id':key,'port':name} for key,name in
            ((moving_component,moving_port),(fixed_component,fixed_port))]
    existing = _existing_connection(original,*ends)
    if not _facing(a,b) or abs(a['z']-b['z'])>EPS:
        raise ValueError('Routing requires opposing parallel port normals on the same Z plane.')
    if abs(a['width_um']-b['width_um'])>EPS or first['material_id'] != second['material_id']:
        raise ValueError('Route terminals must have the same width and material identity.')
    start, end = _terminal(original,first,a), _terminal(original,second,b)
    h = start['size']['z']
    if abs(h-end['size']['z'])>EPS:
        raise ValueError('Both port faces must span the same physical layer height.')
    c,s = _frame(a)
    dx,dy = b['x']-a['x'], b['y']-a['y']
    span,offset = dx*c+dy*s, -dx*s+dy*c
    if span <= EPS:
        raise ValueError('The destination must be ahead of the start in its outward direction.')
    if abs(offset) <= EPS:
        offset = 0.
    radius = 2*span**2/(math.pi**2*abs(offset)) if offset else None
    if radius is not None and (radius+EPS < min_radius_um or radius <= a['width_um']/2):
        raise ValueError(f'The proposed centerline radius {radius:.6g} µm is too tight for the requested minimum or core width.')
    family = 's_bend' if offset else 'strip'
    params = {'length_um':span, 'width_um':a['width_um'], 'height_um':h}
    if offset:
        params['offset_um'] = offset
    pose = {'x':(a['x']+b['x'])/2,'y':(a['y']+b['y'])/2,'z':a['z'],'rotation_deg':a['angle_deg']}
    candidate = disconnect_ports(original,existing['id']) if existing else original
    placed = place_component(candidate,family,params,pose,first['material_id'])
    obj = placed['geometry']['objects'][-1]
    outline = _contours(obj)[0]
    bounds = geometry_bounds(obj)
    for obstacle in original['objects']:
        if obstacle['id'] in (start['id'],end['id']):
            continue  # Backed faces occupy only the exterior half-space and meet the matching butt joint.
        if _collides(outline,bounds,obstacle):
            raise ValueError(f'The route intersects obstacle "{obstacle["name"]}" ({obstacle["id"]}).')
    rid = placed['component']['id']
    left = connect_ports(placed['geometry'],moving_component,moving_port,rid,'in')
    right = connect_ports(left['geometry'],rid,'out',fixed_component,fixed_port)
    connections = [left['connection'],right['connection']]
    ids = {edge['id'] for edge in connections}
    states = [e['state'] for e in connection_status(right['geometry']) if e['id'] in ids]
    if states != ['aligned','aligned']:
        raise ValueError('Generated route does not meet both physical port endpoints.')
    metrics = {'family':family,'length_um':_length(span,offset),'forward_span_um':span,
               'signed_offset_um':offset,'min_radius_um':radius,'requested_min_radius_um':min_radius_um,
               'material_id':first['material_id'],'width_um':a['width_um'],'height_um':h}
    return {'geometry':right['geometry'],'component':placed['component'],'connections':connections,'metrics':metrics}
