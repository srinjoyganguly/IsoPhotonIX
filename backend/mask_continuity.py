"""Compare declared optical-core material paths with connected polygons on the actual mask."""
from collections import defaultdict


def declared_groups(spec):
    from .compact_network import _id
    groups=spec['conductor_groups']
    if not isinstance(groups,dict) or set(groups)!=set(spec['cells']):
        raise ValueError('Declare the physical core paths for each named child cell.')
    for name, paths in groups.items():
        names={p['name'] for p in spec['cells'][name]}
        if not isinstance(paths,list) or not 1<=len(paths)<=256:
            raise ValueError('A child needs 1–256 physical paths touching named pins.')
        used=[]
        for path in paths:
            if not isinstance(path,list) or not 1<=len(path)<=256:
                raise ValueError('Each material path must contain its named pins.')
            used.extend(_id(p) for p in path)
        if len(used)!=len(set(used)) or set(used)!=names:
            raise ValueError('A child material-path declaration must partition the physical pins exactly once.')
    return groups


def partition(region, probes):
    # A point-only contact does not have a finite-width material cross section.
    # Probe inside each pin and do not join polygons touching at only one corner.
    parts = region.merged(True,0)
    located=defaultdict(list)
    absent=set(probes)
    for index,polygon in enumerate(parts.each()):
        box=polygon.bbox()
        for label,point in probes.items():
            if box.contains(point) and polygon.inside(point):
                if label not in absent:
                    raise ValueError('An interior pin probe touches multiple separate material paths.')
                located[index].append(label)
                absent.remove(label)
    return {tuple(sorted(group)) for group in located.values()},sorted(absent)


def evaluate(spec, layout, top, layer, placements, probe_points):
    import klayout.db as db
    declared=declared_groups(spec)
    issues=[]
    children={}
    top_probes={}
    expected_paths=[]
    def collect(label, expected, actual, absent):
        if absent or expected!=actual:
            issues.append(dict(type='material-continuity-mismatch',scope=label,missing_probes=absent,
                               missing_paths=sorted(expected-actual),unexpected_paths=sorted(actual-expected)))
    for name in spec['cells']:
        if name not in probe_points:
            continue
        expected={tuple(sorted(group)) for group in declared[name]}
        actual,absent=partition(db.Region(layout.cell(name).begin_shapes_rec(layer)),probe_points[name])
        collect(name,expected,actual,absent)
        children[name]=sorted(actual)
    for inst, (name,tr) in placements.items():
        for pin,point in probe_points[name].items():
            top_probes[(inst,pin)]=tr*point
        expected_paths.extend({(inst,pin) for pin in group} for group in declared[name])
    owner={pin:i for i,path in enumerate(expected_paths) for pin in path}
    # Physical paths joined by a declared pin abutment form one material component.
    for edge in spec['connections']:
        a,b=tuple(edge['a']),tuple(edge['b'])
        if a not in owner or b not in owner:
            continue  # The separately checked placement/abutment reports the missing endpoint.
        ia,ib=owner[a],owner[b]
        if ia!=ib:
            expected_paths[ia].update(expected_paths[ib])
            for pin in expected_paths[ib]:
                owner[pin]=ia
            expected_paths[ib].clear()
    expected={tuple(sorted(path)) for path in expected_paths if path}
    actual,absent=partition(db.Region(top.begin_shapes_rec(layer)),top_probes)
    collect(spec['top_cell'],expected,actual,absent)
    return dict(child_material_paths=children,expected_top_material_paths=sorted(expected),
                actual_top_material_paths=sorted(actual),issues=issues,
                scope='Connected polygons on the declared optical-core layer, restricted to paths incident on named pins. '
                      'Point-only corner contacts are separate. Coupling across a gap belongs to the measured S matrix.')
