"""Metric mask checks on the exact hierarchical GDS stream prepared for export."""
import base64
import hashlib
import importlib.metadata
import math
from numbers import Real

from .gds_exchange import export_mask
from .process_stack import canonical_sha, validate_process

MAX_MARKERS = 256  # All errors are counted; only representative edge pairs cross the API.


def _minimum(value, field, precision=None):
    if (isinstance(value, bool) or not isinstance(value, Real) or
            not math.isfinite(value) or not 0 < value <= 1000):
        raise ValueError(f'{field} must be a positive finite length of at most 1000 µm.')
    if precision is not None:
        dbu_value = value / precision
        if not 1 <= round(dbu_value) <= 1_000_000_000 or not math.isclose(dbu_value, round(dbu_value), abs_tol=1e-8, rel_tol=0):
            raise ValueError(f'{field} must be an integer multiple of the stream database unit {precision:g} µm.')
    return float(value)


def validate_rules(rules, process, precision):
    if not isinstance(rules, dict) or set(rules) != {'schema', 'schema_version', 'layers'} or (
            rules['schema'] != 'isophotonix-mask-rules' or type(rules['schema_version']) is not int or rules['schema_version'] != 1):
        raise ValueError('Use an isophotonix-mask-rules version 1 document.')
    rows = rules['layers']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
        raise ValueError('Specify rules on one to 64 process layers.')
    mapped = {(r['layer'], r['datatype']): r for r in process['layers']}
    seen = set()
    result = []
    for row in rows:
        keys = {'layer', 'datatype', 'min_width_um', 'min_space_um'}
        if not isinstance(row, dict) or not keys <= set(row) <= keys | {'min_thickness_um', 'width_ignore_angle_deg', 'space_ignore_angle_deg'}:
            raise ValueError('Specify layer, datatype, minimum width and minimum spacing for each rule row.')
        tag = (row['layer'], row['datatype'])
        if any(type(v) is not int for v in tag) or tag not in mapped or tag in seen:
            raise ValueError('Every rule must refer to a distinct, mapped GDS layer/datatype.')
        seen.add(tag)
        clean = {k: row[k] for k in ('layer', 'datatype')}
        for k in ('min_width_um', 'min_space_um'):
            clean[k] = _minimum(row[k], k, precision)
        for rule in ('width','space'):
            key=rule+'_ignore_angle_deg'
            if key in row:
                angle=row[key]
                if isinstance(angle,bool) or not isinstance(angle,Real) or not math.isfinite(angle) or not 0<angle<=180:
                    raise ValueError(f'{key} must be finite, greater than zero and at most 180 degrees.')
                clean[key]=float(angle)
        if 'min_thickness_um' in row:
            clean['min_thickness_um'] = _minimum(row['min_thickness_um'], 'min_thickness_um')
        result.append(clean)
    return {'schema': 'isophotonix-mask-rules', 'schema_version': 1, 'layers': result}


def _segment(edge, dbu):
    return [[p.x*dbu, p.y*dbu] for p in (edge.p1, edge.p2)]


def inspect_gds(raw, process, rules, top_cell):
    """Read native stream units, compose every instance transform, then check merged material."""
    try:
        import klayout.db as db
    except ImportError as exc:
        raise ValueError('Mask rule checks require the local IsoPhotonIX[drc] extra or ISOPHOTONIX_DRC_PYTHON.') from exc
    layout = db.Layout()
    layout.read_bytes(raw)
    top = layout.cell(top_cell)
    if top is None:
        raise ValueError('Selected mask top cell was absent from the verified stream.')
    dbu = layout.dbu
    stack = validate_process(process)
    deck = validate_rules(rules, stack, dbu)
    by_tag = {(r['layer'], r['datatype']): r for r in stack['layers']}
    layers, markers = [], []
    total_errors = 0
    for row in deck['layers']:
        tag = row['layer'], row['datatype']
        process_layer = by_tag[tag]
        idx = layout.find_layer(*tag)
        region = db.Region() if idx is None else db.Region(top.begin_shapes_rec(idx))
        # Join common edges; a point contact retains its two physical components.
        region.min_coherence = True
        region.merge()
        thickness = process_layer['z_max_um'] - process_layer['z_min_um']
        layer = {'layer': tag[0], 'datatype': tag[1], 'name': process_layer['name'],
                 'z_min_um': process_layer['z_min_um'], 'z_max_um': process_layer['z_max_um'],
                 'thickness_um': thickness, 'mask_area_um2': region.area()*dbu**2,
                 'merged_polygons': region.size(), 'checks': {}}
        for name, check in [('width',region.width_check),('space',region.space_check)]:
            limit = row['min_'+name+'_um']
            angle = row.get(name+'_ignore_angle_deg')
            edges = check(round(limit/dbu)) if angle is None else check(round(limit/dbu),ignore_angle=angle)
            count = edges.size()
            layer['checks'][name] = {'minimum_um': limit, 'violations': count}
            if angle is not None:
                layer['checks'][name]['ignore_angle_deg']=angle
            total_errors += count
            for pair in edges.each():
                if len(markers) >= MAX_MARKERS:
                    break
                # Native distance is rounded to integer DBU. Endpoints retain their exact database coordinates.
                markers.append({'layer': tag[0], 'datatype': tag[1], 'rule': name,
                                'distance_dbu': pair.distance(), 'first_um': _segment(pair.first, dbu),
                                'second_um': _segment(pair.second, dbu)})
        if 'min_thickness_um' in row and not region.is_empty():
            lower = row['min_thickness_um']
            thin = thickness < lower and not math.isclose(thickness, lower, rel_tol=0, abs_tol=1e-12)
            layer['checks']['thickness'] = {'minimum_um': lower, 'violations': int(thin)}
            total_errors += int(thin)
        layer['status'] = 'empty' if region.is_empty() else 'fail' if any(r['violations'] for r in layer['checks'].values()) else 'pass'
        layers.append(layer)
    status = 'fail' if total_errors else 'inconclusive' if any(r['status']=='empty' for r in layers) else 'pass'
    hash_key = 'oasis_sha256' if raw.startswith(b'%SEMI-OASIS') else 'gds_sha256'
    return {'schema':'isophotonix-mask-drc','schema_version':1,'engine':'KLayout','version':importlib.metadata.version('klayout'),
            'status':status,'top_cell':top.name,'precision_um':dbu,'cell_count':layout.cells(),
            'reference_count':sum(1 for cell in layout.each_cell() for _ in cell.each_inst()),
            hash_key:hashlib.sha256(raw).hexdigest(),'process_sha256':canonical_sha(stack),'rules_sha256':canonical_sha(deck),
            'rules':deck,'layers':layers,'total_violations':total_errors,'markers':markers,'marker_limit':MAX_MARKERS,
            'scope':'Merged drawn masks; native Euclidean edge-pair width and within-layer spacing with '+('specified per-rule angle limits' if any(k.endswith('_ignore_angle_deg') for l in deck['layers'] for k in l) else 'KLayout default angle')+' and shielding, including notches and holes. Common-edge joins are continuous material. Point contacts retain minimum coherence. Grid rounding can create acute corners with zero-distance width markers. Thickness comes from the declared process z interval.',
            'source':'https://www.klayout.de/doc/code/class_Region.html'}


def check_mask(geometry, process, rules, hierarchy=None):
    exchanged = export_mask(geometry, process, hierarchy)
    raw = base64.b64decode(exchanged['gds_base64'],validate=True)
    report = inspect_gds(raw, process, rules, exchanged['report']['top_cell'])
    report['geometry_sha256'] = exchanged['sidecar']['geometry_sha256']
    return report


def reproduction_bundle(inputs, report):
    """Package the checked inputs and a local independent entry point using the published SDK."""
    import io
    import json
    import zipfile
    controller = '''from pathlib import Path
import json
from isophotonix.gds import check_mask_drc

ROOT = Path(__file__).resolve().parent

def inspect():
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    result = check_mask_drc(inputs["geometry"], inputs["process"], inputs["rules"], hierarchy=inputs.get("hierarchy"))
    recorded = json.loads((ROOT / "reference.json").read_text(encoding="utf-8"))
    return result, result == recorded

if __name__ == "__main__":
    result, identical = inspect()
    print(json.dumps(result, indent=2))
    print("Matches saved geometric findings:", identical)
'''
    notebook = {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},
                'cells':[{'cell_type':'markdown','id':'intro','metadata':{},'source':['# Physical mask checks\n','Edit inputs.json to change the design, process or user rule thresholds. All lengths use micrometres.']},
                         {'cell_type':'code','id':'measure','metadata':{},'execution_count':None,'outputs':[],'source':['from check import inspect\n','report, identical = inspect()\n','print("Matches recorded findings:", identical)\n','(report["status"], report["total_violations"], report["layers"])']}]}
    sink=io.BytesIO()
    with zipfile.ZipFile(sink,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for name,data in [('inputs.json',inputs),('reference.json',report),('check.ipynb',notebook)]:
            bundle.writestr(name,json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
        bundle.writestr('check.py',controller)
        bundle.writestr('README.md','Install the same IsoPhotonIX build with its drc extra, or configure ISOPHOTONIX_DRC_PYTHON for an existing local worker. Run python check.py or open check.ipynb in this directory. inputs.json and reference.json preserve the checked design and geometric findings.\n')
    return sink.getvalue()
