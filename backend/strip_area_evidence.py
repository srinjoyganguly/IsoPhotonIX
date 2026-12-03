"""Load the digest-bound two-mode strip benchmark and its registered fine-grid extension."""
from hashlib import sha256
import json
from pathlib import Path
import math


def _file(folder, name):
    path=folder/name
    raw=path.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def read_strip_area(folder):
    folder=Path(folder)
    primary,primary_hash=_file(folder,'strip-mode-area.json');fine,fine_hash=_file(folder,'strip-mode-area-refinement.json')
    protocol,protocol_hash=_file(folder,'strip-mode-area-protocol.json');_,extension_hash=_file(folder,'strip-mode-area-refinement-protocol.json')
    sampling,sampling_hash=_file(folder,'strip-operator-sampling.json')
    fem,fem_hash=_file(folder,'strip-area-independent-fem.json')
    _,fem_protocol_hash=_file(folder,'strip-area-independent-fem-protocol.json')
    if fem['protocol_sha256']!=fem_protocol_hash:
        raise ValueError('The independent finite-element areas refer to a different registered geometry.')

    if (primary['protocol_sha256']!=protocol_hash or fine['protocol_sha256']!=extension_hash
            or fine['primary_receipt_sha256']!=primary_hash):
        raise ValueError('The strip area measurements do not match their registered protocol or original result.')
    published=protocol['references']['published_area_um2'];limit=protocol['gates']
    records=primary['native_field_records']+fine['native_field_records']
    history=primary['mpb_reconstructed'];base=next(q for q in history if q['resolution_cells_per_um']==256 and q['span_um']==[3,3])
    mpb=[base[k]['reconstructed_area_um2'] for k in ('te','tm')]
    rows=[]
    for record,observed in zip(records,sampling['rows'],strict=True):
        area=record['reconstructed_area_um2']; previous=rows[-1]['area_um2'] if rows else None
        if (record['grid_resolution']!=observed['grid_resolution'] or len(area)!=2 or
                any(not math.isfinite(x) or x<=0 for x in area)):
            raise ValueError('The registered strip measurement has invalid fields or grid correspondence.')
        rows.append({'grid_resolution':record['grid_resolution'],'grid_yz':record['native_grid_yz'],'area_um2':area,
                     'neff_real':[v[0] for v in record['neff']],'field_sha256':record['array_sha256'],
                     'relative_to_published':[abs(v-r)/r for v,r in zip(area,published)],
                     'relative_step':[abs(v-r)/v for v,r in zip(area,previous)] if previous else None,
                     'core_sampling_relative_to_nominal':{k:v['signed_area_relative_to_nominal'] for k,v in observed['components'].items()}})
    if [r['grid_resolution'] for r in rows]!=[15,30,60,90,120,150]:
        raise ValueError('The original and additional native grid sequence are incomplete.')
    expected_mesh=[all(row['relative_step'][j]<=limit['last_two_adjacent_mesh_relative'] for row in rows[-2:]) for j in (0,1)]
    if expected_mesh!=fine['supplemental_gates']['two_consecutive_area_changes']:
        raise ValueError('Recorded fine-grid strip qualification disagrees with the measured area changes.')
    observation, observation_hash = _file(folder,'strip-observation-grid.json')
    _, observation_protocol = _file(folder,'strip-observation-grid-protocol.json')
    interface, interface_hash = _file(folder,'strip-interface-observation.json')
    _, interface_protocol = _file(folder,'strip-interface-observation-protocol.json')
    measured_sources={str(row['grid_resolution']):row['array_sha256'] for row in records}
    selected=[row for row in observation['rows'] if row['source'] in (120,150) and row['readout']==15]
    if (observation['source_sha256']!=measured_sources or observation['protocol_sha256']!=observation_protocol
            or interface['protocol_sha256']!=interface_protocol or interface['default_grid_raw_sha256']!=measured_sources['15']
            or len(selected)!=2 or observation['printed_area_um2']!=published or interface['printed_area_um2']!=published):
        raise ValueError('The observation-grid controls differ from the original strip fields or reference.')
    face_modes=interface['stages'][-1]['modes']
    for j,k in enumerate(('quasi_TE','quasi_TM')):
        observable=face_modes[k]['observations'][0]['area_um2']['equal_field']
        if (abs(observable/published[j]-1)<=.01)!=interface['gates'][k]['printed_equal_field_pass']:
            raise ValueError('The interface area qualification differs from the sampled fields.')
    return {'schema':'isophotonix-strip-area-evidence','version':1,'wavelength_um':1.55,
            'published_area_um2':published,'mpb_area_um2':mpb,'published_url':protocol['source'],'local_version':records[0]['solver_package'],
            'order':['quasi-TE','quasi-TM'],'rows':rows,'primary_gates':primary['original_gates'],
            'fine_gates':fine['supplemental_gates'],'thresholds':limit,
            'lossless_minus_complex_area_um2':primary['lossless_minus_complex_area_um2'],
            'subpixel_smoothing_active':fine['native_field_records'][-1]['subpixel_smoothing_active'],
            'observation_grid':{'default_samples':selected,'passes':observation['readout_alone_passes'],
                                'relative_change':observation['two_source_relative_difference']},
            'interface_observation':{'modes':face_modes,'gates':interface['gates']},
            'conforming_fem':fem['comparison'],'hashes':{'observation_grid':observation_hash,'interface_observation':interface_hash,'conforming_fem':fem_hash,'fem_protocol':fem_protocol_hash,'original':primary_hash,'refinement':fine_hash,'operator_sampling':sampling_hash,
                      'protocol':protocol_hash,'refinement_protocol':extension_hash}}
