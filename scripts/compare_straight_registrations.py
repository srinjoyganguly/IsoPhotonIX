"""Convert the straight-guide native measurements into a portable Studio/CLI phase comparison."""
import argparse
import json
from pathlib import Path

from backend.propagation import compare_propagation


def campaign_input(receipt):
    cases = {}
    for row in receipt['cases']:
        for measurement in row['observations']:
            key = (row['vendor'], row['mesh'], row['axis'], row['offset_cells'], measurement['wavelength_um'])
            if key in cases:
                raise ValueError(f'Duplicate straight measurement {key}')
            cases[key] = (row, measurement)
    pairs = []

    def add(kind, left_key, right_key):
        left, a = cases[left_key]
        right, b = cases[right_key]
        if left['terminal_planes_um'] != right['terminal_planes_um'] or left['half_ring_length_um'] != right['half_ring_length_um']:
            raise ValueError('Registration comparisons require matching phase planes and path lengths.')

        def record(row, observation):
            name = f"{row['vendor']} · {row['mesh']} cells/µm · {row['axis']} · offset {row['offset_cells']:g}"
            item = dict(name=name, guide_id=row['vendor'], mode_id='fundamental-quasi-TE',
                        wavelength_um=observation['wavelength_um'], n_eff=observation['n_eff'],
                        qualified=observation['qualified'])
            if not observation['qualified']:
                item['reason'] = ', '.join(k for k, passed in observation['checks'].items() if not passed)
            return item

        pair_id = f"{kind}-{left['name']}-vs-{right['name']}-{a['wavelength_um']:.12f}"
        pairs.append(dict(id=pair_id, propagation_length_um=left['half_ring_length_um'],
                          phase_tolerance_rad=.10, case=record(left,a), reference=record(right,b)))

    for vendor,mesh,axis,offset,wave in sorted(cases):
        key = (vendor,mesh,axis,offset,wave)
        if offset:
            add('position',key,(vendor,mesh,axis,0,wave))
        if mesh == 24:
            add('mesh',key,(vendor,20,axis,offset,wave))
        if axis == 'y':
            add('orientation',key,(vendor,mesh,'x',offset,wave))
    document = {'schema':'isophotonix-propagation-comparison','schema_version':1,'comparisons':pairs}
    compare_propagation(document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    document = campaign_input(json.loads(args.receipt.read_bytes()))
    with args.output.open('x') as stream:
        json.dump(document, stream, ensure_ascii=False, separators=(',',':'), allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
