"""Pairwise straight-guide phase budgets for real, positive phase effective indices."""
import csv
import io
import math
import zlib
from pathlib import Path


INPUT_SCHEMA = 'isophotonix-propagation-comparison'
REPORT_SCHEMA = 'isophotonix-propagation-report'
MAX_COMPARISONS = 4096

_RECORD = {'name', 'guide_id', 'mode_id', 'wavelength_um', 'n_eff', 'qualified'}
_PAIR = {'id', 'propagation_length_um', 'phase_tolerance_rad', 'case', 'reference'}


def _fields(value, required, where, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f'{where} must be a JSON object.')
    missing = required.difference(value)
    unexpected = set(value).difference(required, optional)
    if missing or unexpected:
        detail = []
        if missing:
            detail.append('missing ' + ', '.join(sorted(missing)))
        if unexpected:
            detail.append('unexpected ' + ', '.join(sorted(map(str, unexpected))))
        raise ValueError(f'{where}: {"; ".join(detail)}.')


def _text(value, where):
    if (not isinstance(value, str) or not 1 <= len(value) <= 256 or
            value.strip() != value or not value.isprintable()):
        raise ValueError(f'{where} requires 1–256 printable characters without surrounding whitespace.')
    return value


def _number(value, where, *, allow_zero=False):
    if type(value) not in (int, float):
        raise ValueError(f'{where} must be a number.')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{where} exceeds the finite numeric range.') from exc
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        domain = 'nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{where} must be finite and {domain}.')
    return result


def _record(value, where):
    _fields(value, _RECORD, where, optional=('reason',))
    record = {key: _text(value[key], f'{where}.{key}') for key in ('name', 'guide_id', 'mode_id')}
    record['wavelength_um'] = _number(value['wavelength_um'], f'{where}.wavelength_um')
    if type(value['qualified']) is not bool:
        raise ValueError(f'{where}.qualified must be true or false.')
    record['qualified'] = value['qualified']
    record['n_eff'] = None
    if value['qualified'] or value['n_eff'] is not None:
        record['n_eff'] = _number(value['n_eff'], f'{where}.n_eff')
    if 'reason' in value:
        record['reason'] = _text(value['reason'], f'{where}.reason')
    return record


def compare_propagation(document):
    """Compare matched modal phase indices from a v1 input document.

    Both records must declare the same guide, mode branch and vacuum wavelength.
    For length L and wavelength lambda in micrometres the signed unwrapped
    difference is 2 pi L (n_case - n_reference) / lambda in radians. A passing
    comparison qualifies only the stated pair and path length. The caller must
    establish physical comparability and qualify the original index measurements.
    """
    _fields(document, {'schema', 'schema_version', 'comparisons'}, 'document')
    if (document['schema'] != INPUT_SCHEMA or type(document['schema_version']) is not int or
            document['schema_version'] != 1):
        raise ValueError(f'Expected {INPUT_SCHEMA} schema version 1.')
    pairs = document['comparisons']
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_COMPARISONS:
        raise ValueError(f'Provide 1–{MAX_COMPARISONS} comparisons.')
    ids = set()
    rows = []
    counts = {'pass': 0, 'fail': 0, 'inconclusive': 0}
    for i, pair in enumerate(pairs):
        where = f'comparisons[{i}]'
        _fields(pair, _PAIR, where)
        identifier = _text(pair['id'], f'{where}.id')
        if identifier in ids:
            raise ValueError(f'Duplicate comparison ID: {identifier}.')
        ids.add(identifier)
        length = _number(pair['propagation_length_um'], f'{where}.propagation_length_um')
        tolerance = _number(pair['phase_tolerance_rad'], f'{where}.phase_tolerance_rad', allow_zero=True)
        case = _record(pair['case'], f'{where}.case')
        reference = _record(pair['reference'], f'{where}.reference')
        for field in ('guide_id', 'mode_id', 'wavelength_um'):
            if case[field] != reference[field]:
                raise ValueError(f'{where}: case and reference have different {field}.')
        status = 'inconclusive'
        delta_n = delta_phase = None
        if case['qualified'] and reference['qualified']:
            delta_n = case['n_eff'] - reference['n_eff']
            delta_phase = math.tau * delta_n * length / case['wavelength_um']
            if not math.isfinite(delta_phase):
                raise ValueError(f'{where}: accumulated phase exceeds the finite numeric range.')
            status = 'pass' if abs(delta_phase) <= tolerance else 'fail'
        counts[status] += 1
        rows.append(dict(id=identifier, case=case, reference=reference,
                         propagation_length_um=length, phase_tolerance_rad=tolerance,
                         delta_n_eff=delta_n, delta_phase_rad=delta_phase, status=status))
    return dict(schema=REPORT_SCHEMA, schema_version=1, counts=counts, comparisons=rows)


def read_propagation(path):
    """Read a bounded comparison input file and compute its report."""
    from .project import MAX_PROJECT_BYTES, parse_json
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_PROJECT_BYTES + 1)
    if len(data) > MAX_PROJECT_BYTES:
        raise ValueError('Propagation comparison JSON exceeds 4 MiB.')
    if data.startswith(b'\x1f\x8b'):
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            data = decoder.decompress(data, MAX_PROJECT_BYTES + 1)
        except zlib.error as exc:
            raise ValueError('Invalid gzip comparison file.') from exc
        if len(data) > MAX_PROJECT_BYTES:
            raise ValueError('Expanded propagation comparison JSON exceeds 4 MiB.')
        if not decoder.eof or decoder.unused_data:
            raise ValueError('Expected one complete gzip member with no trailing bytes.')
    return compare_propagation(parse_json(data))


def propagation_csv(report):
    """Flatten the report for spreadsheets, retaining flags, units and both inputs."""
    fields = ('id', 'guide_id', 'mode_id', 'wavelength_um', 'propagation_length_um',
              'phase_tolerance_rad', 'case_name', 'case_n_eff', 'case_qualified', 'case_reason',
              'reference_name', 'reference_n_eff', 'reference_qualified', 'reference_reason',
              'delta_n_eff', 'delta_phase_rad', 'status')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for comparison in report['comparisons']:
        row = {key: value for key, value in comparison.items() if key in fields}
        row.update({key: comparison['case'][key] for key in ('guide_id', 'mode_id', 'wavelength_um')})
        for role in ('case', 'reference'):
            record = comparison[role]
            row.update({f'{role}_{key}': record.get(key) for key in ('name', 'n_eff', 'qualified', 'reason')})
        # Spreadsheet applications can evaluate quoted CSV text starting with an operator.
        for key, value in row.items():
            if isinstance(value, str) and value.startswith(('=', '+', '-', '@')):
                row[key] = "'" + value
        writer.writerow(row)
    return buffer.getvalue()
