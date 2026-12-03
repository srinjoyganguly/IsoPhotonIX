"""Compact verified native public Python/notebook replay receipts and actual inline field images."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
from zipfile import ZipFile


def read(path):
    source=json.loads(path.read_bytes())
    directory=path.with_suffix('')
    executed=json.loads((directory/'notebook/executed.ipynb').read_bytes())
    with ZipFile(directory/'case/calculation/arrays.npz') as arrays:
        count=len(arrays.namelist())
    record={k:source[k] for k in ('geometry','domain','mesh','passed','reference_arrays_sha256',
                                  'reference_report_sha256','sha256','size_bytes')}
    record['native_worker_sha256']=source['source_sha256']['calibrate_finite_grating.py']
    for runner,proof in source['replays'].items():
        checks=dict(matched_arrays=proof['matched_field_and_result_arrays'],acquisition=proof['stage_acquisition'],
                    array_bytes_identical=proof['reproduction']['all_array_bytes_equal'])
        if checks['matched_arrays']!=count or not checks['array_bytes_identical'] or set(checks['acquisition'].values())!={'cache-hit'}:
            raise ValueError('Expected verified exact replay of all original arrays.')
        record[runner]=checks
    for cell in executed['cells']:
        if cell.get('id')=='field':
            png=next(o['data']['image/png'] for o in cell['outputs'] if 'image/png' in o.get('data',{}))
            image=base64.b64decode(png)
            if not image.startswith(bytes.fromhex('89504e470d0a1a0a')):
                raise ValueError('Invalid inline field image.')
            record['signed_field_plot']=dict(pixels=list(struct.unpack('>II',image[16:24])),
                png_sha256=hashlib.sha256(image).hexdigest(),caption=cell['outputs'][0]['text'])
    return record


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('receipts',type=Path,nargs='+')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    out=dict(procedure='scripts/verify_grating_refinement_export.py',
        scope='Unmodified Python and Jupyter downloads regenerate every tested array from original source-bound local GPU checkpoints. Elapsed CUDA timings refer to the acquisitions. These replays take zero Maxwell steps.',
        cases=[read(f) for f in args.receipts])
    with args.output.open('x') as file:
        json.dump(out,file,indent=2,allow_nan=False);file.write('\n')
