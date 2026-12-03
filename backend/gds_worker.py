"""One bounded GDS operation in a local interpreter; never imports or starts a field solver."""
import json
import os
import subprocess
import sys

from .runtime import ROOT, interpreter

MAX_JSON = 12*1024*1024


def execute(action,payload):
    from .gds_exchange import export_mask,import_mask
    if action == 'export-oasis':
        return export_mask(**payload, stream_format='oasis')
    if action in ('import-oasis', 'physical-oasis-mask','lvs-oasis'):
        import resource
        # Bound decompression in this disposable WSL worker. Import native dependencies
        # before setting the limit so the reservation describes geometry processing.
        import gdstk
        if action in ('physical-oasis-mask','lvs-oasis'):
            import klayout.db
        with open('/proc/self/status') as status:
            current_kib = next(int(line.split()[1]) for line in status if line.startswith('VmSize:'))
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = current_kib*1024 + 512*1024*1024
        caps = [v for v in (soft, hard, limit) if v != resource.RLIM_INFINITY]
        resource.setrlimit(resource.RLIMIT_AS, (min(caps), hard))
        if action == 'import-oasis':
            return import_mask(payload['oasis_base64'], payload['process'], top_cell=payload.get('top_cell'),
                               sidecar=payload.get('sidecar'), stream_format='oasis')
    if action in ('lvs','lvs-oasis'):
        import base64
        from .layout_lvs import compare_layout
        return compare_layout(base64.b64decode(payload['mask_base64'],validate=True),payload['schematic'])
    if action=='export':
        return export_mask(**payload)
    if action=='import':
        return import_mask(**payload)
    if action in ('physical-mask', 'physical-oasis-mask'):
        import base64
        from .mask_drc import inspect_gds
        fmt = 'oasis' if action == 'physical-oasis-mask' else 'gds'
        encoded = payload[fmt+'_base64']
        mask = import_mask(encoded, payload['process'], top_cell=payload.get('top_cell'), stream_format=fmt)
        raw = base64.b64decode(encoded, validate=True)
        mask['drc'] = inspect_gds(raw, mask['process'], payload['rules'], mask['report']['top_cell'])
        return mask
    if action=='drc':
        from .mask_drc import check_mask
        return check_mask(**payload)
    raise ValueError('Unknown mask action.')


def dispatch(action,payload):
    """Use an installed optional extra or the explicitly registered local GDS/FDTDX environment."""
    import importlib.util
    if action in ('drc','physical-mask','physical-oasis-mask','lvs','lvs-oasis') and os.environ.get('ISOPHOTONIX_DRC_PYTHON'):
        chosen=os.environ['ISOPHOTONIX_DRC_PYTHON']
    elif action in ('drc','physical-mask','physical-oasis-mask','lvs','lvs-oasis') and all(importlib.util.find_spec(module) is not None for module in ('gdstk','klayout')):
        chosen=sys.executable
    elif os.environ.get('ISOPHOTONIX_GDS_PYTHON'):
        chosen=os.environ['ISOPHOTONIX_GDS_PYTHON']
    elif importlib.util.find_spec('gdstk') is not None:
        chosen=sys.executable
    else:
        chosen=interpreter('fdtdx','gpu')
    blob=json.dumps(payload,allow_nan=False).encode()
    if len(blob)>MAX_JSON:raise ValueError('GDS exchange exceeds the 12 MiB JSON request budget.')
    try:
        worker=subprocess.run([chosen,'-m','backend.gds_worker',action],input=blob,capture_output=True,
                    cwd=ROOT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=90)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise ValueError('The local GDS worker could not finish; install IsoPhotonIX[gds] or set ISOPHOTONIX_GDS_PYTHON.') from exc
    if worker.returncode:
        raise ValueError((worker.stderr.decode(errors='replace').strip()[-900:] or 'GDS worker failed.'))
    if len(worker.stdout)>MAX_JSON:
        raise ValueError('GDS result exceeds the 12 MiB exchange budget.')
    return json.loads(worker.stdout)


if __name__=='__main__':
    try:
        incoming=sys.stdin.buffer.read(MAX_JSON+1)
        if len(incoming)>MAX_JSON:raise ValueError('GDS request too large.')
        result=execute(sys.argv[1],json.loads(incoming))
        output=json.dumps(result,allow_nan=False,separators=(',',':')).encode()
        if len(output)>MAX_JSON:raise ValueError('GDS result exceeds the 12 MiB exchange budget.')
        sys.stdout.buffer.write(output)
    except (ValueError,KeyError,TypeError,RuntimeError,OverflowError) as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1)
