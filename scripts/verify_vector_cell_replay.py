"""Check a Studio vector-cell receipt against the original worker and two executed standalone exports."""
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.vector_cell_results import read_arrays, response


def verify(browser_path, run_directory, replay):
    browser = json.loads(Path(browser_path).read_bytes())
    run_directory = Path(run_directory)
    job = json.loads((run_directory / 'job.json').read_bytes())
    if (job['id'] != browser['job'] or job['status'] != 'completed'
            or job['config']['study_type'] != 'vector-periodic-cell' or browser['errors']):
        raise ValueError('The browser and completed native vector-cell job must match.')
    source = browser['source']
    component = browser['component']
    native = read_arrays(run_directory)
    view = response(run_directory, source, component)
    selected = native['transmitted_e_' + source]['xy'.index(component)]
    if (browser['field'] != list(selected.shape)
            or not np.allclose(browser['sums'],view['measurement']['zero_order_power_sum'],rtol=1e-12,atol=1e-12)
            or not np.isclose(browser['peak_received'],abs(selected).max(),rtol=1e-12,atol=1e-12)):
        raise ValueError('Browser samples differ from the selected complex native field.')
    replay = Path(replay)
    outputs = list((replay/'output').glob('*/reproduction-check.json'))
    if len(outputs) != 1:
        raise ValueError('Supply a replay directory with exactly one executed notebook output.')
    code = [c for c in json.loads((replay/'executed.ipynb').read_bytes())['cells'] if c['cell_type']=='code']
    if not code or any(c['execution_count'] is None or any(o['output_type']=='error' for o in c['outputs']) for c in code):
        raise ValueError('Every exported notebook code cell must have executed successfully.')
    differences = {}
    for label,path in [('archived GUI',replay/'reference'),('Python',replay/'python-result'),('notebook',outputs[0].parent)]:
        if label != 'archived GUI':
            status=json.loads((path/'reproduction-check.json').read_bytes())
            if not all(status.get(key) is True for key in (
                    'all_arrays_exact','actual_target_preserved','recorded_implementation_preserved','versions_match')):
                raise ValueError(f'{label} failed its original environment, source or sampled-array comparison.')
        # Archived references contain the same data and metadata as the original GUI worker.
        values=read_arrays(path)
        if set(native)!=set(values) or any(values[k].dtype!=v.dtype or not np.array_equal(values[k],v) for k,v in native.items()):
            raise ValueError(f'{label} differs from the registered native GUI arrays.')
        differences[label]={key:float(np.max(abs(values[key]-v))) for key,v in native.items()}
    sha=hashlib.sha256((run_directory/'arrays.npz').read_bytes()).hexdigest()
    return dict(studio={k:v for k,v in browser.items() if k!='job'},array_max_abs_difference=differences,
                notebook_code_cells=len(code),original_job_arrays_sha256=sha)
