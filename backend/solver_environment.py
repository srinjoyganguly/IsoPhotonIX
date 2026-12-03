"""Select an explicitly configured native worker in the local IsoPhotonIX state."""
import json
import os
from pathlib import Path
import sys


def default_user_state():
    base = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share')
    selected = os.environ.get('ISOPHOTONIX_DATA_DIR') or os.environ.get('PHOTONICS_DATA_DIR')
    if selected:
        return Path(selected).expanduser()
    current, previous = base / 'isophotonix', base / 'photonics-workbench'
    return previous if previous.is_dir() and not current.exists() else current


def solver_interpreter(solver, device, data_dir):
    if solver=='angular-spectrum':
        if device=='cpu':return os.environ.get('ISOPHOTONIX_WAVE_CPU_PYTHON') or sys.executable
        if device=='gpu':return solver_interpreter('fdtdx','gpu',data_dir)
        raise ValueError('Choose CPU or NVIDIA GPU for scalar wave optics.')
    if solver=='eigenmode-expansion':
        if device!='cpu':raise ValueError('Finite-wall TE mode matching requires CPU.')
        return os.environ.get('ISOPHOTONIX_EME_PYTHON') or sys.executable
    if solver=='mpb':
        if device!='cpu':raise ValueError('MPB slab modes require CPU.')
        return os.environ.get('MPB_PYTHON') or solver_interpreter('meep','cpu',data_dir)
    if solver == 'fourier-modal':
        return (os.environ.get('ISOPHOTONIX_PERIODIC_CPU_PYTHON') or sys.executable) if device == 'cpu' else solver_interpreter('fdtdx', 'gpu', data_dir)
    override = os.environ.get(f'{solver.upper()}_PYTHON')
    if override:
        return override
    state = Path(data_dir) / '.local'
    registry = state / 'runtime.json'
    settings = json.loads(registry.read_text()) if registry.exists() else {}
    candidates = []
    if solver in ('fdtdx', 'beamz') and device in ('cpu', 'gpu'):
        candidates.append(f'{solver}_{device}_python')
    candidates.append(f'{solver}_python')
    if solver == 'fdtdx' and device == 'cpu':
        # A managed CUDA installation also proves its CPU execution path.
        candidates.append('fdtdx_gpu_python')
    for key in candidates:
        if settings.get(key):
            return settings[key]
    if solver == 'beamz':
        return sys.executable
    legacy = state / ('meep-conda' if solver == 'meep' else 'fdtdx-env') / 'bin/python'
    return str(legacy) if legacy.exists() else sys.executable
