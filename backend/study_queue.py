"""Immutable queue inputs and conservative launch admission for local project studies."""
import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path
import shutil
import subprocess

from .source_snapshot import numerical_source_files

PRIORITIES = {'high': 0, 'normal': 1, 'low': 2}
MIB = 1024**2
LIMIT = 32


def digest(data):
    return hashlib.sha256(data).hexdigest()


def implementation_id():
    files = numerical_source_files()
    return digest(json.dumps({name: digest(data) for name, data in files.items()},
                             sort_keys=True, separators=(',', ':')).encode())


def planned_resources(config, estimate):
    if estimate.get('work_type')=='angular-spectrum':
        resources={k:estimate[k] for k in ('work_type','cells','planes','fft_count','planning_memory_mib','planning_disk_mib')}
    elif estimate.get('work_type')=='vector guided mode':
        resources={key:estimate[key] for key in ('work_type','cells','stage_count','planning_memory_mib')}
        resources['planning_disk_mib']=max(32,math.ceil(estimate['cells']*192/2**20))
    elif estimate.get('work_type')=='periodic-fdfd':
        resources={key:estimate[key] for key in ('work_type','cells','unknowns_per_wavelength','wavelengths','planning_memory_mib','planning_disk_mib')}
    elif estimate.get('work_type') == 'electrostatic-capacitance':
        resources = {k:estimate[k] for k in ('work_type','cells','ny','nz','planning_memory_mib','planning_disk_mib')}
    elif estimate.get('work_type')=='planar-propagation':
        resources={k:estimate[k] for k in ('work_type','cells','steps','stage_count','planning_memory_mib')}
        resources['planning_disk_mib']=max(32,math.ceil(estimate['cells']*128/2**20))
    elif estimate.get('work_type') in ('guided-modes','planar-eme'):
        resources={k:estimate[k] for k in ('work_type','cells','modes_requested','wavelengths','planning_memory_mib')}
        resources['planning_disk_mib']=32
    elif estimate.get('work_type') == 'spectral-boundary':
        resources = {key:estimate[key] for key in ('work_type','orders','unknowns_per_wavelength','wavelengths','planning_memory_mib')}
        resources['planning_disk_mib']=32
    else:
        cells = estimate['cells']
        steps = estimate.get('maximum_steps_per_stage', estimate.get('estimated_steps'))
        stages = estimate.get('stage_count', 1)
        if not all(type(v) is int and v > 0 for v in (cells, stages, steps)):
            raise ValueError('A queued study requires a physical size and timestep estimate.')
        resources={'cells':cells,'steps_per_stage':steps,'stages':stages,
                   'planning_memory_mib':max(1,math.ceil(estimate['planning_memory_mib'])),
                   'planning_disk_mib':max(32,math.ceil(cells*128/MIB))}
    spectral=estimate.get('work_type')=='spectral-boundary'
    accelerator=config.get('device')=='gpu'
    jax_worker=config.get('solver') in ('fdtdx','beamz') or ((spectral or estimate.get('work_type')=='angular-spectrum') and accelerator)
    # Fixed interpreter/compiler reservations supplement the study's physical
    # allocation estimate. Fourier CPU budgets already include their runtime.
    overhead=2048 if jax_worker and accelerator else 1024 if jax_worker else 0 if spectral else 256
    resources['planning_host_mib']=resources['planning_memory_mib']+overhead
    resources['host_runtime_reservation_mib']=overhead
    if accelerator:
        allocation = resources['planning_memory_mib']
        if 'planning_device_mib' in estimate:
            # This exception derives from a specific measured device footprint.
            # Never use an arbitrary estimate to reduce another job's reservation.
            from .solver_environment import FINE_DEVICE_MIB, FINE_GRID, planned_grid
            if (planned_grid(config) != FINE_GRID or estimate['planning_device_mib'] != FINE_DEVICE_MIB
                    or estimate.get('grid') != list(FINE_GRID) or estimate.get('cells') != math.prod(FINE_GRID)):
                raise ValueError('This guide does not match the measured device memory plan.')
            allocation = FINE_DEVICE_MIB
        resources['planning_gpu_mib']=allocation+1024
        resources['gpu_runtime_reservation_mib']=1024
        if estimate.get('minimum_free_mib'):
            limits = estimate['minimum_free_mib']
            resources['minimum_free_mib'] = dict(host=limits['host'],gpu=limits['device'],disk=limits['disk'])
    return resources


def make_record(config_bytes, project_bytes, estimate, priority, after, sequence):
    resources = planned_resources(json.loads(config_bytes), estimate)
    return {'version': 1, 'sequence': sequence, 'priority': priority, 'after': list(after),
            'config_sha256': digest(config_bytes), 'project_sha256': digest(project_bytes),
            'implementation_sha256': implementation_id(), 'resources':resources}


def check_inputs(job, output):
    record = job['queue']
    raw = (output/'config.json').read_bytes()
    if digest(raw) != record['config_sha256'] or json.loads(raw) != job['config']:
        raise ValueError('Queued configuration changed. Review the design and submit a new run.')
    if digest((output/'project.json').read_bytes()) != record['project_sha256']:
        raise ValueError('Queued project changed. Review the design and submit a new run.')
    if implementation_id() != record['implementation_sha256']:
        raise ValueError('Numerical implementation changed while this study was queued. Resubmit with the current implementation.')


def _gpu_memory():
    tool = shutil.which('nvidia-smi')
    if tool is None:
        raise ValueError('NVIDIA memory telemetry is unavailable for the queued GPU study.')
    try:
        result = subprocess.run([tool, '--query-gpu=uuid,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], check=True, timeout=5, capture_output=True, text=True)
        cards = [line.split(',') for line in result.stdout.strip().splitlines()]
        if len(cards) != 1:
            raise ValueError('The queue currently qualifies a host with one visible NVIDIA GPU.')
        identifier, total, free = (s.strip() for s in cards[0])
        if not identifier.startswith('GPU-') or not (0 <= int(free) <= int(total)):
            raise ValueError('Invalid NVIDIA memory observation.')
        return identifier, int(total), int(free)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise ValueError(f'Cannot admit a GPU job from this device reading: {error}') from error


def capacity(device, directory):
    from .solver_environment import host_memory_bytes
    total, free = host_memory_bytes(use_cgroups=device == 'gpu')
    disk = shutil.disk_usage(directory)
    result = {'host_total_mib': total//MIB, 'host_free_mib': free//MIB,
              'disk_total_mib': disk.total//MIB, 'disk_free_mib': disk.free//MIB}
    if device == 'gpu':
        identifier, total, free = _gpu_memory()
        result.update(gpu_uuid=identifier, gpu_total_mib=total, gpu_free_mib=free)
    return result


def reservations(requested, device):
    """Hold 20% of available memory and 10% of free disk outside the job's allowance."""
    required = [('host', requested.get('planning_host_mib',requested['planning_memory_mib']), .80),
                ('disk', requested['planning_disk_mib'], .90)]
    if device == 'gpu':
        required.append(('gpu', requested.get('planning_gpu_mib',requested['planning_memory_mib']), .80))
    return required


def admission_thresholds(config, estimate):
    planned = planned_resources(config, estimate)
    return {name: max(math.ceil(amount/share), planned.get('minimum_free_mib', {}).get(name,0))
            for name, amount, share in reservations(planned, config['device'])}


def resource_state(requested, available, device):
    for resource, amount, share in reservations(requested, device):
        minimum = requested.get('minimum_free_mib',{}).get(resource,0)
        if minimum > available[resource+'_total_mib']:
            raise ValueError(f'This run needs {minimum} MiB free {resource} capacity.')
        if amount > available[resource+'_total_mib'] * share:
            raise ValueError(f'{amount} MiB of planned {resource} capacity exceeds the machine admission limit.')
        if minimum > available[resource+'_free_mib']:
            return f'Waiting for {minimum} MiB free {resource} capacity.'
        if amount > available[resource+'_free_mib'] * share:
            return f'Waiting for {resource} capacity ({amount} MiB planned).'
    return None


def gpu_slot():
    """One private Linux user-level GPU lease shared by independent local run stores."""
    runtime = os.environ.get('XDG_RUNTIME_DIR')
    base = Path(runtime) if runtime else Path(tempfile.gettempdir())
    if not base.is_absolute() or base.resolve() != base:
        raise ValueError('The GPU lease requires a canonical runtime directory.')
    location = base / f'isophotonix-gpu-{os.geteuid()}'
    location.mkdir(mode=0o700, exist_ok=True)
    directory = os.open(location, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError('The GPU lease directory must be private to this user.')
        fd = os.open('worker.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            os.close(fd)
            raise ValueError('Invalid local GPU lease file.')
        return fd
    finally:
        os.close(directory)

def verify_target(config):
    from .capabilities import capabilities
    from .ports_capabilities import port_capabilities
    requested = (config['solver'], config['device'])
    discover = port_capabilities if config.get('study_type') == 'waveguide-ports-3d' else capabilities
    targets = discover(target=requested)['targets']
    target = next((row for row in targets if (row['solver'], row['device']) == requested), None)
    if target is None or not target['available']:
        raise ValueError((target or {}).get('reason', 'The selected solver is unavailable at launch.'))
    if requested == ("meep","gpu") and config.get("schema_version") != 1:
        from .solver_environment import meep_volume_supported
        from .capabilities import volume_target
        volume = volume_target(target)
        if not meep_volume_supported(config) or not volume["available"]:
            raise ValueError(volume.get("reason","Meep CUDA volume support was not verified."))
