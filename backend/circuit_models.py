"""Create portable component data from a certified finite-height two-port acquisition."""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import numpy as np

from .archive_io import open_artifact
from .compact_network import PHASE_CONVENTION, solve_circuit
from .ports3d import ModalPortStudy
from .sparameters import stored_sparameters


def _read(path):
    with open_artifact(path) as stream:return json.load(stream)


def _hash(path):
    with open_artifact(path) as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def model_from_job(directory):
    from .passport import build_passport
    path=Path(directory)
    job=_read(path/'job.json')
    if job.get('status')!='completed' or job.get('config',{}).get('study_type')!='waveguide-ports-3d':
        raise ValueError('Choose a completed finite-height straight/gap two-port job.')
    build_passport(job,path)
    m=_read(path/'metadata.json')
    cfg=ModalPortStudy.model_validate(m['config'])
    ports=m['ports'];solver=cfg.solver
    if solver=='meep' and ports.get('phase_convention_version')!=2:
        raise ValueError('Historical Meep reflection gauge is incompatible. Reacquire with signed modal-flux normalization.')
    if (solver=='fdtdx' and ('center sample is real and positive' not in ports.get('mode_gauge','')
                             or 'Unit-power reciprocal' not in ports.get('normalization',''))):
        raise ValueError('Unknown FDTDX modal basis or power normalization.')
    snapshot=m.get('implementation_snapshot')
    if not snapshot or _hash(path/'implementation.zip')!=snapshot['sha256']:
        raise ValueError('Missing certified native numerical source snapshot.')
    coeff=stored_sparameters(path,m);mask=coeff['valid_bin']&coeff['mode_valid']
    basis='meep-mpb-ey-signed-v2' if solver=='meep' else 'fdtdx-reciprocal-ey-v1'
    section={'basis':basis,'core_yz_size':[cfg.core.size.y,cfg.core.size.z],
             'core_yz_position':[cfg.core.position.y,cfg.core.position.z],'core_index':cfg.core.refractive_index,
             'cladding_index':cfg.cladding_index,'resolution':cfg.resolution,'aperture_yz_um':ports['aperture_yz_um'],
             'transverse_domain':[cfg.geometry.domain.y,cfg.geometry.domain.z],
             'solver_version':m['versions'][solver],'gauge':ports['mode_gauge'],'normalization':ports['normalization'],
             'substrate':None if cfg.substrate is None else {'index':cfg.substrate.refractive_index,
                    'z':cfg.substrate.position.z,'h':cfg.substrate.size.z}}
    profile=hashlib.sha256(json.dumps(section,sort_keys=True,allow_nan=False).encode()).hexdigest()
    neff=coeff.get('mode_neff_ports')
    if neff is None:neff=np.column_stack((coeff['mode_neff'],coeff['mode_neff']))
    ports_out=[dict(name=f'p{i+1}',outward=axis,reference_plane_um=ports[f'port_{i+1}_x_um'],
                    profile_id=profile,neff_real=neff[:,i].real.tolist(),neff_imag=neff[:,i].imag.tolist())
               for i,axis in enumerate(('-x','+x'))]
    src={'kind':'native-job','label':f'{solver} {cfg.device} finite-height two-port','job_id':job['id'],
         'config_sha256':_hash(path/'config.json'),'metadata_sha256':_hash(path/'metadata.json'),
         'sparameters_sha256':_hash(path/'sparameters.npz'),'implementation_sha256':snapshot['sha256']}
    if 'project' in job:src['project_sha256']=job['project']['sha256']
    return dict(schema='isophotonix-compact-model',schema_version=1,name=m['config']['geometry']['name'],
                source=src,basis_id=basis,normalization='unit-modal-power',phase_convention=PHASE_CONVENTION,
                wavelength_um=coeff['wavelength_um'].tolist(),valid_bin=mask.tolist(),ports=ports_out,
                s_real=[v.real.tolist() if ok else None for v,ok in zip(coeff['s'],mask)],
                s_imag=[v.imag.tolist() if ok else None for v,ok in zip(coeff['s'],mask)])


def network_bundle(network):
    from . import compact_network
    from .reproduce import _cell, _notebook
    result=solve_circuit(network)
    run_code="""from pathlib import Path
import hashlib
import json
import numpy as np
from compact_network import solve_circuit

network = json.loads(Path('network.json').read_bytes())
result = solve_circuit(network)
digest = hashlib.sha256(json.dumps(network, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
if digest == json.loads(Path('manifest.json').read_bytes())['network_sha256']:
    reference = json.loads(Path('reference.json').read_bytes())
    if result['valid_bin'] != reference['valid_bin']:
        raise ValueError('Qualification mask differs from the exported reference.')
    for key in ('s_real', 's_imag'):
        for current, previous in zip(result[key], reference[key], strict=True):
            if current is not None:
                np.testing.assert_allclose(current, previous, atol=1e-12, rtol=1e-10)
print(json.dumps(result, indent=2, allow_nan=False))
"""
    digest=hashlib.sha256(json.dumps(network,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    def encode(record):return (json.dumps(record,indent=2,allow_nan=False)+'\n').encode()
    book=_notebook([_cell('markdown','# Local compact-network calculation\n\nEdit network.json and run all cells. The numerical model composes supplied modal S matrices on their recorded grids.','scope'),
                    _cell('code',run_code,'solve-and-compare')])
    files={'network.json':encode(network),'manifest.json':encode({'network_sha256':digest}),'reference.json':encode(result),
           'compact_network.py':Path(compact_network.__file__).read_bytes(),'run.py':run_code.encode(),'network.ipynb':book,
           'requirements.txt':f'numpy=={np.__version__}\n'.encode(),'LICENSE':(Path(__file__).resolve().parents[1]/'LICENSE').read_bytes(),
           'README.md':b'Run python run.py or open network.ipynb with a local Python 3.11 kernel with NumPy installed. Edit network.json to evaluate new circuits. Data are supplied complex modal samples; this bundle runs network algebra only.\n'}
    chunk=io.BytesIO()
    with zipfile.ZipFile(chunk,'w',zipfile.ZIP_DEFLATED) as z:
        for name,content in files.items():z.writestr(name,content)
    return chunk.getvalue()
