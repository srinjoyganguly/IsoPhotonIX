"""Run, replay and export the native local full-vector diffraction cell."""
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from ._resources import activate_backend
activate_backend()
from backend import vector_periodic_cell
from backend.runtime import interpreter


def run_vector_cell(spec):
    """Run native Meep through the explicitly registered CPU interpreter."""
    vector_periodic_cell.validated(spec)
    with tempfile.TemporaryDirectory(prefix='isophotonix-vector-cell-') as tmp:
        root=Path(tmp)
        inp,out=root/'design.json',root/'measurement.json'
        inp.write_text(json.dumps(spec,allow_nan=False),encoding='utf-8')
        subprocess.run([interpreter('meep','cpu'),str(Path(vector_periodic_cell.__file__).resolve()),str(inp),str(out)],
                       check=True)
        return json.loads(out.read_bytes())


def vector_cell_bundle(spec, reference=None):
    from backend.reproduce import _cell,_notebook
    vector_periodic_cell.validated(spec)
    module=Path(vector_periodic_cell.__file__)
    if reference is not None and (reference.get('schema')!='isophotonix-vector-periodic-result-v1'
                                  or reference.get('config')!=spec):
        raise ValueError('Use a periodic-cell measurement with this exact design and target.')
    code="""from pathlib import Path
import json
import numpy as np
import os
import subprocess
import tempfile
from importlib.util import find_spec
design=json.loads(Path('design.json').read_bytes())
if find_spec('meep') is not None:
    from vector_periodic_cell import measure
    measurement=measure(design)
else:
    native=os.environ.get('MEEP_PYTHON')
    if not native:raise RuntimeError('Select a Meep CPU kernel or set MEEP_PYTHON to its local interpreter.')
    with tempfile.TemporaryDirectory() as temp:
        output=Path(temp)/'measurement.json'
        subprocess.run([native,'vector_periodic_cell.py','design.json',str(output)],check=True,
                       env={**os.environ,'MPLBACKEND':'Agg'})
        measurement=json.loads(output.read_bytes())
reference_path=Path('reference.json')
if reference_path.exists():
    expected=json.loads(reference_path.read_bytes())
    if design==expected['config']:
        for key in ('r','t','zero_order_power_sum'):
            np.testing.assert_allclose(measurement[key],expected[key],rtol=2e-7,atol=2e-8)
        assert measurement['settled']==expected['settled']
print(json.dumps({key:measurement[key] for key in ('t','r','zero_order_power_sum','settled')},indent=2))
"""
    chart="""import matplotlib.pyplot as plt
s=np.asarray(measurement['t'])
power=s[:,:,0]**2+s[:,:,1]**2
fig,ax=plt.subplots(figsize=(4.6,3.4))
image=ax.imshow(power,vmin=0,vmax=1,cmap='viridis')
ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['x','y'],yticklabels=['x','y'],
       xlabel='Incident polarization',ylabel='Received polarization',title='Zero-order transmitted power')
for i in range(2):
    for j in range(2):ax.text(j,i,f'{power[i,j]:.5f}',ha='center',va='center',color='white' if power[i,j]<.5 else 'black')
fig.colorbar(image,ax=ax,label='Power fraction')
fig.tight_layout()
plt.show()
"""
    encode=lambda v:(json.dumps(v,indent=2,allow_nan=False)+'\n').encode()
    book=_notebook([_cell('markdown','# Vector diffraction from a doubly periodic dielectric cell\n\nEdit design.json and run the cells with a local Meep CPU kernel, or set MEEP_PYTHON to the local Meep interpreter. The electric-field amplitudes use fixed x and y lab polarizations.','intro'),
                    _cell('code',code,'solve'),_cell('code',chart,'power')])
    content={'design.json':encode(spec),'vector_periodic_cell.py':module.read_bytes(),'run.py':code.encode(),
             'vector-cell.ipynb':book,'README.md':b'Use the local conda-forge pymeep 1.35.0 CPU environment with NumPy. Run python run.py or execute vector-cell.ipynb. Set MEEP_PYTHON to the local Meep interpreter when using a separate notebook kernel. The notebook also uses matplotlib and an IPython kernel. Each run repeats two independent polarizations and their empty-cell references.\n',
             'LICENSE':(module.parent.parent/'LICENSE').read_bytes()}
    if reference is not None:content['reference.json']=encode(reference)
    dest=io.BytesIO()
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in content.items():z.writestr(name,raw)
    return dest.getvalue()


def add_actions(actions):
    ex=actions.add_parser('vector-example',help='edit a finite-height post periodic along two directions in air')
    ex.add_argument('--output','-o',type=Path,required=True)
    for operation in ('vector-run','vector-export'):
        sub=actions.add_parser(operation)
        sub.add_argument('design',type=Path)
        sub.add_argument('--output','-o',type=Path,required=True)
        if operation=='vector-export':sub.add_argument('--reference',type=Path)


def run_cli(args):
    if args.output.exists():raise FileExistsError(args.output)
    if args.operation=='vector-example':
        answer=vector_periodic_cell.example()
    else:
        spec=json.loads(args.design.read_bytes())
        if args.operation=='vector-export':
            ref=json.loads(args.reference.read_bytes()) if args.reference else None
            bundle=vector_cell_bundle(spec,ref)
            with args.output.open('xb') as stream:stream.write(bundle)
            return 0
        answer=run_vector_cell(spec)
    with args.output.open('x') as stream:json.dump(answer,stream,indent=2,allow_nan=False);stream.write('\n')
    return 0
