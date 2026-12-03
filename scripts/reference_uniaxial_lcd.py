"""Extract the native thickness sweep and material/source settings from one public Lumerical LCD project."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import struct
import numpy as np

FSP_SHA='dfc99bd490124789b374dd120112599f15e3f7efada34cd5db1b31bc0161365f'
PROTOCOL_SHA='26d563f52f0782d1be32267aa72a77587072313d2b4ea1d459432cf454a8199d'
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/uniaxial-lumerical-protocol.json'


def digest(path):
    with path.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()


def native_reference(project):
    b=project.read_bytes()
    if hashlib.sha256(b).hexdigest()!=FSP_SHA or not b.startswith(b'LUMERICAL file version 1.1'):
        raise ValueError('Unsupported revision of the official Lumerical project.')
    def scalar(name,start=0):
        key=name.encode()+b'\0';p=b.index(key,start)+len(key)
        if struct.unpack_from('<II',b,p)!=(1,1):raise ValueError('Unexpected scalar encoding: '+name)
        return struct.unpack_from('<d',b,p+8)[0]
    def dataset(name,start,shape):
        k=name.encode()+b'\0';p=b.index(k,start)+len(k)
        tag=b'null\0';p=b.index(tag,p,p+16)+len(tag)
        n=int(np.prod(shape))
        header=(n,len(shape),*shape,1,1)
        if struct.unpack_from('<'+'I'*len(header),b,p)!=header:raise ValueError('Unexpected native dimensions in '+name)
        values=np.frombuffer(b,dtype='<f8',offset=p+4*len(header),count=n)
        if not np.isfinite(values).all():raise ValueError('Nonfinite vendor array: '+name)
        return values
    # Bind scalar fields to the single source and the recorded sweep to the trailing result block.
    src=b.index(b'::model::source\0');source_start=b.rindex(b'BBFrequencyStart\0',0,src)
    f=scalar('frequency',source_start);wave=299792458e6/f
    if not math.isclose(scalar('frequency1',source_start),f) or not math.isclose(scalar('frequency2',source_start),f):
        raise ValueError('This source is not at one wavelength.')
    crystal=b.index(b'1.5;1.5;1.6\0')
    if b'LC\0' not in b[crystal:crystal+48] or b'LC attribute\0' not in b[crystal:crystal+800]:
        raise ValueError('The indexed solid has no liquid-crystal director binding.')
    indices=[float(x) for x in b[crystal:b.index(b'\0',crystal)].split(b';')]
    director=b.index(b'Rotation angles\0',crystal)
    angles=[float(dataset(k,director,(1,1,1))[0]) for k in ('theta','phi')]
    result=b.index(b'param0::values19::value\0')
    result=b.index(b'result0::opname\0',result)
    t=dataset('thickness',result,(1,20))*1e6
    r=dataset('ratio',b.index(b'thickness\0',result)+len('thickness')+1,(1,1,20))
    if not np.all(np.diff(t)>0) or not np.all(r>=1):raise ValueError('Malformed native thickness/ellipticity sweep.')
    return {'source_sha256':FSP_SHA,'native_project_version':'1.1','cladding_index':scalar('backgroundIndex'),
        'local_material_index_xyz':indices,'director_theta_phi_rad':angles,'frequency_hz':f,'wavelength_um':wave,
        'incident_polarization_deg':scalar('polarizationAngle',source_start),'thickness_um':t.tolist(),
        'major_minor':r.tolist(),'minor_major':(1/r).tolist(),
        'native_analysis':'Magnitude of major/minor electric-field ellipse from 400 evenly spaced optical phases in the far-field specular order.',
        'source_article':'https://optics.ansys.com/hc/en-us/articles/360042216294-Polarization-properties-of-a-uniaxial-liquid-crystal'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('-o','--output',required=True,type=Path)
    args=p.parse_args()
    if digest(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Preregistered LCD protocol changed.')
    with args.output.open('x') as f:json.dump(native_reference(args.project),f,indent=2,allow_nan=False);f.write('\n')
