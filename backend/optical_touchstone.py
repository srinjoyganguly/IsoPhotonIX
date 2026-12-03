"""Touchstone 2.0 full-matrix interchange for declared optical unit-power modes."""
import hashlib
import re

import numpy as np

from .compact_network import _model

C_UM_HZ = 299792458e6


def export_touchstone(model):
    wavelengths,valid,ports,matrices=_model(model)
    n=len(ports)
    if not np.any(valid):
        raise ValueError('A Touchstone file requires at least one qualified frequency.')
    lines=['[Version] 2.0','! Optical unit-modal-power scattering coefficients; see the matching optical basis JSON.',
           '# Hz S RI R 1',f'[Number of Ports] {n}']
    if n==2:
        lines.append('[Two-Port Data Order] 12_21')
    lines.extend([f'[Number of Frequencies] {sum(valid)}','[Reference] '+' '.join(['1']*n),
                  '[Matrix Format] Full','[Network Data]'])
    for i in reversed(np.flatnonzero(valid)):
        values=[format(C_UM_HZ/wavelengths[i],'.17g')]
        for z in matrices[i].ravel():
            values.extend([format(z.real,'.17g'),format(z.imag,'.17g')])
        lines.append(' '.join(values))
    data=('\n'.join([*lines,'[End]'])+'\n').encode('ascii')
    metadata={k:v for k,v in model.items() if k not in ('s_real','s_imag')}
    masked={str(i):[model['s_real'][i],model['s_imag'][i]] for i,ok in enumerate(valid) if not ok}
    side=dict(schema='isophotonix-touchstone-basis-v1',touchstone_sha256=hashlib.sha256(data).hexdigest(),
              reference='unit-power optical waves; dimensionless reference 1',metadata=metadata,masked_rows=masked)
    return data,side


def import_touchstone(data,side):
    if not isinstance(data,bytes) or len(data)>6*1024*1024:
        raise ValueError('Supply an ASCII Touchstone 2.0 file within 6 MiB.')
    if (not isinstance(side,dict) or set(side)!={'schema','touchstone_sha256','metadata','masked_rows','reference'}
            or side['schema']!='isophotonix-touchstone-basis-v1'
            or side['touchstone_sha256']!=hashlib.sha256(data).hexdigest()
            or side['reference']!='unit-power optical waves; dimensionless reference 1'):
        raise ValueError('Supply the matching optical mapping, reference convention and stream digest.')
    head={};tokens=[];collect=False;done=False;option=None
    try:
        text=data.decode('ascii')
    except UnicodeError as exc:
        raise ValueError('Touchstone text must be ASCII.') from exc
    for raw in text.splitlines():
        line=raw.partition('!')[0].strip()
        if not line:continue
        if done:raise ValueError('Unexpected content after Touchstone End.')
        if line.startswith('['):
            match=re.fullmatch(r'\[([^\]]+)\]\s*(.*)',line)
            if not match:raise ValueError('Malformed Touchstone keyword.')
            key,value=match.group(1).lower(),match.group(2).strip().lower()
            if key=='end':
                if not collect or value:raise ValueError('Invalid Touchstone end marker.')
                done=True;continue
            if key=='network data':
                if collect or value:raise ValueError('Invalid network data marker.')
                collect=True;continue
            if collect or key in head or key not in {'version','number of ports','number of frequencies','two-port data order','matrix format','reference'}:
                raise ValueError('Unsupported or repeated Touchstone keyword.')
            head[key]=value
        elif line.startswith('#'):
            if collect or option is not None:raise ValueError('Unexpected or duplicate Touchstone option line.')
            option=line[1:].strip().lower().split()
        elif collect:
            tokens.extend(line.split())
        else:
            raise ValueError('Unexpected Touchstone header or multiline option.')
    if (not done or head.get('version')!='2.0' or head.get('matrix format','full')!='full'
            or not option or len(option)!=5 or option[1]!='s' or option[3]!='r' or float(option[4])!=1
            or option[0] not in ('hz','khz','mhz','ghz') or option[2] not in ('ri','ma','db')):
        raise ValueError('Use Touchstone 2.0 full optical S matrices with an explicit real unit reference.')
    n=int(head.get('number of ports','0'));count=int(head.get('number of frequencies','0'))
    refs=head.get('reference','').split()
    if not 1<=n<=8 or not 1<=count<=512 or (refs and (len(refs)!=n or any(float(x)!=1 for x in refs))):
        raise ValueError('Invalid number of ports or frequencies, or incompatible optical normalization.')
    order=head.get('two-port data order')
    if (n==2 and order not in ('12_21','21_12')) or (n!=2 and order is not None):
        raise ValueError('Specify the Touchstone two-port data order for exactly two ports.')
    if len(tokens)!=count*(1+2*n*n):
        raise ValueError('Touchstone sample count does not match its full matrices.')
    a=np.array([float(x) for x in tokens]).reshape(count,-1)
    if not np.isfinite(a).all() or (a[:,0]<=0).any() or (np.diff(a[:,0])<=0).any():
        raise ValueError('Frequencies must increase strictly and all supplied values must be finite.')
    frequencies=a[:,0]*{'hz':1,'khz':1e3,'mhz':1e6,'ghz':1e9}[option[0]]
    first,second=a[:,1::2],a[:,2::2]
    if option[2]=='ri':values=first+1j*second
    else:
        if option[2]=='ma' and np.any(first<0):raise ValueError('Magnitude-angle magnitudes must be nonnegative.')
        mag=first if option[2]=='ma' else 10**(first/20)
        values=mag*np.exp(1j*np.radians(second))
    matrices=values.reshape(count,n,n)
    if n==2 and order=='21_12':matrices=matrices.transpose(0,2,1)
    meta=dict(side['metadata'])
    valid=meta.get('valid_bin',[]);waves=meta.get('wavelength_um',[])
    if len(waves)!=len(valid) or sum(v is True for v in valid)!=count or len(meta.get('ports',[]))!=n:
        raise ValueError('Optical mapping and Touchstone dimensions disagree.')
    accepted=np.asarray([w for w,v in zip(waves,valid,strict=True) if v],dtype=float)
    if not np.allclose(accepted,C_UM_HZ/frequencies[::-1],rtol=2e-12,atol=0):
        raise ValueError('The optical mapping does not match the frequency grid.')
    masked=side['masked_rows']
    if set(masked)!={str(i) for i,v in enumerate(valid) if not v}:
        raise ValueError('A masked native row is missing or repeated.')
    it=iter(matrices[::-1]);real=[];imag=[]
    for i,ok in enumerate(valid):
        if ok:
            m=next(it);r,j=m.real.tolist(),m.imag.tolist()
        else:r,j=masked[str(i)]
        real.append(r);imag.append(j)
    meta.update(s_real=real,s_imag=imag)
    _model(meta)
    return meta
