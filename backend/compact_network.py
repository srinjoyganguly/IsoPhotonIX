"""Compose complex single-mode scattering matrices at explicit reference planes using NumPy."""
import math
import re
import numpy as np

PHASE_FLOOR=1e-8
CONDITION_LIMIT=1e10
RELATIVE_PIVOT_FLOOR=1e-10
DIAGNOSTIC_TOLERANCE=1e-6
PHASE_CONVENTION='exp(-iwt),forward-exp(+ibetaL)'


def _keys(value,keys,label):
    if not isinstance(value,dict) or set(value)!=set(keys):
        raise ValueError(f'{label} requires exactly: '+', '.join(sorted(keys)))


def _id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',value):
        raise ValueError('Use a 1–96 character simple identifier.')
    return value


def _name(value):
    if not isinstance(value,str) or not 1<=len(value.strip())<=160 or any(ord(c)<32 for c in value):
        raise ValueError('Use a printable 1–160 character name.')
    return value


def _number(value,low,high,lbl):
    if type(value) not in (int,float) or not low<=value<=high or not math.isfinite(value):
        raise ValueError(f'{lbl} is outside the supported finite range [{low},{high}].')
    return value


def _list(value,lo,hi,label):
    if not isinstance(value,list) or not lo<=len(value)<=hi:
        raise ValueError(f'{label} must contain {lo}–{hi} entries.')
    return value


def _vec(row,n,low,high,label):
    return np.asarray([_number(v,low,high,label) for v in _list(row,n,n,label)],dtype=float)


def _version(value,schema):
    if value['schema']!=schema or type(value['schema_version']) is not int or value['schema_version']!=1:
        raise ValueError(f'Expected {schema} version 1.')


def _input_matrix(value,n):
    return np.array([_vec(r,n,-1e6,1e6,'S amplitude') for r in _list(value,n,n,'S matrix')])


def _model(m):
    _keys(m,('schema','schema_version','name','wavelength_um','valid_bin','ports','basis_id','normalization',
              'phase_convention','s_real','s_imag','source'),'Compact model')
    _version(m,'isophotonix-compact-model');_name(m['name']);_id(m['basis_id'])
    if m['normalization']!='unit-modal-power' or m['phase_convention']!=PHASE_CONVENTION:
        raise ValueError('Use a declared unit-modal-power basis and the supported complex propagation convention.')
    source=m['source']
    if not isinstance(source,dict) or source.get('kind') not in ('native-job','native-calibration','circuit-reduction','analytical','user-supplied'):
        raise ValueError('Declare the provenance of the measured or analytical component model.')
    allowed={'kind','label','job_id','config_sha256','sparameters_sha256','metadata_sha256','implementation_sha256','project_sha256'}
    if set(source)-allowed:raise ValueError('Unknown component provenance field.')
    _name(source.get('label'))
    if source['kind']=='native-calibration' and not {'config_sha256','sparameters_sha256','metadata_sha256','implementation_sha256'} <= set(source):
        raise ValueError('Native calibration lacks its field or acquisition digests.')
    if source['kind']=='circuit-reduction' and not {'config_sha256','project_sha256'} <= set(source):
        raise ValueError('A circuit reduction needs its source network and placement digests.')
    if source['kind']=='native-job':
        if not {'job_id','config_sha256','sparameters_sha256','metadata_sha256','implementation_sha256'}<=set(source):
            raise ValueError('Native-job component lacks its provenance digests.')
        if not re.fullmatch('[0-9a-f]{32}',str(source['job_id'])):raise ValueError('Invalid native job ID.')
    if any(not re.fullmatch('[a-f0-9]{64}',str(v)) for k,v in source.items() if k.endswith('_sha256')):
        raise ValueError('Invalid source SHA-256 digest.')
    wavelengths=_list(m['wavelength_um'],1,512,'Wavelength grid');f=len(wavelengths)
    wavelengths=_vec(wavelengths,f,.01,1000,'Wavelength in µm')
    if np.any(np.diff(wavelengths)<=0):raise ValueError('Wavelengths must increase strictly.')
    valid=_list(m['valid_bin'],f,f,'Validity flags')
    if any(type(v) is not bool for v in valid):raise ValueError('Use boolean validity flags.')
    tables={}
    widths=_list(m['ports'],1,8,'Ports');p=len(widths)
    for pos,port in enumerate(widths):
        required={'name','outward','profile_id','reference_plane_um','neff_real','neff_imag'}
        if isinstance(port,dict) and 'center_y_um' in port:
            _number(port['center_y_um'],-1e6,1e6,'Transverse port centre')
            required.add('center_y_um')
        _keys(port,required,'Port')
        key=_id(port['name']);_id(port['profile_id']);_number(port['reference_plane_um'],-1e6,1e6,'Local reference plane')
        if key in tables or port['outward'] not in ('-x','+x'):raise ValueError('Port names must be unique with explicit outward +/-x axes.')
        index=_vec(port['neff_real'],f,1e-6,100,'Real mode index')+1j*_vec(port['neff_imag'],f,0,100,'Passive imaginary mode index')
        tables[key]=(pos,port,index)
    matrices=np.zeros((f,p,p),dtype=np.complex128)
    real=_list(m['s_real'],f,f,'Real frequency rows');im=_list(m['s_imag'],f,f,'Imaginary frequency rows')
    for i in range(f):
        if not valid[i] and real[i] is None and im[i] is None:continue
        matrices[i]=_input_matrix(real[i],p)+1j*_input_matrix(im[i],p)
    return wavelengths,np.array(valid),tables,matrices


def _topology(data,stored):
    instances={};portmap={};modes=[];offset=0
    for row in _list(data['instances'],1,32,'Instances'):
        _keys(row,('id','model'),'Instance');name=_id(row['id']);model=_id(row['model'])
        if name in instances or model not in stored:raise ValueError('Duplicate instance or unknown compact model.')
        _,_,ports,matrices=stored[model];instances[name]=(model,offset)
        for key,(i,port,n) in ports.items():
            portmap[(name,key)]=offset+i
            modes.append((data['models'][model]['basis_id'],port,n))
        offset+=matrices.shape[1]
    if offset>64:raise ValueError('Circuit limit is 64 total port amplitudes.')
    if set(stored)!={m for m,_ in instances.values()}:raise ValueError('Remove unused models from the network.')
    used=set()
    def claim(ep):
        item=tuple(_id(x) for x in _list(ep,2,2,'Instance and port'))
        if item not in portmap or item in used:raise ValueError('Every port must be defined and connected or exposed exactly once.')
        used.add(item);return portmap[item]
    external=[];names=[]
    for e in _list(data['external_ports'],1,16,'External ports'):
        _keys(e,('name','endpoint'),'External port');label=_id(e['name'])
        if label in names:raise ValueError('External port names must be unique.')
        names.append(label);external.append(claim(e['endpoint']))
    linked=[];connections=[]
    graph={k:set() for k in instances}
    for edge in _list(data['connections'],0,32,'Connections'):
        _keys(edge,('a','b','length_um'),'Connection')
        a,b=claim(edge['a']),claim(edge['b'])
        length=_number(edge['length_um'],0,1e6,'Connector length in µm')
        basis,pa,na=modes[a];other,pb,nb=modes[b]
        if basis!=other or pa['profile_id']!=pb['profile_id'] or pa['outward']==pb['outward']:
            raise ValueError('Connected ports must have the same modal profile, gauge and opposite outward directions.')
        # The per-bin propagation constant cannot be silently chosen from differing modes.
        connections.append((na,nb,length,edge['a'][0],edge['b'][0]))
        linked.extend((a,b))
        ga,gb=edge['a'][0],edge['b'][0];graph[ga].add(gb);graph[gb].add(ga)
    if len(used)!=offset:raise ValueError('Assign every port to one connection or external position.')
    roots={e['endpoint'][0] for e in data['external_ports']};seen=set();work=list(roots)
    while work:
        first=work.pop()
        if first in seen:continue
        seen.add(first);work.extend(graph[first]-seen)
    if set(instances)!=seen:raise ValueError('An isolated internal subnetwork has no external excitation or observation.')
    return instances,linked,connections,names,external,offset


def solve_circuit(data):
    """Return the reduced external complex matrix at the original wavelengths, with per-bin qualification."""
    _keys(data,('schema','schema_version','models','instances','connections','external_ports'),'Circuit')
    _version(data,'isophotonix-circuit')
    if not isinstance(data['models'],dict) or not 1<=len(data['models'])<=16:raise ValueError('Provide 1–16 named compact models.')
    stored={_id(k):_model(m) for k,m in data['models'].items()}
    wavelengths=next(iter(stored.values()))[0]
    for w,*_ in stored.values():
        if w.shape!=wavelengths.shape or np.any(abs(w-wavelengths)>4*np.spacing(np.maximum(w,wavelengths))):
            raise ValueError('Models must use the same sampled native wavelengths; interpolation is unavailable.')
    instances,linked,edges,names,ext,n=_topology(data,stored)
    real=[];imag=[];phases=[];rows=[]
    for i,w in enumerate(wavelengths):
        row=dict(status='qualified',reason='',condition_number=None,min_singular_value=None,
                 maximum_singular_value=None,reciprocity_max_abs=None,passive=None,reciprocal=None)
        invalid=[k for k,rec in stored.items() if not rec[1][i]]
        result=None
        if invalid:
            row.update(status='masked',reason='Unqualified source model: '+', '.join(invalid))
        elif any(abs(na[i]-nb[i])>1e-6 or abs(na[i]-nb[i])*2*np.pi*length/w>1e-6
                 for na,nb,length,_,_ in edges):
            row.update(status='masked',reason='Mode-index or accumulated connector-phase mismatch exceeds 1e-6.')
        else:
            scattering=np.zeros((n,n),dtype=complex)
            for model,start in instances.values():
                block=stored[model][3][i];stop=start+block.shape[0]
                scattering[start:stop,start:stop]=block
            result=scattering[np.ix_(ext,ext)]
            if linked:
                c=np.zeros((len(linked),len(linked)),dtype=complex)
                for j,(na,nb,length,_,_) in enumerate(edges):
                    propagation=np.exp(2j*np.pi*na[i]*length/w)
                    c[2*j,2*j+1]=c[2*j+1,2*j]=propagation
                loop=c@scattering[np.ix_(linked,linked)]
                system=np.eye(len(linked))-loop
                sv=np.linalg.svd(system,compute_uv=False)
                cond=float(sv[0]/sv[-1]) if sv[-1]>max(0.,sv[0]/np.finfo(float).max) else None
                row.update(condition_number=cond,min_singular_value=float(sv[-1]))
                if cond is None or cond>CONDITION_LIMIT or sv[-1]<=RELATIVE_PIVOT_FLOOR*max(1.,sv[0]):
                    row.update(status='ill-conditioned',reason='Internal scattering feedback is singular or too close to a pole.')
                    result=None
                else:
                    rhs=c@scattering[np.ix_(linked,ext)]
                    result=result+scattering[np.ix_(ext,linked)]@np.linalg.solve(system,rhs)
        if result is None:
            real.append(None);imag.append(None);phases.append(None)
        else:
            maximum=float(np.linalg.svd(result,compute_uv=False)[0])
            reciprocity=float(np.max(abs(result-result.T)))
            row.update(maximum_singular_value=maximum,reciprocity_max_abs=reciprocity,
                       passive=maximum<=1+DIAGNOSTIC_TOLERANCE,reciprocal=reciprocity<=DIAGNOSTIC_TOLERANCE)
            real.append(result.real.tolist());imag.append(result.imag.tolist());phases.append((abs(result)>PHASE_FLOOR).tolist())
        rows.append(row)
    planes=[]
    for external in data['external_ports']:
        instance, port_name=external['endpoint']
        model,_=instances[instance]
        _,port,_=stored[model][2][port_name]
        planes.append({'name':external['name'],'instance':instance,'model':model,'port':port_name,
                       'reference_plane_um':port['reference_plane_um'],'outward':port['outward'],
                       'basis_id':data['models'][model]['basis_id'],'profile_id':port['profile_id']})
    return dict(schema='isophotonix-circuit-result',schema_version=1,wavelength_um=wavelengths.tolist(),
                external_ports=names,external_reference_planes=planes,rows=rows,valid_bin=[r['status']=='qualified' for r in rows],
                s_real=real,s_imag=imag,phase_valid=phases,phase_floor=PHASE_FLOOR,
                condition_limit=CONDITION_LIMIT,relative_pivot_floor=RELATIVE_PIVOT_FLOOR,diagnostic_tolerance=DIAGNOSTIC_TOLERANCE,
                source_models={k:m['source'] for k,m in data['models'].items()},
                matrix_order='frequency, outgoing external port, incoming external port',
                scope='Single-mode network evaluated from supplied S matrices at their physical reference planes.')
