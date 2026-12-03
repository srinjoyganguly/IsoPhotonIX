"""Physical rectangular sections shared by controller and native vector worker."""
import math


def vector_spec(cfg):
    g=cfg['geometry'];domain=g['domain'];ids=cfg['section_object_ids'];objects={o['id']:o for o in g['objects']}
    if g['mode']!='draft-3d' or g.get('connections') or set(ids)!=set(objects) or len(ids)!=len(objects):
        raise ValueError('Bind every solid once, in propagation order, in a finite-height strip scene.')
    r=cfg['resolution'];ny,nz=[math.ceil(domain[q]*r-1e-10) for q in 'yz'];pml=cfg['pml_um']
    if not (12<=ny<=300 and 12<=nz<=300 and ny*nz<=24000):
        raise ValueError('Use 12–300 transverse cells per axis and at most 24000 cells per section.')
    if pml and not 3*max(domain['y']/ny,domain['z']/nz)<=pml<min(domain['y'],domain['z'])/2:
        raise ValueError('Resolve the open-boundary layer with at least three grid cells.')
    mats={m['id']:m for m in g.get('materials',[])};sections=[]
    for key in ids:
        obj=objects[key];size=obj['size'];pos=obj['position']
        if cfg.get("mirror_sector") is not None and any(abs(pos[q])>1e-12 for q in "yz"):
            raise ValueError("A transverse mirror sector requires a core centered in both y and z.")
        if obj['kind']!='box' or abs(obj['rotation_deg'])>1e-9:
            raise ValueError('Each uniform section must be an axis-aligned box.')
        if any(abs(pos[q])+size[q]/2>domain[q]/2-pml+1e-9 for q in 'yz'):
            raise ValueError('The finite core must fit between transverse absorbing layers.')
        if min(size[q]/(domain[q]/n) for q,n in [('y',ny),('z',nz)])<3:
            raise ValueError('Resolve each finite core dimension with at least three cells.')
        index=[obj['refractive_index'],0.]
        if obj.get('material_id'):
            mat=mats[obj['material_id']]
            if mat['model']!='constant-nk':raise ValueError('Vector sections currently support passive isotropic constant n,k.')
            index=[mat['n'],mat['k']]
        lower,upper=pos['x']-size['x']/2,pos['x']+size['x']/2
        if lower< -domain['x']/2-1e-8 or upper>domain['x']/2+1e-8 or (sections and abs(lower-sections[-1]['x1'])>1e-8):
            raise ValueError('Keep ordered section faces touching and inside the longitudinal domain.')
        sections.append(dict(id=key,x0=lower,x1=upper,length_um=size['x'],size_um=[size['y'],size['z']],center_um=[pos['y'],pos['z']],index=index))
    aux=cfg.get('auxiliary_mode_count',0);k=cfg['mode_count']+aux;nw=len(cfg['wavelength_um'])
    if aux and (pml or cfg['background_k']!=0 or any(s['index'][1] for s in sections)):
        raise ValueError('Extra closed-guide channels require a lossless periodic transverse window.')
    if k>64 or ny*nz*k>(700_000 if aux else 400_000) or ny*nz*k*len(sections)>1_800_000 or ny*nz*k*len(sections)*nw>8_000_000:
        raise ValueError('Reduce the number of sections, wavelengths, modes or transverse cells to fit the local solver budget.')
    return dict(sections=sections,span_um=[domain['y'],domain['z']],grid=[ny,nz],background_index=[cfg['background_index'],cfg['background_k']])
