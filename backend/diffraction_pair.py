"""Compare measured TE diffraction at identical registered material faces, without solving or resampling."""
from bisect import bisect_right
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

from .archive_io import open_artifact
from .solver_environment import native_target_matches

ABS_TOL = 1e-12
PHASE_POWER_FLOOR = .01
FOURIER_PLANES = 'Complex reflected amplitude at the front face; transmitted amplitude at the rear face.'
FOURIER_NORM = 'Unit incident electric amplitude; order power uses real(q) relative to the incident medium.'


class IncompatiblePair(ValueError):
    """The two admissible runs describe different experiments or have no common native wavelength."""


def _near(first, second):
    return math.isclose(first, second, rel_tol=0, abs_tol=ABS_TOL)


def _segments(layer, period):
    half = period / 2
    span = layer['fill'] * period
    center = layer['centre_fraction'] * period
    # Translate the two edges into the common [-P/2,+P/2) unit cell. Equal adjacent values are allowed.
    boundaries = [-half, half] + [(center + sign*span/2 + half) % period-half for sign in (-1,1)]
    return boundaries


def _index(layer, position, period):
    if layer['fill']==0:
        return layer['groove_index']
    if layer['fill']==1 or layer['ridge_index']==layer['groove_index']:
        return layer['ridge_index']
    shift = (position-layer['centre_fraction']*period+period/2) % period-period/2
    return layer['ridge_index'] if abs(shift) < layer['fill']*period/2 else layer['groove_index']


def require_same_cell(fourier, finite):
    """Compare the physical index function, including the x origin, wraparound and actual material faces."""
    for key in ('period_um','top_index','bottom_index','incidence_deg'):
        if not _near(fourier[key],finite[key]):
            raise IncompatiblePair('Periodic cells differ in '+key+'. Choose matched physical settings.')
    af, ag = fourier['layers'], finite['layers']
    depth_f = np.cumsum([0.]+[l['thickness_um'] for l in af]).tolist()
    depth_g = np.cumsum([0.]+[l['thickness_um'] for l in ag]).tolist()
    if not _near(depth_f[-1],depth_g[-1]):
        raise IncompatiblePair('The transmitted reference planes lie at different physical depths.')
    depth_edges = sorted(set(depth_f + depth_g))
    period = fourier['period_um']
    for low,high in zip(depth_edges,depth_edges[1:]):
        if high-low <= ABS_TOL:
            continue
        depth = (low+high)/2
        layer_f, layer_g = af[bisect_right(depth_f,depth)-1], ag[bisect_right(depth_g,depth)-1]
        x_edges = sorted(set(_segments(layer_f,period)+_segments(layer_g,period)))
        for left,right in zip(x_edges,x_edges[1:]):
            if right-left <= ABS_TOL:
                continue
            x = (left+right)/2
            if not _near(_index(layer_f,x,period),_index(layer_g,x,period)):
                raise IncompatiblePair(f'Dielectric profiles differ at x={x:g} µm, depth={depth:g} µm in the common periodic cell.')
    return {'period_um':period,'front_depth_um':0.,'rear_depth_um':depth_f[-1],
            'top_index':fourier['top_index'],'bottom_index':fourier['bottom_index'],'incidence_deg':fourier['incidence_deg']}


def _metadata(directory, expected):
    with open_artifact(directory/'metadata.json') as stream:
        meta = json.load(stream)
    if expected is not None and expected != meta['config']:
        raise ValueError('The acquired diffraction settings disagree with the selected job record.')
    return meta


def _read_method(directory, meta, name):
    cfg=meta['config']
    if name=='fourier':
        from .periodic_results import measured_arrays
        if (meta.get('solver')!='fourier-modal' or not native_target_matches(cfg,meta)
                or (meta.get('field_component'),meta.get('field_units'))!=('Ey','relative to unit incident Ey amplitude')
                or meta.get('reference_planes')!=FOURIER_PLANES or meta.get('normalization')!=FOURIER_NORM
                or meta.get('boundaries')!={'x':'Bloch periodic','z':'outgoing homogeneous half-spaces','y':'invariant'}):
            raise IncompatiblePair('Fourier result does not certify the same TE Ey amplitude, boundaries, incident normalization and reference planes.')
        _,arrays=measured_arrays(directory,cfg)
    else:
        from .fdfd_results import read_arrays
        arrays=read_arrays(directory,cfg,meta)
    with open_artifact(directory/'arrays.npz') as stream:
        digest=file_digest(stream,'sha256').hexdigest()
    if meta.get('array_sha256') and meta['array_sha256']!=digest:
        raise ValueError('A stored diffraction array archive changed while being compared.')
    reasons=meta.get('reasons')
    if not isinstance(reasons,list) or len(reasons)!=len(arrays['valid_bin']):
        raise ValueError('Each wavelength needs its original native mask and reason.')
    for valid,reason in zip(arrays['valid_bin'],reasons,strict=True):
        if (valid and reason is not None) or (not valid and (not isinstance(reason,str) or not reason.strip())):
            raise ValueError('The original native mask and its recorded reason disagree.')
    return arrays,{'study_type':cfg['study_type'],'actual_device':meta['actual_device'],'array_sha256':digest,
                   'checksum_in_original_metadata':bool(meta.get('array_sha256')),
                   'half_orders':cfg.get('half_orders'),'cells_per_period':cfg.get('cells_per_period')}


def _state(arrays, notes, i):
    if i is None:
        return {'status':'missing-wavelength','reason':'No native sample at this exact wavelength.'}
    if not arrays['valid_bin'][i]:
        return {'status':'masked','reason':notes[i]}
    r=float(np.sum(arrays['power_r'][i]));t=float(np.sum(arrays['power_t'][i]))
    return {'status':'resolved','R':r,'T':t,'lossless_balance_residual':abs(1-r-t)}


def _channel(a, i, index, side):
    if index is None:
        return None
    value=a[side][i,index]
    return {'power':float(a['power_'+side][i,index]),'real':float(value.real),'imag':float(value.imag)}


def _difference(one,two,status):
    result={'status':status,'fourier':one,'fdfd':two,'power_delta':None,'amplitude_delta':None,
            'magnitude_ratio':None,'phase_delta_rad':None}
    if status!='propagating' or one is None or two is None:
        return result
    a=complex(one['real'],one['imag']);b=complex(two['real'],two['imag'])
    result.update(power_delta=two['power']-one['power'],amplitude_delta={'real':(b-a).real,'imag':(b-a).imag,'abs':abs(b-a)})
    if min(one['power'],two['power'])<=PHASE_POWER_FLOOR or min(abs(a),abs(b))==0:
        result['status']='weak'
    else:
        ratio=b/a
        result.update(status='resolved',magnitude_ratio=abs(ratio),phase_delta_rad=math.atan2(ratio.imag,ratio.real))
    return result


def compare_arrays(fourier, finite, notes_f, notes_g, cell):
    fs={float(w):i for i,w in enumerate(fourier['wavelength_um'])}
    gs={float(w):i for i,w in enumerate(finite['wavelength_um'])}
    if not fs.keys() & gs.keys():
        raise IncompatiblePair('No identical native wavelengths; interpolation would change the comparison.')
    fm={int(m):k for k,m in enumerate(fourier['orders'])};gm={int(m):k for k,m in enumerate(finite['orders'])}
    tangential=cell['top_index']*math.sin(math.radians(cell['incidence_deg']))
    samples=[]
    for wave in sorted(fs.keys()|gs.keys()):
        fi,gi=fs.get(wave),gs.get(wave)
        original=_state(fourier,notes_f,fi);grid=_state(finite,notes_g,gi)
        row={'wavelength_um':wave,'fourier':original,'fdfd':grid,'orders':[]}
        statuses={original['status'],grid['status']}
        if statuses!={'resolved'}:
            row['status']='missing-wavelength' if 'missing-wavelength' in statuses else 'masked'
        else:
            row['status']='matched'
            for m in sorted(fm.keys()|gm.keys()):
                kx=tangential+m*wave/cell['period_um']
                order={'order':m}
                for side,exterior in [('r',cell['top_index']),('t',cell['bottom_index'])]:
                    one=_channel(fourier,fi,fm.get(m),side)
                    two=_channel(finite,gi,gm.get(m),side)
                    status=('missing-order' if one is None or two is None else 'grazing' if _near(abs(kx),exterior)
                            else 'evanescent' if abs(kx)>exterior else 'propagating')
                    order[side]=_difference(one,two,status)
                row['orders'].append(order)
        samples.append(row)
    return samples


def compare_saved(fourier_directory, fdfd_directory, *, fourier_config=None, fdfd_config=None):
    paths=Path(fourier_directory),Path(fdfd_directory)
    mf,mg=_metadata(paths[0],fourier_config),_metadata(paths[1],fdfd_config)
    cf,cg=mf['config'],mg['config']
    if (cf.get('study_type'),cg.get('study_type'))!=('periodic-te','periodic-fdfd'):
        raise IncompatiblePair('Choose one saved Fourier TE result and one finite-difference TE result in that order. TM uses magnetic amplitudes.')
    from .fdfd_project import FdfdStudy
    from .periodic import PeriodicTE
    PeriodicTE.model_validate(cf)
    FdfdStudy.model_validate(cg)
    cell=require_same_cell(cf,cg)
    a,source_f=_read_method(paths[0],mf,'fourier');b,source_g=_read_method(paths[1],mg,'fdfd')
    samples=compare_arrays(a,b,mf['reasons'],mg['reasons'],cell)
    return {'schema':'isophotonix-periodic-pair','schema_version':1,'field_component':'Ey','cell':cell,
            'difference':'FDFD minus Fourier','phase_power_floor':PHASE_POWER_FLOOR,'cell_match_absolute_tolerance':ABS_TOL,
            'fourier':source_f,'fdfd':source_g,'samples':samples}
