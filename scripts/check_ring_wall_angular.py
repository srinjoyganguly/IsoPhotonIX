"""Angular Fourier content of the actual grid geometry and its reciprocal TE operator."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy import sparse

from scripts import calibrate_loaded_ring3d as ring
from scripts.check_loaded_ring_x_registration import sha
from scripts.loaded_ring_x_registration import ROOT, configuration, digest, key
from scripts.reciprocal_ring_wall import OFFSETS, reciprocal_links
from scripts.ring_wall_tensor import wall_inverse

ORDERS=(23,24,25)
WIDTHS=(.14,.28)
ROLES=('zero','plus-half','minus-half')
PROTOCOL=ROOT/'docs/verification/ring-wall-angular-protocol.json'
NATIVE=ROOT/'docs/verification/loaded-ring-x-registration.json'
CERT=ROOT/'docs/verification/loaded-ring-x-registration-geometry.json'


def complex_pair(v):
    return [float(v.real),float(v.imag)]


def scalar_values(fraction,x,y,h,radius,sigma,n):
    """Midpoint quadrature inside each square with nonzero material contrast."""
    rows,cols=np.nonzero(fraction)
    offsets=((np.arange(n)+.5)/n-.5)*h
    accum=np.zeros(len(ORDERS),complex);mass=0.
    for start in range(0,len(rows),128):
        ix,iy=rows[start:start+128],cols[start:start+128]
        xx=x[ix,None,None]+offsets[None,:,None]
        yy=y[iy,None,None]+offsets[None,None,:]
        r=np.hypot(xx,yy);theta=np.arctan2(yy,xx)
        w=fraction[ix,iy,None,None]*np.exp(-((r-radius)/sigma)**2)
        mass+=w.sum()
        for j,m in enumerate(ORDERS):accum[j]+=np.sum(w*np.exp(2j*m*theta))
    return accum/mass


def assemble(diag_x,diag_y,links):
    """Real symmetric sparse operator over two disjoint sets of horizontal edges."""
    nx,ny=diag_x.shape;n=nx*ny;xp,yp=np.indices((nx,ny))
    rows=[np.arange(2*n)];cols=[rows[0]];data=[np.r_[diag_x.ravel(),diag_y.ravel()]]
    for entry,(sx,sy) in zip(links,OFFSETS):
        keep=(entry!=0)&(xp+sx>=0)&(xp+sx<nx)&(yp+sy>=0)&(yp+sy<ny)
        i=xp[keep]*ny+yp[keep];j=n+(xp[keep]+sx)*ny+yp[keep]+sy
        rows.extend([i,j]);cols.extend([j,i]);data.extend([entry[keep],entry[keep]])
    return sparse.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(2*n,2*n))


def proxy(diag_x,diag_y,links,operator,x,y,h,radius,sigma,m):
    """Bilinear matrix element and independent Hermitian scale on native Yee edges."""
    fields=[]
    for component in (0,1):
        xx=x[:,None]+(.5*h if component==0 else 0)
        yy=y[None,:]+(.5*h if component==1 else 0)
        r=np.hypot(xx,yy);theta=np.arctan2(yy,xx)
        polar=np.cos(theta) if component==0 else np.sin(theta)
        fields.append(polar*np.exp(-.5*((r-radius)/sigma)**2+1j*m*theta))
    fx,fy=fields
    cross=np.sum(diag_x*fx**2+diag_y*fy**2)
    norm=np.sum(diag_x*abs(fx)**2+diag_y*abs(fy)**2)
    for coeff,(sx,sy) in zip(links,OFFSETS):
        other=np.roll(fy,(-sx,-sy),axis=(0,1))
        cross+=2*np.sum(coeff*fx*other)
        norm+=2*np.sum(coeff*(fx.conj()*other).real)
    fields=np.r_[fx.ravel(),fy.ravel()]
    applied=operator@fields
    independent_cross=fields@applied;independent_norm=np.vdot(fields,applied)
    residual=max(abs(independent_cross-cross),abs(independent_norm-norm))/abs(norm)
    return cross/abs(norm),residual,float(norm)


def reduced_material(g,reference,expected_tensor,expected_links=None):
    inverse=wall_inverse(g,reference,ring.disk_fractions,ring.lateral_fraction,ring.permittivity)
    if sha(inverse)!=expected_tensor:raise ValueError('Wall tensor differs from the acquired model.')
    links,_=reciprocal_links(inverse,1/g['silicon_index']**2,1/min(g['substrate_index'],g['top_index'])**2)
    link_hash=sha(links)
    if expected_links and link_hash!=expected_links:raise ValueError('Native reciprocal edges differ from the independent certificate.')
    mid=g['shape'][2]//2;h=1/g['resolution'];z=(np.arange(g['shape'][2])-g['shape'][2]/2)*h
    if abs(z[mid]+.5*h)+.5*h>g['height_um']/2:raise ValueError('Central Ez layer crosses a slab interface.')
    weight=np.exp(-(z/.09)**2)
    # Apply the separable vertical trial weighting on the staggered components at their actual z.
    reduce_z=lambda a:np.einsum('...z,z->...',a,weight,optimize=False,dtype=np.float64)
    return dict(epsilon_z=1/inverse[8,:,:,mid].astype(float),dx=reduce_z(inverse[0]),dy=reduce_z(inverse[4]),
                links=reduce_z(links),tensor_sha256=expected_tensor,links_sha256=link_hash)


def measure_mesh(mesh,certificate,native):
    g=configuration(mesh,'zero')['geometry'];h=1/mesh;radius=g['radius_um'];width=g['width_um'];nx,ny,_=g['shape']
    reference=reduced_material(g,True,certificate['archived_reference_material_sha256'])
    expected_area=np.pi*((radius+width/2)**2-(radius-width/2)**2)
    rows={}
    for role in ROLES:
        cfg=configuration(mesh,role)['geometry'];case=key(mesh,role);start=time.perf_counter()
        cert=certificate['cases'][role];tensor=native['native_acquisitions'][case]['material_sha256']
        if cert['material_sha256']!=tensor:raise ValueError('Acquired and registered wall identities differ.')
        current=reduced_material(cfg,False,tensor,cert['reciprocal_links_sha256'])
        fraction=(current['epsilon_z']-reference['epsilon_z'])/(g['silicon_index']**2-g['top_index']**2)
        x=(np.arange(nx)-nx/2-cfg['ring_x_shift_cells'])*h;y=(np.arange(ny)-ny/2)*h
        dx=current['dx']-reference['dx'];dy=current['dy']-reference['dy'];links=current['links']-reference['links']
        operator=assemble(dx,dy,links);values={}
        for sigma in WIDTHS:
            quadratures=np.stack([scalar_values(fraction,x,y,h,radius,sigma,n) for n in (4,8,16)])
            for j,m in enumerate(ORDERS):
                v,residual,scale=proxy(dx,dy,links,operator,x,y,h,radius,sigma,m)
                delta=abs(quadratures[-1,j]-quadratures[-2,j])
                values[f'm{m}-sigma{sigma}']={
                    'scalar_q4_q8_q16':[complex_pair(a) for a in quadratures[:,j]],'scalar_abs':abs(quadratures[-1,j]),
                    'operator':complex_pair(v),'operator_abs':abs(v),'sparse_operator_relative_error':residual,
                    'hermitian_contrast_scale':scale,'absolute_q8_q16_change':delta,
                    'quadrature_pass':bool(delta<=2e-6 and (abs(quadratures[-1,j])<=1e-4 or delta<=.02*abs(quadratures[-1,j]))),
                    'operator_control_pass':bool(residual<=1e-11),
                    'square_symmetry_pass':bool(max(abs(v),abs(quadratures[-1,j]))<=1e-8) if role=='zero' and m in (23,25) else None}
        area=float(fraction.sum()*h*h);area_error=abs(area-expected_area)/expected_area
        budget=native['cases'][case]['commercial_fixed_profile_check']['central_peak_power_budget']['same_frequency_at_native_sampled_peak']
        rows[role]=dict(physical_center_x_um=cfg['ring_x_shift_cells']*h,source_sha256=tensor,link_sha256=current['links_sha256'],
            fraction_range=[float(fraction.min()),float(fraction.max())],area_um2=area,area_relative_error=area_error,
            area_pass=bool(area_error<=1e-6 and fraction.min()>=-2e-6 and fraction.max()<=1+2e-6),moments=values,
            measured_power_wavelength_nm=budget['wavelength_um']*1000,
            measured_reflection=budget['native']['reflection'],measured_add=budget['native']['add_side'],
            measured_opposition_power=budget['native']['reflection']+budget['native']['add_side'],wall_s=time.perf_counter()-start)
    integer=[]
    for tag,a in rows['plus-half']['moments'].items():
        b=rows['minus-half']['moments'][tag]
        integer.extend([np.max(abs(np.asarray(a[k])-np.asarray(b[k]))) for k in ('scalar_q4_q8_q16','operator')])
    return dict(reference_sha256=reference['tensor_sha256'],reference_link_sha256=reference['links_sha256'],
        circular_area_um2=expected_area,max_integer_control_difference=float(max(integer)),cases=rows)


def summarize(rows,null):
    checks={};ratios={}
    for mesh,r in rows.items():
        cases=r['cases'];mesh_gate=r['max_integer_control_difference']<=1e-10
        for case in cases.values():
            mesh_gate &= case['area_pass'] and all(a['operator_control_pass'] and a['quadrature_pass'] and a['square_symmetry_pass'] is not False for a in case['moments'].values())
        checks[mesh]=bool(mesh_gate)
        for sigma in WIDTHS:
            tag=f'm24-sigma{sigma}';a,b=[cases[p]['moments'][tag] for p in ('zero','plus-half')]
            values={k:b[k]/a[k] for k in ('scalar_abs','operator_abs')}
            floor=max(1e-8,100*max(null,r['max_integer_control_difference']))
            ratios[f'r{mesh}-sigma{sigma}']={**values,'squared_ratios':{k:v**2 for k,v in values.items()},
                'measured_opposing_power_ratio':cases['plus-half']['measured_opposition_power']/cases['zero']['measured_opposition_power'],
                'floor':floor,'resolved':bool(min(x[k] for x in (a,b) for k in values)>floor),
                'ordering_pass':bool(all(v>1.10 if mesh=='20' else v<.90 for v in values.values()))}
    support=all(checks.values()) and null<=1e-12 and all(a['ordering_pass'] and a['resolved'] for a in ratios.values())
    return dict(numerical_checks_by_mesh=checks,ratios=ratios,both_observables_support_ordering=bool(support))


def run(output):
    start=time.perf_counter()
    native=json.loads(NATIVE.read_bytes());cert=json.loads(CERT.read_bytes())
    rows={str(row['mesh']):measure_mesh(row['mesh'],row,native) for row in cert['rows']}
    angles=2*np.pi*(np.arange(4096)+.5)/4096
    null=max(abs(np.mean(np.exp(2j*m*angles))) for m in ORDERS)
    result=dict(protocol_sha256=digest(PROTOCOL),numerical_source_sha256=digest(__file__),native_receipt_sha256=digest(NATIVE),
        independent_geometry_sha256=digest(CERT),analytic_circle_angular_null=null,meshes=rows,conclusions=summarize(rows,null),
        computational_target='single-thread CPU, no Maxwell evolution',blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
        elapsed_wall_s=time.perf_counter()-start,process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(result['conclusions'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
