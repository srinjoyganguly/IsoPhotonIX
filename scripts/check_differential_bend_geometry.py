"""Independently check the geometry and load supports used in matched bend acquisitions on CPU."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from scripts import differential_bend as bend


def profile(u, t, start):
    """Registered scalar-loss rate in inverse micrometres, evaluated independently."""
    u, t = np.broadcast_arrays(u, t)
    radial = np.zeros_like(t)
    radial[t <= .5] = 1
    side = (.5 < t) & (t < 1.25)
    radial[side] = np.cos(np.pi*(t[side]-.5)/1.5)**2
    d = u-start
    longitudinal = np.zeros_like(d)
    ramp = (d > 0) & (d <= 1)
    longitudinal[ramp] = d[ramp]**3
    release = (d > 1) & (d < 1.5)
    longitudinal[release] = np.cos(np.pi*(d[release]-1))**2
    return 9*radial*longitudinal


def rectangle(x, y, dx, x0, x1, y0, y1):
    """Cells with positive area of intersection with the physical solid."""
    return (x+dx/2 > x0+1e-10) & (x-dx/2 < x1-1e-10) & (y+dx/2 > y0+1e-10) & (y-dx/2 < y1-1e-10)


def check(vendor, mesh, angle, fixture, placement):
    cfg = bend.configuration(vendor, mesh, angle, fixture, placement)
    g = cfg['geometry']; R, w = g['radius_um'], g['width_um']
    dx = 1/mesh; sg = 1 if angle == 90 else -1
    start, end = g['terminal_start_um'], g['terminal_end_um']
    x0,y0,_ = g['origin_um']; shape = np.array(g['shape'])
    xv,yv = x0+np.arange(shape[0])*dx, y0+np.arange(shape[1])*dx
    x,y = xv[:,None],yv[None,:]
    if fixture in ('arc','isolation'):
        rates = [profile(-sg*x,abs(y+R),start),profile(sg*y,abs(x-R),start)]
    else:
        u,t = (x,abs(y+R)) if fixture=='x' else (y,abs(x-R))
        rates = [profile(-u,t,start),profile(u,t,start)]
    dt = .99*dx/math.sqrt(3)
    measured = bend.terminal_decay(g,dt)[:,:,0]
    residual = float(np.max(abs(measured-np.exp(-dt*(rates[0]+rates[1])))))
    assert residual < 4e-8 and 0 < measured.min() <= measured.max() <= 1
    masks = [rate>1e-10 for rate in rates]; pml = round(.75*mesh); margins=[]
    for mon in cfg['ports']:
        index, size = np.array(mon['start']),np.array(mon['size'])
        locations = [index]
        if mon['name']=='in_left':
            src=index.copy(); src[mon['axis']]-=sg*round(.5*mesh); locations.append(src)
        for location in locations:
            lower,upper=location-1,location+size+1
            margin=np.minimum(lower-pml,shape-pml-upper)
            margins.append(float(min(margin[1-mon['axis']],margin[2]))*dx)
            assert not (masks[0]|masks[1])[lower[0]:upper[0],lower[1]:upper[1]].any()
    assert min(margins)>=.45-1e-9
    row={'case':f'{vendor}-{mesh}-{angle}-{fixture}-{placement}',
         'minimum_transverse_halo_clearance_um':round(min(margins),8),'sponge_overlap_xy_cells':int(np.sum(masks[0]&masks[1]))}
    if fixture=='arc':
        lead_x=rectangle(x,y,dx,min(-sg*end,0),max(-sg*end,0),-R-w/2,-R+w/2)
        lead_y=rectangle(x,y,dx,R-w/2,R+w/2,min(sg*end,0),max(sg*end,0))
        cross_x=masks[0]&lead_y; cross_y=masks[1]&lead_x
        other_max=max(float(np.max(rates[0][cross_x],initial=0)),float(np.max(rates[1][cross_y],initial=0)))
        before=(cross_x & (sg*y<start-dx/2)) | (cross_y & (-sg*x<start-dx/2))
        assert not before.any() and not (lead_x & lead_y).any()
        row['cross_sponge_other_core_xy_cells']=[int(cross_x.sum()),int(cross_y.sum())]
        row['cross_sponge_peak_rate_per_um']=round(other_max,7)
        annulus=np.abs(np.hypot(x,y)-R)<=w/2+dx/math.sqrt(2)
        quadrant=(x>=-dx/2)&(y<=dx/2) if sg==1 else (x<=dx/2)|(y>=-dx/2)
        assert not ((masks[0]|masks[1]) & annulus & quadrant).any()
        expected=math.radians(angle)*R*w+2*end*w
    else:
        expected=2*end*w if fixture in ('x','y') else None
    if expected is not None:
        errors=[]
        for ox,oy in ((0,0),(.5,0),(0,.5)):
            fraction,*_=bend.planar(xv+ox*dx,yv+oy*dx,dx,g)
            errors.append(abs(float(fraction.sum()*dx**2)-expected))
        row['within_area_check_2e_8_um2'] = max(errors)<2e-8
        row['max_area_residual_um2']=float(f'{max(errors):.3g}')
    return row,residual



def mirrored_transitions(vendor, mesh):
    """Extract actual float32 rows from full native tensors one angle at a time."""
    first={}; maxima={'diagonal':0.,'off_diagonal':0.}; samples=0
    for angle in (90,270):
        g=bend.configuration(vendor,mesh,angle,'arc','nominal')['geometry']
        origin=np.array(g['origin_um']); dims=g['shape']; R=g['radius_um']
        # Only the span >=1.50 um away varies with load placement; this test covers ±0.50 um.
        tensor=bend.inverse_material(g,'bend')
        for axis,center in [(0,(0.,-R,0.)),(1,(R,0.,0.))]:
            for entry in (0,1,3,4,8):
                row,col=divmod(entry,3)
                offset=.5*(np.arange(3)==row)
                axes=[o+(np.arange(n)+shift)/mesh for o,n,shift in zip(origin,dims,offset)]
                indices=[np.flatnonzero(abs(points-u)<=.5+1e-11) for points,u in zip(axes,center)]
                if angle==270:
                    # Reflect the physical sample location, retaining its native Yee component.
                    reflected=np.rint(-2*origin[axis]*mesh - indices[axis]-2*offset[axis]).astype(int)
                    assert np.max(abs(axes[axis][reflected]+axes[axis][indices[axis]]))<1e-12
                    indices[axis]=reflected
                patch=tensor[entry][np.ix_(*indices)].copy()
                key=(axis,entry)
                if angle==90:
                    first[key]=patch
                else:
                    sign=(-1 if row==axis else 1)*(-1 if col==axis else 1)
                    difference=float(np.max(abs(first[key]-sign*patch)))
                    label='diagonal' if row==col else 'off_diagonal'
                    maxima[label]=max(maxima[label],difference)
                    samples+=patch.size
        del tensor
    return {'vendor':vendor,'mesh':mesh,'scalars_compared':samples,
            'max_abs_delta_inverse_epsilon_r':maxima,
            'within_1e_6_inverse_epsilon_r':max(maxima.values())<=1e-6}

def audit():
    grid=itertools.product(bend.VENDORS,(20,24),(90,270),('x','y','arc','isolation'),('nominal','moved'))
    rows=[]; maximum=0.
    for case in grid:
        row,residual=check(*case); maximum=max(maximum,residual); rows.append(row)
    root=Path(__file__).resolve().parents[1]
    sources=[bend.PROTOCOL,bend.LOAD_PROTOCOL,bend.APERTURE_PROTOCOL,'scripts/differential_bend.py','scripts/isolated_ring_bend_material.py']
    return {'schema':'isophotonix-differential-bend-geometry-audit-v1',
        'method':'CPU double-precision coordinates and independent separable cosine-squared loss profiles. Compare the actual float32 split multiplier at the native dt. Each modal window and shifted source includes a one-cell halo. Count cells with positive physical core intersection and numerical loss rate >1e-10/um. Compare finite silicon area at three XY electric sampling offsets to R*w*angle+2*lead_length*w.',
        'sha256_inputs':{s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in sources},
        'mirror_method':'At each physical tangency compare the actual full float32 inverse-permittivity rows of the 90 and 270 degree devices, within ±0.50 um in x,y,z. Reflect native integer indices about x=0 at input and y=0 at output including the half-step offset for the Yee row. For R=diag(±1,±1,1) compare R eps_inverse R.T, which changes sign of off-diagonal xy/yx. The two loads start beyond this neighbourhood.',
        'mirrored_transitions':[mirrored_transitions(v,m) for v,m in itertools.product(bend.VENDORS,(20,24))],
        'cases':rows,'case_count':len(rows),'max_native_multiplier_residual':maximum,
        'transport':'For either signed tangent pair, laboratory +Ey becomes -Ex under +90 or -270 degrees. Identical orientation signs cancel in t270/t90. Absolute branch still requires an independent phase-index anchor.',
        'root_spacing_at_1550nm':{v:1.55/(math.pi*p[0]) for v,p in bend.VENDORS.items()},
        'limitation':'For the Ansys 270-degree fixture each sponge can attenuate the other guide within its own terminal. The arc, pre-terminal guide, source and monitor halos are clear. No-arc and moved-load controls remain essential. Geometry alone does not qualify a measured transfer.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path)
    args=parser.parse_args(); encoded=json.dumps(audit(),indent=2,allow_nan=False)+'\n'
    if args.output: args.output.write_text(encoded)
    else: print(encoded,end='')
