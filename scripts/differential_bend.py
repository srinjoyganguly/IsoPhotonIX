"""Measure matched 90-degree and complementary 270-degree bend and straight fixtures on CUDA."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.isolated_ring_bend_material import _disk_rectangle
from scripts.ring_wall_tensor import in_plane_inverse

PROTOCOL = 'docs/verification/differential-bend-protocol.json'
APERTURE_PROTOCOL='docs/verification/differential-bend-aperture-protocol.json'
LOAD_PROTOCOL='docs/verification/differential-bend-termination-protocol.json'
BASIS = [1.50,1.525,1.5483870967741937,1.55,1.575,1.60]
WAVES = np.unique(np.r_[np.linspace(1.5,1.6,201), BASIS[2]])
VENDORS = {'lumerical': (3.1,.4,.18,1.), 'tidy3d': (5.,.43,.22,1.44)}


def interval_fraction(nodes, dx, lo, hi):
    return np.clip((np.minimum(nodes+dx/2,hi)-np.maximum(nodes-dx/2,lo))/dx,0.,1.)


def planar(xs, ys, dx, g):
    """Exact intersection of the finite arms and selected annulus sectors per sample."""
    R = g['radius_um']
    w, stop = g['width_um'], g['terminal_end_um']
    sign = g['sign']
    x,y = xs[:,None],ys[None,:]
    shape = (len(xs),len(ys))
    strip_x = interval_fraction(x,dx,R-w/2,R+w/2)
    strip_y = interval_fraction(y,dx,-R-w/2,-R+w/2)
    if g['fixture'] == 'x':
        fill = interval_fraction(x,dx,-stop,stop)*strip_y
        return fill,np.zeros(shape),np.ones(shape)
    if g['fixture'] == 'y':
        fill = strip_x*interval_fraction(y,dx,-stop,stop)
        return fill,np.ones(shape),np.zeros(shape)
    if g['fixture']=='isolation':
        beam=interval_fraction(x,dx,-stop,np.inf) if sign==1 else interval_fraction(x,dx,-np.inf,stop)
        horizontal=strip_y*beam
        vertical=strip_x*interval_fraction(y,dx,min(sign*stop,0),max(sign*stop,0))
        return horizontal+vertical,np.asarray(vertical>0,dtype=float),np.asarray(horizontal>0,dtype=float)
    if g['fixture'] != 'arc':
        raise ValueError('Unknown fixture.')
    x0,x1,y0,y1=x-dx/2,x+dx/2,y-dx/2,y+dx/2
    def annulus(a,b,c,d):
        return (_disk_rectangle(a,b,c,d,R+w/2)-_disk_rectangle(a,b,c,d,R-w/2))/dx**2
    q=annulus(np.maximum(0,x0),np.maximum(0,x1),np.minimum(0,y0),np.minimum(0,y1))
    arc=q if sign==1 else annulus(x0,x1,y0,y1)-q
    arc=np.clip(arc,0,1)
    arc[arc<1e-10]=0
    arc[arc>1-1e-10]=1
    horizontal=strip_y*interval_fraction(x,dx,min(-sign*stop,0),max(-sign*stop,0))
    vertical=strip_x*interval_fraction(y,dx,min(sign*stop,0),max(sign*stop,0))
    fill=arc+horizontal+vertical
    if np.max(fill)>1+1e-8 or np.any((horizontal>1e-9)&(vertical>1e-9)):
        raise ValueError('Tangent leads cross or double-count the arc.')
    radial=np.hypot(x,y)
    # In quadrants near a seam the circular normal limits to the normal of its arm.
    nx=np.divide(x,radial,out=np.zeros(shape),where=radial>0)
    ny=np.divide(y,radial,out=np.zeros(shape),where=radial>0)
    arc_only=(arc>0) & (arc<1)
    return np.clip(fill,0,1),np.where(arc_only,nx,vertical>0),np.where(arc_only,ny,horizontal>0)


def inverse_material(g, role):
    mesh=g['resolution']
    dx=1/mesh
    shape=tuple(g['shape'])
    axes=[o+np.arange(n)*dx for o,n in zip(g['origin_um'],shape)]
    inv=np.zeros((9,*shape),np.float32)
    half=g['height_um']/2
    si,sub,top=(g[k]**2 for k in ('silicon_index','substrate_index','top_index'))
    for c in range(3):
        x,y,z=[v+(.5*dx if i==c else 0.) for i,v in enumerate(axes)]
        fill,nx,ny=planar(x,y,dx,g)
        slab=interval_fraction(z,dx,-half,half)
        below=np.clip((-half-z+dx/2)/dx,0.,1.)
        for k,(depth,oxide) in enumerate(zip(slab,below)):
            if c==2:
                inside=1/(oxide/sub+depth/si+(1-oxide-depth)/top)
                outside=1/(oxide/sub+(1-oxide)/top)
                inv[8,:,:,k]=1/(fill*inside+(1-fill)*outside)
            else:
                xx,xy,yy=in_plane_inverse(fill,nx,ny,depth,oxide,si,sub,top)
                if c==0: inv[0,:,:,k],inv[1,:,:,k]=xx,xy
                else: inv[3,:,:,k],inv[4,:,:,k]=xy,yy
    return inv


def terminal_blocks(g):
    mesh=g['resolution'];R=g['radius_um'];sign=g['sign']
    start,end=g['terminal_start_um'],g['terminal_end_um']
    blocks=[]
    if g['fixture'] in ('arc','isolation'):
        terminals=[(0,-sign,-R),(1,sign,R)]
    else:
        axis=int(g['fixture']=='y')
        terminals=[(axis,s,R if axis else -R) for s in (-1,1)]
    for axis,s,c in terminals:
        lo,hi=sorted((s*start,s*end))
        bounds=[(lo,hi),(c-1.25,c+1.25)] if axis==0 else [(c-1.25,c+1.25),(lo,hi)]
        bounds.append((g['origin_um'][2],g['origin_um'][2]+g['shape'][2]/mesh))
        i0=[round((lo-o)*mesh) for (lo,_),o in zip(bounds,g['origin_um'])]
        counts=[round((hi-lo)*mesh) for lo,hi in bounds]
        if any(a<0 or a+n>m for a,n,m in zip(i0,counts,g['shape'])):
            raise ValueError('Local CPML lies outside the physical volume.')
        blocks.append(dict(axis=axis,direction='+' if s==1 else '-',start=i0,size=counts))
    return blocks


def terminal_boundaries(fdtdx,g):
    objects=[];constraints=[]
    for i,b in enumerate(g['terminal_blocks']):
        obj=fdtdx.PerfectlyMatchedLayer(name=f'terminal-{i}',axis=b['axis'],direction=b['direction'],
                                        partial_grid_shape=tuple(b['size']))
        objects.append(obj)
        constraints.append(obj.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=tuple(b['start'])))
    return objects,constraints


def terminal_decay(g, dt_um_c):
    """Passive matched E/H split step on the local terminal supports, rates in inverse micrometres."""
    x,y=[o+np.arange(n)/g['resolution'] for o,n in zip(g['origin_um'][:2],g['shape'][:2])]
    x,y=x[:,None],y[None,:]
    R=g['radius_um'];sign=g['sign']
    if g['fixture'] in ('arc','isolation'):
        terminals=[(x,y,-sign,-R),(y,x,sign,R)]
    else:
        u,t,c=(x,y,-R) if g['fixture']=='x' else (y,x,R)
        terminals=[(u,t,sign,c) for sign in (-1,1)]
    rate=np.zeros((len(x),y.shape[1]))
    for u,t,sign,c in terminals:
        s=sign*u-g['terminal_start_um']
        transverse=np.clip((abs(t-c)-.5)/.75,0,1)
        aperture=.5*(1+np.cos(np.pi*transverse))
        release=np.clip((s-1.)/.5,0,1)
        rate+=9*np.clip(s,0,1)**3*.5*(1+np.cos(np.pi*release))*aperture
    return np.exp(-dt_um_c*rate).astype(np.float32)[:,:,None]


def configuration(vendor,mesh,angle,fixture,placement,duration_scale=1,method='matched-loss'):
    if (vendor not in VENDORS or mesh not in (20,24) or angle not in (90,270)
            or fixture not in ('x','y','arc','isolation') or placement not in ('nominal','moved')
            or duration_scale not in (1,2) or method not in ('cpml','matched-loss')):
        raise ValueError('Outside the preregistered acquisition grid.')
    R,w,h,top=VENDORS[vendor]
    sign=1 if angle==90 else -1
    start=1.5 if placement=='nominal' else 1.75
    padding=1.75 if method=='cpml' else 2.25
    extent=math.ceil((R+padding)*4)/4
    z_half=1.75 if method=='cpml' else 2.25
    low=[-extent,-extent,-z_half]
    lengths=[2*extent,2*extent,2*z_half]
    if fixture in ('x','y'):
        axis=int(fixture=='y')
        low[axis]=-3.75;lengths[axis]=7.5
        center=R if axis else -R
        if method=='cpml':
            low[1-axis]=math.floor((center-2.0)*4)/4;lengths[1-axis]=4.25
        else:
            low[1-axis]=math.floor((center-padding)*4)/4
            lengths[1-axis]=math.ceil((center+padding)*4)/4-low[1-axis]
    g=dict(vendor=vendor,resolution=mesh,radius_um=R,width_um=w,height_um=h,origin_um=low,
           shape=[round(a*mesh) for a in lengths],silicon_index=3.48,substrate_index=1.44,top_index=top,
           terminal_start_um=start,terminal_end_um=start+1.,pml_um=.75,aperture_um=2.,sign=sign,
           fixture=fixture,angle_deg=angle,terminal_placement=placement,termination=method)
    g['terminal_blocks']=terminal_blocks(g)
    if fixture in ('arc','isolation'):
        specs=[('in_left',0,-.75*sign,-R),('out',1,.75*sign,R)]
    else:
        axis=int(fixture=='y')
        specs=[(name,axis,u*sign,R if axis else -R) for name,u in zip(('in_left','middle','out'),(-.75,.25,1.25))]
    ports=[]
    for name,axis,u,t in specs:
        target=[u,t,0.] if axis==0 else [t,u,0.]
        size=[2*mesh]*3;size[axis]=1
        indices=[round((a-lo)*mesh)-n//2 for a,lo,n in zip(target,low,size)]
        actual=[lo+(a+n//2)/mesh for lo,a,n in zip(low,indices,size)]
        if abs(actual[axis]-target[axis])>1e-11:
            raise ValueError('Unmatched longitudinal plane.')
        ports.append(dict(name=name,axis=axis,inward_sign=sign,target_um=target,native_um=actual,start=indices,size=size))
    duration=125 if fixture!='arc' else (220 if vendor=='lumerical' else 280)
    return dict(study='differential-bend',whole_field_diagnostic=True,geometry=g,ports=ports,launch='in',
                role='bend' if fixture=='arc' else 'bus-reference',duration_um_c=duration*duration_scale,
                basis_um=BASIS,wavelength_um=WAVES.tolist())


def name(vendor,mesh,angle,fixture,placement,scale=1):
    return f'{vendor}-r{mesh}-{angle}-{fixture}-{placement}-t{scale}'


def run_case(vendor,mesh,angle,fixture,placement,scale,output,method='matched-loss'):
    from scripts.curved_ring_coupler import acquire_config
    config=configuration(vendor,mesh,angle,fixture,placement,scale,method)
    return acquire_config(config,name(vendor,mesh,angle,fixture,placement,scale)+'-'+method,output,inverse_material,
                          ('scripts/differential_bend.py',PROTOCOL,LOAD_PROTOCOL,APERTURE_PROTOCOL),
                          terminal_boundaries if method=='cpml' else None,
                          terminal_decay if method=='matched-loss' else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vendor',choices=VENDORS,required=True);p.add_argument('--mesh',type=int,choices=(20,24),required=True)
    p.add_argument('--angle',type=int,choices=(90,270),required=True);p.add_argument('--fixture',choices=('x','y','arc','isolation'),required=True)
    p.add_argument('--placement',choices=('nominal','moved'),required=True);p.add_argument('--duration-scale',type=int,choices=(1,2),default=1)
    p.add_argument('--method',choices=('cpml','matched-loss'),default='matched-loss')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run_case(a.vendor,a.mesh,a.angle,a.fixture,a.placement,a.duration_scale,a.output,a.method)
    print(json.dumps({'device':r['device'],'performance':r['performance'],'wall_s':r['wall_s']}))
