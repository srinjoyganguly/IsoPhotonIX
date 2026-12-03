"""Physical rectilinear mesh and exact silicon-volume integrals for the finite straight fiber coupler."""
from pathlib import Path
import argparse
import json
import numpy as np

from scripts.calibrate_finite_grating import settings
from scripts.measure_rectilinear_tooth import footprints, fraction


def registered_edges(regions, grading=.12):
    """Meet each material/monitor edge and control the transition to a coarser region."""
    regions=[(lo,hi,min(cap,hi-lo)) for lo,hi,cap in regions]
    edges=[]
    left=regions[0][0]
    for j,(lo,hi,max_step) in enumerate(regions):
        if abs(lo-left)>1e-12 or hi<=lo or max_step<=0:
            raise ValueError('Metric regions must occupy increasing contiguous intervals.')
        first=min(max_step,regions[max(j-1,0)][2])
        last=min(max_step,regions[min(j+1,len(regions)-1)][2])
        samples=np.linspace(lo,hi,max(33,int(np.ceil((hi-lo)*32/min(first,last)))+1))
        size=np.minimum(max_step,np.minimum(first+grading*(samples-lo),last+grading*(hi-samples)))
        cumulative=np.r_[0,np.cumsum(np.diff(samples)*(.5/size[:-1]+.5/size[1:]))]
        count=max(1,int(np.ceil(cumulative[-1]-1e-9)))
        edges.extend(np.interp(np.linspace(0,cumulative[-1],count,endpoint=False),cumulative,samples))
        left=hi
    return np.r_[edges,regions[-1][1]]


def mesh(nm, layout='tidy3d'):
    if nm not in (10,20,40):
        raise ValueError('Use 10 or 20 nm tooth interfaces, or the reduced 40 nm admission baseline.')
    m=settings(layout,12)
    p=nm/1000.
    exterior=min(.11,.060+1.1*p)
    lateral=min(.12,.070+1.3*p)
    width=m['width']/2; length=m['period']*m['teeth'];buf=m['buffer'];pml=m['pml']
    def from_cuts(cuts,sizes):
        return list(zip(cuts[:-1],cuts[1:],sizes,strict=True))
    xreg=from_cuts([-m['taper']-buf-pml,-m['taper']-buf,-m['taper']-buf/2,-m['taper'],0.],
                   [exterior,exterior,exterior,exterior])
    for j in range(m['teeth']):
        lo=j*m['period']; hi=(j+1)*m['period']; mid=lo+m['fill']*m['period']
        xreg.extend([(lo,mid,p),(mid,hi,p)])
    xreg+=from_cuts([length,length+buf,length+buf+pml],[exterior,exterior])
    yhalf=registered_edges(from_cuts([0.,m['guide_width']/2,1.,width,width+buf,width+buf+pml],
                                      [max(.03,2*p),max(.04,2*p),lateral,lateral,lateral]))
    zreg=from_cuts([-m['oxide_bottom']-buf-pml,-m['oxide_bottom']-buf,-m['oxide_bottom'],-.65,0.,
                     m['height']-m['etch'],m['height'],.68,.91,.93,m['source_z'],m['height']+m['oxide_top']+buf,
                     m['height']+m['oxide_top']+buf+pml],
                     [exterior,exterior,exterior,min(.035,2*p),p,p,min(.035,2*p),min(.045,3*p),min(.045,3*p),min(.050,3*p),exterior,exterior])
    return registered_edges(xreg),np.r_[-yhalf[:0:-1],yhalf],registered_edges(zreg)


def area_fractions(m,xl,xr,yl,yr):
    xwidth=xr-xl; ywidth=yr-yl
    gh=m['guide_width']/2;rh=m['width']/2;length=m['taper']
    straight=fraction(xl,xr,-np.inf,-length)[:,None]*fraction(yl,yr,-gh,gh)[None,:]
    x0,x1=np.clip(xl,-length,0.),np.clip(xr,-length,0.)
    slope=(rh-gh)/length
    h0=(gh+slope*(length+x0))[:,None];h1=(gh+slope*(length+x1))[:,None]
    def above(b):
        def pos(a,c):
            lo,hi=np.minimum(a,c),np.maximum(a,c)
            cut=np.zeros_like(hi)
            np.divide(.5*hi**2,hi-lo,out=cut,where=(lo<0)&(hi>0))
            return np.where(lo>=0,(lo+hi)/2,np.where(hi>0,cut,0.))
        return pos(h0-b,h1-b)-pos(-h0-b,-h1-b)
    taper=((x1-x0)/xwidth)[:,None]*(above(yl)-above(yr))/ywidth[None,:]
    stripe=sum(fraction(xl,xr,j*m['period'],(j+m['fill'])*m['period']) for j in range(m['teeth']))
    background=np.ones_like(yl) if m['residual_slab_laterally_extended'] else fraction(yl,yr,-rh,rh)
    base=straight+taper+fraction(xl,xr,0,np.inf)[:,None]*background[None,:]
    ridge=straight+taper+stripe[:,None]*fraction(yl,yr,-rh,rh)[None,:]
    if np.min(base-ridge)<-1e-10 or np.max(base)>1+1e-10 or np.min(ridge)<-1e-10:
        raise ValueError('Silicon interval area escaped its geometric bounds.')
    return np.clip(base,0,1),np.clip(ridge,0,1)


def permittivity_planes(axes,component,layout='tidy3d'):
    """Yield component-specific inverse-epsilon planes without a volume-sized construction scratchpad."""
    x,y,z=axes;m=settings(layout,12)
    xl,xr=footprints(x,component!=0);yl,yr=footprints(y,component!=1);zl,zr=footprints(z,component!=2)
    base,ridge=area_fractions(m,xl,xr,yl,yr)
    oxide=m['n_oxide']**2; silicon=m['n_si']**2
    deep=fraction(zl,zr,-np.inf,-m['oxide_bottom']);cover=fraction(zl,zr,-np.inf,m['oxide_top'])-deep
    film=fraction(zl,zr,0.,m['height']-m['etch']);full=fraction(zl,zr,0.,m['height'])
    for k in range(len(z)-1):
        if full[k]>0:
            if component==2:
                fill=1/(film[k]/silicon+(1-film[k])/oxide)
                high=1/(full[k]/silicon+(1-full[k])/oxide)
            else:
                fill=oxide+film[k]*(silicon-oxide)
                high=oxide+full[k]*(silicon-oxide)
            eps=oxide+(base-ridge)*(fill-oxide)+ridge*(high-oxide)
            yield (1/eps).astype(np.float32)
        else:
            # Tangential electric fields average epsilon. Normal electric fields average its reciprocal.
            fraction_air=1-deep[k]-cover[k]
            inv=(deep[k]/silicon+cover[k]/oxide+fraction_air if component==2 else
                 1/(deep[k]*silicon+cover[k]*oxide+fraction_air))
            yield np.broadcast_to(np.float32(inv),base.shape)


def validate_grid(nm):
    m=settings('tidy3d',12);x,y,z=mesh(nm)
    # Use physical primal cells for an independently integrated continuous volume.
    a,b=area_fractions(m,x[:-1],x[1:],y[:-1],y[1:])
    cell=np.diff(x)[:,None]*np.diff(y)[None,:]
    narrow=m['guide_width'];wide=m['width'];length=m['taper']
    taper_area=(narrow+wide)*length/2
    straight=(-length-x[0])*narrow
    base_expected=straight+taper_area+x[-1]*(y[-1]-y[0])
    ridge_expected=straight+taper_area+wide*m['period']*m['fill']*m['teeth']
    area=[float((a*cell).sum()),float((b*cell).sum())]
    np.testing.assert_allclose(area,[base_expected,ridge_expected],rtol=0,atol=1e-9)
    anchors=[0.,m['height']-m['etch'],m['height'],m['oxide_top'],-m['oxide_bottom'],m['source_z'],.93]
    if not all(min(abs(z-e))<=1e-12 for e in anchors):
        raise ValueError('A physical depth registration was lost.')
    np.testing.assert_array_equal(y,-y[::-1])
    if any(np.any(np.diff(e)<=0) for e in (x,y,z)):
        raise ValueError('Mesh widths are not positive.')
    hshape=[len(x)-1,(len(y)-1)//2,len(z)-1]
    span=[float(np.sum((np.diff(z))[(z[:-1]>=lo-1e-12)&(z[1:]<=hi+1e-12)])) for lo,hi in [(0,.1),(.1,.26)]]
    return dict(tooth_region_nm=nm,represented_shape=[len(e)-1 for e in (x,y,z)],half_y_shape=hshape,
                half_y_cells=int(np.prod(hshape)),pml_um=m['pml'],
                smallest_largest_steps_nm=[[float(1000*np.diff(e).min()),float(1000*np.diff(e).max())] for e in (x,y,z)],
                max_neighbour_ratio=[float(np.maximum(np.diff(e)[1:]/np.diff(e)[:-1],np.diff(e)[:-1]/np.diff(e)[1:]).max()) for e in (x,y,z)],
                layers_um=span,integrated_base_ridge_area_um2=area,analytic_base_ridge_area_um2=[base_expected,ridge_expected])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x') as fp:
        json.dump([validate_grid(v) for v in (40,20,10)],fp,indent=2,allow_nan=False)
        fp.write('\n')
