"""Independent Gaussian, Airy/sinc and real-space Rayleigh–Sommerfeld checks of saved planes."""
import argparse
import json
from pathlib import Path
import numpy as np
from qualify_scalar_wave import ROOT,PROTOCOL,DIGEST,load,sha,save


def airy(arg):
    # J1(u) from the angular integral, independently of the physical pupil raster and FFT.
    u=np.asarray(arg);phi=2*np.pi*np.arange(256)/256
    bessel=np.cos(phi-u[...,None]*np.sin(phi)).mean(axis=-1)
    ratio=np.ones_like(u);np.divide(2*bessel,u,out=ratio,where=u!=0)
    return ratio**2


def near_minimum(x,intensity):
    k=len(x)//2
    imin=next(i for i in range(k+1,len(x)-1) if intensity[i-1]>intensity[i] and intensity[i+1]>=intensity[i])
    a,b,c=intensity[imin-1:imin+2]
    return float(x[imin]+(x[1]-x[0])*(a-c)/(2*(a-2*b+c)))


def rayleigh_sommerfeld(u0,x,y,target,z,k):
    X,Y=np.meshgrid(x,y);ox,oy=target
    r=np.sqrt((X-ox)**2+(Y-oy)**2+z*z)
    h=z*np.exp(1j*k*r)*(1/r-1j*k)/(2*np.pi*r**2)
    return np.sum(u0*h)*(x[1]-x[0])*(y[1]-y[0])


def scientific(store,device='cpu'):
    protocol=load(PROTOCOL);out={'schema':'isophotonix-scalar-propagation-qualification','schema_version':1,
        'protocol_sha256':sha(PROTOCOL),'device':device,'cases':{},'mesh_changes':{}}
    focus={}
    for kind in ('gaussian','circle','slit','wrap'):
        for level in (('coarse',) if kind=='wrap' else ('coarse','fine')):
            case=f'{kind}-{level}-{device}';file=store/(case+'.json')
            if not file.exists():continue
            job=load(file)['job'];directory=store/'runs'/job
            meta=load(directory/'metadata.json');cfg=meta['config'];k=2*np.pi*cfg['medium_index']/cfg['wavelength_um']
            capture=load(store/(case+'-interface.json'))
            rows=meta['planes'];report={**capture,'native_versions':meta['versions'],'native_seconds':meta['total_seconds'],
                'grid_xy':meta['geometry_summary']['grid_xy'],'padded_grid_xy':meta['geometry_summary']['padded_grid_xy'],
                'timings':meta['timings'],'per_plane_diagnostics':rows,'distance_um':cfg['distances_um'],'gates':{}}
            with np.load(directory/'arrays.npz',allow_pickle=False) as d:
                u=d['field_complex'];x=d['x_um'];y=d['y_um'];ix=len(x)//2;iy=len(y)//2
                if kind=='wrap':
                    report['gates']['deliberate_wrap_rejected']=not rows[-1]['qualified'] and not bool(d['phase_valid'][-1].any())
                    out['cases'][case]=report;continue
                limits=protocol['validation']['invariants'];g=report['gates']
                g['all_planes_qualified']=all(row['qualified'] for row in rows)
                g['forward_flux_conservation']=max(abs(v['relative_axial_flux_drift']) for v in rows)<=limits['maximum_relative_forward_axial_flux_drift']
                g['phase_mask_respects_dark_samples']=all(np.array_equal(mask,(abs(field)**2>(abs(field)**2).max()*1e-8)) for field,mask in zip(u,d['phase_valid'],strict=True))
                direct=[]
                z=cfg['distances_um'][-1]
                for ox,oy in [(0.,0.),(1.5,0.),(-1.5,2.),(3.,1.5),(5.,-3.),(7.,0.),(0.,7.)]:
                    px=int(np.argmin(abs(x-ox)));py=int(np.argmin(abs(y-oy)))
                    h=rayleigh_sommerfeld(u[0],x,y,(x[px],y[py]),z,k)
                    v=u[-1,py,px]
                    direct.append({'xy_um':[x[px].item(),y[py].item()],'native_re_im':[v.real.item(),v.imag.item()],
                            'independent_re_im':[h.real.item(),h.imag.item()],'complex_error_relative_to_peak':float(abs(v-h)/np.max(abs(u[-1])))})
                report['direct_rayleigh_sommerfeld']=direct
                g['independent_scalar_integral']=max(r['complex_error_relative_to_peak'] for r in direct)<=.035
                if kind=='gaussian':
                    waist=cfg['waist_um'];zr=np.pi*cfg['medium_index']*waist**2/cfg['wavelength_um']
                    z=np.array(cfg['distances_um']);width=waist*np.sqrt(1+(z/zr)**2);onaxis=np.exp(1j*k*z)/(1+1j*z/zr)
                    native_width=np.array([r['second_moment_radius_xy_um'] for r in rows])
                    report['gaussian']={'rayleigh_range_um':zr,'analytic_width_um':width.tolist(),'native_width_um':native_width.tolist(),
                        'maximum_relative_width_error':float(np.max(abs(native_width/width[:,None]-1))),
                        'maximum_relative_center_complex_error':float(np.max(abs((u[:,iy,ix]-onaxis)/onaxis))),
                        'maximum_center_phase_difference_rad':float(np.max(abs(np.angle(u[:,iy,ix]*onaxis.conj()))))}
                    q=report['gaussian'];g.update(gaussian_radius=q['maximum_relative_width_error']<=.02,
                        gaussian_complex=q['maximum_relative_center_complex_error']<=.03,gaussian_phase=q['maximum_center_phase_difference_rad']<=.025)
                    expected_input=np.exp(-(x[None,:]**2+y[:,None]**2)/waist**2)
                    g['identity_plane']=float(np.max(abs(u[0]-expected_input)))<=1e-11
                else:
                    dc=protocol['validation']['diffraction'];f=cfg['focal_length_um'];lam=cfg['wavelength_um']/cfg['medium_index']
                    profile=[]
                    for axis,v,power,ap in [('x',x,abs(u[-1,iy,:])**2,cfg['aperture_width_um']),('y',y,abs(u[-1,:,ix])**2,cfg['aperture_height_um'] or cfg['aperture_width_um'])]:
                        normalized=power/power[len(v)//2]
                        arg=np.pi*ap*v/(lam*f);analytic=airy(arg) if kind=='circle' else np.sinc(arg/np.pi)**2
                        first=(3.8317059702075125/np.pi if kind=='circle' else 1.)*lam*f/ap
                        keep=abs(v)<=2*first
                        measured=near_minimum(v,normalized)
                        profile.append({'axis':axis,'analytic_first_dark_um':first,'native_first_dark_um':measured,
                            'relative_location_error':abs(measured/first-1),
                            'maximum_two_lobe_intensity_error':float(abs(normalized[keep]-analytic[keep]).max())})
                    report['focal_profiles']=profile
                    g['first_diffraction_minima']=max(v['relative_location_error'] for v in profile)<=dc['gates']['maximum_relative_first_minimum_location_error']
                    g['normalized_diffraction_profile']=max(v['maximum_two_lobe_intensity_error'] for v in profile)<=.055
                focus[(kind,level)]=(abs(u[-1])/abs(u[-1]).max())**2
            out['cases'][case]=report
    for kind in ('gaussian','circle','slit'):
        if (kind,'fine') not in focus or (kind,'coarse') not in focus:continue
        delta=float(np.max(abs(focus[(kind,'coarse')]-focus[(kind,'fine')][::2,::2])))
        out['mesh_changes'][kind]={'maximum_sampled_normalized_intensity_change':delta,'passed':delta<=.02}
    out['all_acquired_gates_passed']=all(all(r['gates'].values()) for r in out['cases'].values()) and all(r['passed'] for r in out['mesh_changes'].values())
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',required=True,type=Path);ap.add_argument('--device',default='cpu',choices=['cpu','gpu'])
    ap.add_argument('-o','--output',required=True,type=Path);args=ap.parse_args()
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Different scalar wave protocol.')
    save(args.output,scientific(args.state,args.device))
