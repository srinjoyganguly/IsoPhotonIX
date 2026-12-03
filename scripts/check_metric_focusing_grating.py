"""Independent quadrature checks for the curved grating, its tilted weak-guidance fiber and receiver."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1, k0, k1

from scripts.lumerical_grating3d import fiber_radial_field, lp01, model
from scripts.metric_focusing_grating import coverage
from scripts.measure_finite_metric import sha, ROOT


def vertical_intersection(m, x, lower, upper, unetched):
    """Geometric ray intersection; each radial interface is intersected independently."""
    R=m["radius"]; teeth=m["teeth"]; pitch=m["period"]
    u=x+R
    theta=np.arcsin(m["width"]/(2*R))
    e=R*np.cos(theta);length=pitch*(teeth+1-m["fill"])
    intervals=[]
    def symmetric(lo,hi):
        if hi>lo:
            intervals.extend(((-hi,-lo),(lo,hi)))
    if u<0:
        symmetric(0.,m["guide_width"]/2)
    elif u<e:
        width=m["width"]+(m["guide_width"]-m["width"])*(1-u/e)**m["taper_exponent"]
        symmetric(0.,width/2)
    if u>=0:
        radial=([(e,R+length+m["output_extension"])] if not unetched else
                [(e,R), (R+length,R+length+m["output_extension"]), *[(R+(i+1-m["fill"])*pitch,R+(i+1)*pitch) for i in range(teeth)]])
        for ri,ro in radial:
            if u>ro:
                continue
            lo=np.sqrt(max(0.,ri**2-u**2))
            hi=min(u*np.tan(theta),np.sqrt(max(0.,ro**2-u**2)))
            symmetric(lo,hi)
    result=0.; last=lower
    for a,b in sorted(intervals):
        start=max(lower,last,a);end=min(upper,b)
        if end>start:
            result+=end-start
            last=end
    return result


def reference_cell(m, bounds, top):
    x0,x1,y0,y1=bounds
    R=m["radius"];angle=np.arcsin(m["width"]/(2*R));entry=R*np.cos(angle)
    radii=[entry,R]+[R+(n+shift)*m["period"] for n in range(m["teeth"]+1) for shift in (0.,1-m["fill"])]
    critical=[0.,entry,abs(y0)/np.tan(angle),abs(y1)/np.tan(angle)]
    for r in radii:
        critical.extend([r, r*np.cos(angle)])
        for y in (y0,y1):
            if abs(y)<r:
                critical.append(np.sqrt((r-y)*(r+y)))
    points=sorted({u-R for u in critical if x0<u-R<x1})
    area=quad(lambda x:vertical_intersection(m,x,y0,y1,top),x0,x1,
              points=points,epsabs=3e-13*(x1-x0),epsrel=1e-10,limit=180)[0]
    return area/((x1-x0)*(y1-y0))


def study():
    m=model(22);R=m["radius"];angle=np.arcsin(m["width"]/(2*R));entry=R*np.cos(angle)
    rows=[]
    for nm in (40,20):
        width=nm/1000
        # Directed controls on both sides of an axis, sector edge, nonlinear taper and three radial periods.
        points=[(-26.,.25),(-24.7,-.37),(-17.,m["width"]/2+(m["guide_width"]-m["width"])/2*(1-8/entry)**m["taper_exponent"]),
                (entry-R,m["width"]/2),(-.13,2.58),(0.,0.),(14.2,8.0)]
        for index,y in ((0,0.),(5,2.7),(19,-7.05)):
            for shift in (0.,1-m["fill"]):
                rad=R+(index+shift)*m["period"]
                points.append((np.sqrt(rad**2-y**2)-R,y))
        errors=[]
        for x,y in points:
            bounds=(x-.47*width,x+.53*width,y-.51*width,y+.49*width)
            b,t=coverage(m,*[np.array([v]) for v in bounds])
            measured=[b.item(),t.item()]
            truth=[reference_cell(m,bounds,v) for v in (False,True)]
            errors.append(float(np.max(abs(np.array(measured)-truth))))
        rows.append(dict(nm=nm,cells=len(points),max_absolute_area_fraction_error=max(errors)))
    end=R+(m["teeth"]+1-m["fill"])*m["period"]
    out=end+m["output_extension"]
    bounds=[np.array([v]) for v in (-26.,out-R,-out,out)]
    base,top=coverage(m,*bounds)
    area=(out+1)*2*out
    taper=entry*(m["width"]-(m["width"]-m["guide_width"])/(m["taper_exponent"]+1))
    common=m["guide_width"]+taper-np.tan(angle)*entry**2
    truth_b=common+angle*out**2
    radial=sum((R+(i+1)*m["period"])**2-(R+(i+1-m["fill"])*m["period"])**2 for i in range(m["teeth"]))
    truth_t=common+angle*(R**2+radial+out**2-end**2)
    totals=[float(base.item()*area),float(top.item()*area)]
    relative=(np.array(totals)/[truth_b,truth_t]-1).tolist()
    def mid(value):
        return coverage(m,np.array([value-.007]),np.array([value+.007]),np.array([-.005]),np.array([.005]))[1].item()
    ridge=mid((1-.5*m["fill"])*m["period"]);groove=mid(.5*(1-m["fill"])*m["period"])
    fiber=[]
    for wl in (1.500,1.525,1.550,1.575,1.600):
        u,w,n=lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],wl)
        scale=j0(u)/k0(w)
        integral=lambda x: x*(j0(u*x) if x<=1 else scale*k0(w*x))**2
        p=quad(integral,0,1,epsabs=1e-12)[0]+quad(integral,1,np.inf,epsabs=1e-12)[0]
        analytic=.5*(j0(u)**2+j1(u)**2+scale**2*(k1(w)**2-k0(w)**2))
        tail=quad(integral,m["fiber_cladding_radius"]/m["fiber_radius"],np.inf,epsabs=1e-15)[0]
        fiber.append(dict(wavelength_um=wl,neff=n,dispersion_residual=float(u*j1(u)/j0(u)-w*k1(w)/k0(w)),
                          mode_continuity_abs=float(abs(j0(u)-scale*k0(w))),radial_power_relative_error=float(p/analytic-1),
                          infinite_cladding_power_beyond_physical_radius=float(tail/p)))
    gate=max(r["max_absolute_area_fraction_error"] for r in rows)<=2e-6 and max(abs(np.array(relative)))<=2e-7 and ridge-groove>=.5
    fiber_ok=max(abs(r[k]) for r in fiber for k in ("dispersion_residual","mode_continuity_abs","radial_power_relative_error"))<1e-6
    return dict(protocol_sha256=sha(ROOT/"docs/verification/finite-fiber-ansys-metric-protocol.json"),
                geometry_implementation_sha256=sha(Path(__file__).with_name("metric_focusing_grating.py")),
                quadrature=rows,full_component_area_um2=totals,independent_closed_form_um2=[truth_b,truth_t],relative_error=relative,
                groove_first_negative_control=dict(ridge_sample_fraction=ridge,groove_sample_fraction=groove),
                nominal_radial_periods=m["teeth"],centerline_periods_inside_filed_nonabsorbing_domain=m["physical_bounds"][1][0]/m["period"],
                native_source_x_um=m["beam_x"],reconstruction_fiber_axis_at_source_um=m["fiber_center_x"]+m["source_z"]*np.tan(np.deg2rad(m["angle_deg"])),
                fiber_mode=fiber,geometry_qualified=bool(gate),fiber_envelope_qualified=bool(fiber_ok),
                scope="Exact chip areas and analytical continuous weak-guidance fiber checks. These controls do not propagate the finite 3D focusing grating or validate commercial S parameters.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=study()
    with a.output.open("x") as fp:
        json.dump(r,fp,indent=2,allow_nan=False);fp.write("\n")
    print(r["geometry_qualified"],r["fiber_envelope_qualified"],r["quadrature"],r["relative_error"])
