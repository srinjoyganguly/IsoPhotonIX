"""Registered rectilinear grids, weak-guidance injection and physical strip receiver for the curved benchmark."""
import numpy as np

from scripts.finite_grating_metric_grid import registered_edges
from scripts.lumerical_grating3d import fiber_radial_field, lp01, model


def parameters(layout):
    m=model(22)
    if layout=="ansys-compact":
        m.update(radius=5.,width=3.,teeth=8,target_length=5.,output_extension=4.,output_x=-5.45,
                 physical_bounds=[[-6.,-4.,-1.2],[7.,4.,1.3]],source_half_span=3.75,upper_half_span=3.80)
    elif layout!="lumerical":
        raise ValueError("Choose a curved grating geometry.")
    return m


def axes(layout,nm):
    m=parameters(layout)
    if nm not in (20,40):
        raise ValueError("The curved-grating registration defines 40 and 20 nm local interfaces.")
    p=nm/1000;pl=m["pml"];lo,hi=np.array(m["physical_bounds"])
    def pieces(points,sizes):
        return registered_edges(list(zip(points[:-1],points[1:],sizes,strict=True)))
    x=pieces([lo[0]-pl,lo[0],m["output_x"],-m["radius"],-m["radius"]*.25,0.,hi[0],hi[0]+pl],
             [.105,.065,.06,.095,max(p,.035),p,.075])
    y=pieces([0.,.25,1.25,hi[1],hi[1]+pl],[max(p,.03),max(1.5*p,.045),max(2*p,.06),.10])
    lower=pieces([lo[2]-pl,lo[2],-1.075,-1.,0.,.12,.22,.7,.8],[.11,.075,.065,.045,p,p,.045,.04])
    upper=pieces([.84,m["source_z"],1.175,hi[2],hi[2]+pl],[.04,.055,.06,.1])
    z=np.r_[lower,upper]
    if (z[len(lower)-1]+z[len(lower)])/2 != .82 and abs((z[len(lower)-1]+z[len(lower)])/2-.82)>1e-12:
        raise ValueError("The tilted-fiber datum is not centered on the physical sampler.")
    return (x,np.r_[-y[:0:-1],y],z),len(lower)-1


def initial_fields(m,x,y):
    theta=np.deg2rad(m["angle_deg"])
    u,w,n=lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],1.55)
    rho=np.hypot((x[:,None]-m["beam_x"])*np.cos(theta),y[None,:])
    envelope=fiber_radial_field(rho/m["fiber_radius"],u,w)
    envelope/=np.linalg.norm(envelope)
    e=np.zeros((3,len(x),len(y),1),np.float32)
    h=np.zeros_like(e)
    e[1,:,:,0]=envelope
    h[0,:,:,0]=n*np.cos(theta)*envelope
    h[2,:,:,0]=-n*np.sin(theta)*envelope
    return e,h,n


def strip_mode():
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    from scripts.calibrate_finite_grating import WL
    m=parameters("lumerical")
    si=td.Medium(permittivity=m["n_si"]**2);ox=td.Medium(permittivity=m["n_oxide"]**2)
    def layer(lo,hi,material,width=12.):
        shape=td.Box.from_bounds(rmin=(-2.,-width/2,lo),rmax=(2.,width/2,hi))
        return td.Structure(geometry=shape,medium=material)
    structures=[layer(-3.,-1.,si),layer(-1.,.7,ox),layer(0.,.22,si,.5)]
    sim=td.Simulation(center=(0,0,0),size=(1.,4.,4.),grid_spec=td.GridSpec.uniform(dl=.018),
                      structures=structures,run_time=1e-12)
    monitor=td.Box(center=(0.,0.,.05),size=(0.,2.5,2.25))
    td.config.simulation.use_local_subpixel=False
    solver=ModeSolver(simulation=sim,plane=monitor,freqs=td.C_0/WL,
                      mode_spec=td.ModeSpec(num_modes=1,target_neff=m["n_si"]),direction="+")
    data=solver.solve()
    index=np.asarray(data.n_eff).ravel()
    if not np.all((m["n_oxide"]<index)&(index<m["n_si"])):
        raise ValueError("Independent curved-grating receiver mode is unbound.")
    return data,index
