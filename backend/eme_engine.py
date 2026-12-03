"""Scalar TE eigenmode matching for piecewise-uniform dielectric strips with physical PEC sidewalls."""
from dataclasses import dataclass
import numpy as np


class UnresolvedMode(RuntimeError):
    """Raised when a retained modal or cascade solve cannot define finite outgoing amplitudes."""


@dataclass
class Basis:
    y: np.ndarray
    epsilon: np.ndarray
    shapes: np.ndarray
    beta: np.ndarray
    open_count: int


def transverse_basis(span, cells, keep, wavelength, background, section):
    dy=span/cells
    y=np.arange(1,cells)*dy-span/2
    center,width,index=section['center_y_um'],section['width_um'],section['index']
    overlap=np.maximum(0,np.minimum(y+dy/2,center+width/2)-np.maximum(y-dy/2,center-width/2))
    epsilon=background**2 + np.clip(overlap/dy,0,1)*(index**2-background**2)
    k0=2*np.pi/wavelength
    diagonal=k0**2*epsilon-2/dy**2
    edges=np.ones(len(y)-1)/dy**2
    operator=np.diag(diagonal)+np.diag(edges,1)+np.diag(edges,-1)
    eig,shapes=np.linalg.eigh(operator)
    indices=np.arange(len(eig)-1,len(eig)-keep-1,-1)
    phi=shapes[:,indices]/np.sqrt(dy)
    # Fix a real gauge from the first significant lobe, independently of a near-tied grid maximum.
    for j in range(keep):
        sample=np.flatnonzero(abs(phi[:,j])>=.20*np.max(abs(phi[:,j])))[0]
        if phi[sample,j]<0:phi[:,j]*=-1.
    return Basis(y,epsilon,phi,np.sqrt(eig[indices].astype(complex)),int((eig>0).sum()))


def blocks(s):
    k=s.shape[0]//2
    return s[:k,:k],s[:k,k:],s[k:,:k],s[k:,k:]


class Matching:
    def __init__(self,modes):
        self.eye=np.eye(modes,dtype=complex)
        self.condition=1.

    def solve(self,matrix,rhs):
        condition=float(np.linalg.cond(matrix))
        if not np.isfinite(condition) or condition>1e12:
            raise UnresolvedMode('Singular or poorly conditioned internal matching system.')
        self.condition=max(self.condition,condition)
        return np.linalg.solve(matrix,rhs)

    def interface(self,left,right,dy):
        # Enforce E in the left test basis and flux derivative in the right test basis.
        overlap=dy*left.shapes.T@right.shapes
        projected=overlap.T@(left.beta[:,None]*overlap)
        forward=self.solve(projected+np.diag(right.beta),np.column_stack((
            2*overlap.T*left.beta[None,:],np.diag(right.beta)-projected)))
        rleft,tright=overlap@forward[:,:len(left.beta)]-self.eye,overlap@(forward[:,len(left.beta):]+self.eye)
        return np.block([[rleft,tright],[forward[:,:len(left.beta)],forward[:,len(left.beta):]]])

    def cascade(self,left,right):
        a,b,c,d=blocks(left);e,f,g,h=blocks(right)
        k=len(a)
        internal=self.solve(self.eye-e@d,np.column_stack((e@c,f)))
        return np.block([[a+b@internal[:,:k],b@internal[:,k:]],
                         [g@(c+d@internal[:,:k]),h+g@d@internal[:,k:]]])

    def junction_waves(self,prefix,suffix,drive_left,drive_right):
        _,_,c,d=blocks(prefix);e,f,_,_=blocks(suffix)
        forward=self.solve(self.eye-d@e,c@drive_left+d@f@drive_right)
        return forward,e@forward+f@drive_right


def propagation(beta,length):
    phase=np.diag(np.exp(1j*beta*length))
    zero=np.zeros_like(phase)
    return np.block([[zero,phase],[phase,zero]])


def section_fields(basis,k0,forward_left,backward_right,offsets,length):
    """Return complex Ez and normalized Hy. All imaginary-beta propagation factors decay."""
    toward_right=np.exp(1j*np.outer(basis.beta,offsets))[:,:,None]*forward_left[:,None,:]
    toward_left=np.exp(1j*np.outer(basis.beta,length-offsets))[:,:,None]*backward_right[:,None,:]
    ez=np.einsum('ym,mxa->ayx',basis.shapes,toward_right+toward_left)
    hy=-np.einsum('ym,m,mxa->ayx',basis.shapes,basis.beta/k0,toward_right-toward_left)
    return ez,hy


def solve_wavelength(spec,wavelength,field=False):
    sections=spec['sections'];keep=spec['mode_count'];span=spec['span_y_um'];cells=spec['transverse_cells']
    dy=span/cells;k0=2*np.pi/wavelength;cache={};bases=[]
    for s in sections:
        key=(s['center_y_um'],s['width_um'],s['index'])
        if key not in cache:cache[key]=transverse_basis(span,cells,keep,wavelength,spec['cladding_index'],s)
        bases.append(cache[key])
    beta=np.stack([b.beta for b in bases])
    if min(bases[0].beta[0].real,bases[-1].beta[0].real)<=1e-5*k0:
        raise UnresolvedMode('At least one fundamental lead mode is cut off.')
    if np.min(abs(beta))<=1e-5*k0:raise UnresolvedMode('A retained transverse branch is at cutoff.')
    matching=Matching(keep);devices=[]
    for i,s in enumerate(sections):
        devices.append(propagation(bases[i].beta,s['right_um']-s['left_um']))
        if i+1<len(sections):devices.append(matching.interface(bases[i],bases[i+1],dy))
    thru=propagation(bases[0].beta,0.)
    prefixes=[thru];suffixes=[thru]
    for d in devices:prefixes.append(matching.cascade(prefixes[-1],d))
    for d in reversed(devices):suffixes.append(matching.cascade(d,suffixes[-1]))
    suffixes.reverse()
    drive=np.zeros((2*keep,2),complex)
    drive[0,0]=np.sqrt(2*k0/bases[0].beta[0].real)
    drive[keep,1]=np.sqrt(2*k0/bases[-1].beta[0].real)
    out=(prefixes[-1]@drive).reshape(2,keep,2)
    flux_scale=np.sqrt(np.maximum(beta[[0,-1]].real,0)/(2*k0))
    power=np.abs(out*flux_scale[:,:,None])**2
    s=out[:,0,:]*flux_scale[:,0,None]
    # Prefix/suffix waves at each section end reconstruct actual interface traces for both input directions.
    cuts=[matching.junction_waves(a,b,drive[:keep],drive[keep:]) for a,b in zip(prefixes,suffixes)]
    forward=np.stack([cuts[2*i][0] for i in range(len(sections))]);backward=np.stack([cuts[2*i+1][1] for i in range(len(sections))])
    jumps=[];last=None
    for i,sec in enumerate(sections):
        length=sec['right_um']-sec['left_um']
        E,H=section_fields(bases[i],k0,forward[i],backward[i],np.array([0.,length]),length)
        if last is not None:
            pair=[]
            for prev,current in zip(last,(E[:,:,0],H[:,:,0])):
                scale=np.maximum(np.sqrt((np.sum(abs(prev)**2,axis=1)+np.sum(abs(current)**2,axis=1))/2),1e-30)
                pair.append(np.linalg.norm(prev-current,axis=1)/scale)
            jumps.append(pair)
        last=(E[:,:,-1],H[:,:,-1])
    jump=np.asarray(jumps).reshape(-1,2,2)
    values={'s':s,'all_channel_power':power,'outgoing_electric_amplitudes':out,'beta':beta,
            'open_count':np.array([b.open_count for b in bases]),'interface_relative_jump':jump,
            'condition':matching.condition,'reciprocity':float(abs(s[0,1]-s[1,0])),
            'all_channel_power_error':abs(power.sum(axis=(0,1))-1)}
    reasons=[]
    if any(b.open_count>keep for b in bases):reasons.append('Retained basis omits propagating wall-confined channels.')
    if np.max(jump,initial=0)>.025:reasons.append('Electric or magnetic interface jump exceeds 0.025.')
    if matching.condition>1e9:reasons.append('Matching condition exceeds 1e9.')
    if values['reciprocity']>1e-8:reasons.append('Fundamental reciprocity residual exceeds 1e-8.')
    if np.max(values['all_channel_power_error'])>1e-7:reasons.append('All-channel flux error exceeds 1e-7.')
    values['reasons']=reasons
    if field:
        x=np.linspace(sections[0]['left_um'],sections[-1]['right_um'],spec['field_x_samples'])
        ez=np.zeros((2,cells+1,len(x)),complex);hy=np.zeros_like(ez)
        dielectric=np.zeros((cells-1,len(x)))
        for i,sec in enumerate(sections):
            taken=(x>=sec['left_um']) & ((x<sec['right_um']) if i+1<len(sections) else (x<=sec['right_um']))
            length=sec['right_um']-sec['left_um']
            E,H=section_fields(bases[i],k0,forward[i],backward[i],x[taken]-sec['left_um'],length)
            ez[:,1:-1,taken]=E;hy[:,1:-1,taken]=H
            dielectric[:,taken]=bases[i].epsilon[:,None]
        values['field']={'x_um':x,'y_um':np.linspace(-span/2,span/2,cells+1),'electric_z':ez,'magnetic_y':hy,'magnetic_x':np.gradient(ez,dy,axis=1,edge_order=2)/(1j*k0),'epsilon_interior':dielectric,
                         'modal_shapes':np.stack([basis.shapes for basis in bases]),'forward_left':forward,'backward_right':backward}
    return values
