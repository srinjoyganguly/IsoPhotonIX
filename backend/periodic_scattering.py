"""Stable layer-by-layer scattering for a periodic stack, including evanescent modes."""


def solve_stack(media, advances, incident, adm_top, adm_bottom, xp):
    """Return r, every forward/front and backward/rear layer amplitude, and t."""
    n=len(incident)
    eye=xp.eye(n,dtype=xp.complex128)
    # At each interface W maps amplitudes to the invariant scalar field and
    # V to the other tangential field. Both are continuous in the lab frame.
    bases=[(eye,eye*adm_top),*((w,v) for w,_,v in media),(eye,eye*adm_bottom)]
    transmission=[None]*(len(bases)-1)
    terminal_return=[None]*len(media)
    downstream=xp.zeros_like(eye)
    for j in range(len(bases)-2,-1,-1):
        left_w,left_v=bases[j]
        right_w,right_v=bases[j+1]
        join=lambda a,b:xp.concatenate((a,b),axis=1)
        outgoing=xp.concatenate((join(left_w,-right_w),join(-left_v,-right_v)),axis=0)
        incoming=xp.concatenate((join(-left_w,right_w),join(-left_v,-right_v)),axis=0)
        scatter=xp.linalg.solve(outgoing,incoming)
        r_left,to_left=scatter[:n,:n],scatter[:n,n:]
        to_right,r_right=scatter[n:,:n],scatter[n:,n:]
        # The downstream return is already expressed at its illuminated face.
        through=xp.linalg.solve(eye-r_right@downstream,to_right)
        reflection=r_left+to_left@downstream@through
        transmission[j]=through
        if j:
            terminal_return[j-1]=reflection
            advance=advances[j-1]
            downstream=advance[:,None]*reflection*advance[None,:]
    out=[reflection@incident]
    a_left=incident
    b_left=out[0]
    max_residual=xp.array(0.)
    for j,through in enumerate(transmission):
        front=through@a_left
        if j<len(media):
            rear=terminal_return[j]@(advances[j]*front)
            back_at_front=advances[j]*rear
            out.extend((front,rear))
        else:
            back_at_front=xp.zeros_like(front)
            out.append(front)
        wl,vl=bases[j]
        wr,vr=bases[j+1]
        for left_field,right_field in ((wl@(a_left+b_left),wr@(front+back_at_front)),
                                       (vl@(a_left-b_left),vr@(front-back_at_front))):
            scale=xp.maximum(1.,xp.maximum(xp.linalg.norm(left_field),xp.linalg.norm(right_field)))
            max_residual=xp.maximum(max_residual,xp.linalg.norm(left_field-right_field)/scale)
        if j<len(media):
            a_left=advances[j]*front
            b_left=rear
    return xp.concatenate(out),float(max_residual)
