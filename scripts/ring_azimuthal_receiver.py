"""Fixed-angle non-invasive Hz sampling and signed angular Fourier coefficients for a ring."""
import numpy as np


ANGLES = 128
OFFSETS = (-.05, 0., .05)


def receiver_grid(geometry):
    mesh = geometry["resolution"]
    nx, ny, _ = geometry["shape"]
    radii = geometry["radius_um"] + np.asarray(OFFSETS)
    theta = np.arange(ANGLES) * (2*np.pi / ANGLES)
    x = nx/2 + geometry.get("ring_x_shift_cells",0.) + radii[:,None]*mesh*np.cos(theta) - .5
    y = ny/2 + radii[:,None]*mesh*np.sin(theta) - .5
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    if ix.min() < 0 or iy.min() < 0 or ix.max()+1 >= nx or iy.max()+1 >= ny:
        raise ValueError("At least one receiver lies outside the retained Yee plane.")
    a, b = x-ix, y-iy
    weights = np.array([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b], dtype=np.float32)
    indices_x = np.stack([ix, ix+1, ix, ix+1])
    indices_y = np.stack([iy, iy, iy+1, iy+1])
    return indices_x, indices_y, weights


def angular_spectrum(values, offset=0):
    count = values.shape[-1]
    coeff = np.fft.fft(values,axis=-1) / count
    # The odd 64-angle grid starts at 2π/128 relative to the physical common x axis.
    orders = np.fft.fftfreq(count)*count
    return coeff * np.exp(-1j * orders * offset)


def temporal_phasors(times, fields, wavelength, fraction):
    count = int(len(times)*fraction)
    if count<=1 or not np.isfinite(fields[:count]).all():
        raise ValueError("Invalid frequency-domain angular monitor input.")
    phase = np.exp(2j*np.pi*times[:count]/wavelength)
    return np.tensordot(phase, fields[:count], axes=(0,0)) * (times[1]-times[0])


def direction_cell(phasor, m):
    coeff=angular_spectrum(phasor)
    pos,neg=coeff[m],coeff[-m]
    if not np.isfinite([pos,neg]).all() or abs(pos)==0:
        raise ValueError("Circulating positive reference field vanished.")
    ratio=neg/pos
    subsets=(angular_spectrum(phasor[::2]), angular_spectrum(phasor[1::2],2*np.pi/len(phasor)))
    residual=max(abs(v[-m]/v[m]-ratio) for v in subsets if abs(v[m])>0)
    intensity=sum(abs(coeff[k])**2+abs(coeff[-k])**2 for k in range(1,51))
    if intensity<=0:
        raise ValueError("Empty angular field spectrum.")
    weights={k:(abs(coeff[k])**2+abs(coeff[-k])**2)/intensity for k in range(18,31)}
    leading=max(weights,key=weights.get)
    return dict(m=m,leading_order=leading,weight=float(weights[m]),
                negative_positive_squared_amplitude=float(abs(ratio)**2),
                ratio_real_imag=[float(ratio.real),float(ratio.imag)],
                subsampling_complex_residual=float(residual),
                positive_abs=float(abs(pos)),negative_abs=float(abs(neg)))


def synthetic():
    count=1024
    t=np.arange(count)/128
    theta=2*np.pi*np.arange(ANGLES)/ANGLES
    expected=0.27*np.exp(0.61j)
    m=24
    carrier=np.exp(1j*m*theta)+expected*np.exp(-1j*m*theta)
    wave=np.real(np.exp(-2j*np.pi*t[:,None])*carrier).astype(np.float32)
    measured=direction_cell(temporal_phasors(t,wave,1.,1.),m)
    estimate=complex(*measured["ratio_real_imag"])
    gram=np.exp(1j*theta[:,None]*np.array([m,-m]))
    cond=float(np.linalg.cond(gram))
    return dict(order=m,expected_negative_over_positive=[expected.real,expected.imag],
                measured_negative_over_positive=measured["ratio_real_imag"],
                complex_error=float(abs(expected-estimate)),spatial_condition=cond,
                pass_control=bool(abs(expected-estimate)<=.005 and cond<=1.01))
