"""Synthetic steady thermo-optic film. Normal incidence, unit incident E in vacuum.

The analytical control uses the heat-example oscillator at its unshifted
frequency. Thermal feedback moves that frequency locally. No Meep arrays are
read or manufactured by this solver.
"""
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .film_heat import steady_conduction
from .thin_film import film_spectrum


THICKNESS = .5e-6  # m
CONDUCTIVITY = 1.4  # W/(m K)
BATH = 300.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(6)
SCOPE = ("Synthetic steady analytical prediction. Vacuum, normal incidence and a single frequency. "
         "All loss heats the film locally. Both faces fixed at 300 K. No lateral heat flow. "
         "The temperature coefficient is assumed. No measured or simulated Meep fields enter the prediction.")


def _index(temperature, wave, eta):
    if not np.all((temperature >= 250) & (temperature <= 420)):
        raise ValueError('Temperature outside the synthetic model range of 250 to 420 K.')
    f = 1 / wave
    omega = .81 * (1 - eta * (temperature - BATH))
    return np.sqrt(2.25 + .8 * omega**2 / (omega**2 - f**2 - .06j * f))


def _fields(index, wave):
    """Propagate the transmitted wave backwards. H includes vacuum impedance."""
    count = len(index)
    length = 2 * np.pi * THICKNESS * 1e6 / wave
    phase = length * index / count
    a, b = np.cos(phase), -1j * np.sin(phase)
    e, h = np.ones((2, count + 1), dtype=complex)
    for i in reversed(range(count)):
        e[i] = a[i] * e[i+1] + b[i] * h[i+1] / index[i]
        h[i] = a[i] * h[i+1] + b[i] * e[i+1] * index[i]
    t = 2 / (e[0] + h[0])
    e *= t
    h *= t
    r = e[0] - 1
    # Quadrature of epsilon'' |E|², without renormalisation to the flux loss.
    angle = phase[:, None] * (1 - NODES) / 2
    field = np.cos(angle) * e[1:, None] - 1j * np.sin(angle) * (h[1:] / index)[:, None]
    density = length * (index**2).imag * ((abs(field)**2) @ WEIGHTS) / 2
    loss = density.mean()
    power = 1 - abs(r)**2 - abs(t)**2
    flux = np.real(e * h.conjugate())
    closure = max(abs(loss - power), np.max(abs(np.diff(flux) + density / count)))
    if not (np.all(density >= 0) and 1e-6 <= power <= 1 and closure <= 1e-10
            and abs(loss - power) <= .03 * power):
        raise ValueError('Optical absorption did not close against the face fluxes.')
    return r, t, density, closure


def _steady(wave, power, eta, cells, start=BATH):
    temperature = np.full(cells, start, dtype=float)
    for step in range(1, 101):
        index = _index(temperature, wave, eta)
        r, t, density, closure = _fields(index, wave)
        q = density * power / THICKNESS
        result = steady_conduction(THICKNESS, q, CONDUCTIVITY, BATH, BATH)
        mid = result['heat_mid_temperature_k']
        residual = float(np.max(abs(mid - temperature)))
        if residual <= 1e-9:
            break
        temperature = mid
    else:
        raise ValueError(f'Optical feedback did not converge in 100 steps. Residual {residual:g} K.')
    faces = result['heat_face_temperature_k']
    flux = result['heat_flux_plus_z_w_m2']
    absorbed = density.mean() * power
    if not absorbed > 0:
        raise ValueError('Absorbed power is below numerical resolution.')
    thermal = abs(flux[-1] - flux[0] - absorbed) / absorbed
    if not (thermal <= 1e-10 and min(mid.min(), faces.min()) >= BATH - 1e-8
            and max(mid.max(), faces.max()) <= 420):
        raise ValueError('Thermal balance or temperature outside the synthetic film limits.')
    header = dict(r=[r.real, r.imag], t=[t.real, t.imag], R=abs(r)**2, T=abs(t)**2,
                  A=density.mean(), peak_sampled_k=max(faces.max(), mid.max()),
                  absorbed_w_m2=absorbed, outward_w_m2=[-flux[0], flux[-1]],
                  optical_error=closure, relative_heat_error=thermal,
                  iterations=step, residual_k=residual)
    return header, dict(mid_k=mid, face_k=faces, flux_w_m2=flux, n=index.real, k=index.imag, q_w_m3=q)


def calculate(inputs):
    """Recompute a narrow, explicitly synthetic model using portable inputs."""
    if not isinstance(inputs, dict) or set(inputs) != {'irradiance_w_m2', 'wavelength_index', 'eta_per_k'}:
        raise ValueError('Supply irradiance, wavelength index and pole temperature coefficient.')
    power, i, eta = (inputs[k] for k in ('irradiance_w_m2', 'wavelength_index', 'eta_per_k'))
    if (type(i) is not int or not 0 <= i < 9 or type(power) not in (float, int) or not 0 < power <= 2.4e9
            or type(eta) not in (float, int) or not abs(eta) <= .0005):
        raise ValueError('Use bins 0–8, positive irradiance up to 2.4 GW/m² and |eta| up to 0.0005/K.')
    wave = float(1 / np.linspace(1 / 1.68, 1 / 1.42, 9)[::-1][i])
    cold, _ = _steady(wave, power, 0., 96)
    hot, profile = _steady(wave, power, eta, 96)
    _, second = _steady(wave, power, eta, 96, 350.)
    fine, finer = _steady(wave, power, eta, 192)
    # Every 96-slice centre and face is also a 192-slice face.
    diff = max(np.max(abs(finer['face_k'][1::2] - profile['mid_k'])),
               np.max(abs(finer['face_k'][::2] - profile['face_k'])))
    drift = np.max(abs(second['mid_k'] - profile['mid_k']))
    amp = max(abs(complex(*hot[k]) - complex(*fine[k])) for k in ('r', 't'))
    cold_index = _index(np.array(BATH), wave, 0.)
    ref = dict(model='constant-nk', id='cold', name='Cold oscillator', source='Analytical control',
               notes='', reference_wavelength_um=wave, n=float(cold_index.real), k=float(cold_index.imag))
    control, = film_spectrum(dict(material=ref, wavelengths_um=[wave], incident_index=1.,
                                  substrate_index=1., thickness_um=.5))['samples']
    err = max(abs(complex(*cold[k]) - complex(*control[k])) for k in ('r', 't'))
    if not (diff <= .01 and drift <= 1e-7 and amp <= 1e-5 and err <= 1e-11):
        raise ValueError(f'Numerical check failed. Mesh change {diff:g} K and {amp:g} amplitude, '
                         f'start dependence {drift:g} K, cold amplitude discrepancy {err:g}.')
    phase = np.angle(complex(*hot['t']) / complex(*cold['t']))
    return dict(schema='isophotonix-thermo-optic-v1', scope=SCOPE, inputs=dict(inputs),
                wavelength_um=wave, thickness_um=.5, conductivity_w_m_k=CONDUCTIVITY,
                convention='exp(-i omega t). r at entrance, t at exit. Complex pairs [real, imaginary]. '
                           'Depth in um from entrance, internal heat flux positive towards exit.',
                fixed=cold, coupled=hot, delta_peak_k=hot['peak_sampled_k'] - cold['peak_sampled_k'],
                delta_A=hot['A'] - cold['A'], transmission_phase_change_rad=phase,
                checks=dict(warm_start_k=drift, refinement_k=diff, refinement_amplitude=amp,
                            fixed_amplitude=err),
                centres=dict(z_um=((np.arange(96)+.5)*.5/96).tolist(),
                             **{k: profile[k].tolist() for k in ('mid_k','n','k','q_w_m3')}),
                faces=dict(z_um=np.linspace(0,.5,97).tolist(),
                           **{k: profile[k].tolist() for k in ('face_k','flux_w_m2')}))


def bundle(inputs):
    """Package just the analytical model, synthetic settings and reproduction."""
    from .reproduce import _cell, _notebook

    result = calculate(inputs)
    base = Path(__file__).resolve().parent
    script = """import json
from pathlib import Path
from backend.thermo_optic import calculate

settings = json.loads(Path('inputs.json').read_bytes())
result = calculate(settings)
with Path('replayed.json').open('x', encoding='utf-8') as stream:
    json.dump(result, stream, allow_nan=False, indent=2)
print('Sampled peak in K', result['coupled']['peak_sampled_k'])
print('Change of transmission phase in rad', result['transmission_phase_change_rad'])
"""
    intro = SCOPE + """
Extract the complete archive. Use Python 3.11 and NumPy 2. Run python replay.py
or execute replay.ipynb with this folder as the working directory. Both create
replayed.json and refuse to overwrite it. Compare with reference.json. Edit
inputs.json to explore other synthetic settings. CSVs hold the coupled fields.
"""
    output = io.BytesIO()
    with ZipFile(output, 'w', ZIP_DEFLATED) as z:
        for name, data in [('inputs', inputs), ('reference', result)]:
            z.writestr(name+'.json', json.dumps(data, allow_nan=False, indent=2)+'\n')
        for name in ('centres', 'faces'):
            text = io.StringIO()
            writer = csv.writer(text)
            writer.writerow(result[name].keys())
            writer.writerows(zip(*result[name].values(), strict=True))
            z.writestr(name+'.csv', text.getvalue())
        z.writestr('README.md', intro)
        z.writestr('backend/__init__.py', '')
        for name in ('thermo_optic.py', 'geometry_draft.py', 'thin_film.py', 'film_heat.py'):
            z.write(base/name, 'backend/'+name)
        z.write(base.parent/'LICENSE', 'LICENSE')
        z.writestr('replay.py', script)
        z.writestr('replay.ipynb', _notebook([_cell('markdown', intro, 'model'),
                                               _cell('code', script, 'calculate')]))
    return output.getvalue()
