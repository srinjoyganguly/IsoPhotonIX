"""Measure the signed through coefficient of the independently excited straight slab."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import meep as mp
import numpy as np

mp.verbosity(0)


def measure(resolution, polarization, directory, neff):
    frequency = 1 / 1.55
    parity, component = (mp.ODD_Z, mp.Ez) if polarization == 'TE' else (mp.EVEN_Z, mp.Hz)
    source = mp.EigenModeSource(mp.GaussianSource(frequency=frequency, fwidth=.16, cutoff=5),
                                center=mp.Vector3(-3, 0), size=mp.Vector3(0, 8), direction=mp.X,
                                eig_band=1, eig_parity=parity, eig_match_freq=True, eig_resolution=resolution)
    geometry = [mp.Block(center=mp.Vector3(), size=mp.Vector3(mp.inf, 1, mp.inf), material=mp.Medium(index=2))]
    sim = mp.Simulation(cell_size=mp.Vector3(10, 10), resolution=resolution, geometry=geometry, sources=[source],
                        default_material=mp.Medium(index=1.44), boundary_layers=[mp.PML(1)])
    modes, points = [], []
    for x in (-1, 1):
        modes.append(sim.add_mode_monitor([frequency], mp.ModeRegion(center=mp.Vector3(x, 0), size=mp.Vector3(0, 8))))
        points.append(sim.add_dft_fields([component], [frequency], center=mp.Vector3(x, 0), size=mp.Vector3(), yee_grid=False))
    start = time.perf_counter()
    values, times = [], []
    for step in (90, 30):
        if not values:
            sim.run(until_after_sources=step)
        else:
            sim.run(until=step)
        times.append(sim.meep_time())
        projected = [sim.get_eigenmode_coefficients(p, [1], eig_parity=parity, direction=mp.X,
                                                     eig_resolution=resolution, eig_tolerance=1e-11).alpha[0, 0] for p in modes]
        center = [np.asarray(sim.get_dft_array(p, component, 0)).item() for p in points]
        values.append((projected, center))
    wall = time.perf_counter() - start
    sim.reset_meep()
    coefficients = np.array([v[0] for v in values])
    center = np.array([v[1] for v in values])
    through = coefficients[:, 1, 0] / coefficients[:, 0, 0]
    physical = center[:, 1] / center[:, 0]
    beta_L = 2 * np.pi * neff / 1.55 * 2
    phase = float(np.angle(through[-1] * np.exp(-1j * beta_L)))
    point_phase = float(np.angle(physical[-1] * np.exp(-1j * beta_L)))
    file = directory / (polarization + '-r' + str(resolution) + '.npz')
    np.savez_compressed(file, monitor_x_um=[-1., 1.], wavelength_um=1.55, resolution=resolution,
                        time_um_over_c=times, forward_backward_coefficients=coefficients, center_dft=center)
    return dict(polarization=polarization,resolution=resolution,meep=mp.__version__,native_seconds=wall,
                mpb_neff=neff,phase_prediction_rad_unwrapped=float(beta_L),forward_real=float(through[-1].real),
                forward_imag=float(through[-1].imag),power_ratio=float(abs(through[-1])**2),
                phase_error_rad=phase,center_phase_error_rad=point_phase,late_complex_change=float(abs(through[1]-through[0])),
                center_late_change=float(abs(physical[1]-physical[0])),times_um_over_c=times,
                through_minus_center_rad=float(np.angle(through[-1]/physical[-1])),sha256=hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path);parser.add_argument('mpb_receipt',type=Path);parser.add_argument('receipt',type=Path)
    args=parser.parse_args();args.directory.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.mpb_receipt.read_bytes())
    fine={row['polarization']:row['neff'][-1][0] for row in data['rows'] if row['resolution']==96}
    rows=[]
    for pol in ('TE','TM'):
        for resolution in (24,48):
            row=measure(resolution,pol,args.directory,fine[pol]);print(row,flush=True);rows.append(row)
    limits=json.loads((Path(__file__).resolve().parents[1]/'docs/verification/slab-modes-fdtd-protocol.json').read_bytes())['gates']
    passed=all(abs(r['power_ratio']-1)<limits['finest_forward_modal_power_ratio_error'] and abs(r['phase_error_rad'])<limits['finest_phase_error_rad_vs_MPB_beta_times_2um'] and abs(r['center_phase_error_rad'])<limits['finest_independent_center_field_phase_error_rad'] and r['late_complex_change']<limits['late_complex_ratio_change'] for r in rows if r['resolution']==48)
    args.receipt.write_text(json.dumps(dict(protocol='slab-modes-fdtd-protocol.json',rows=rows,finest_pass=passed,scope='Uniform guide, two transverse ports separated by 2 µm, independent native time-domain propagation.'),indent=2,allow_nan=False)+chr(10))
