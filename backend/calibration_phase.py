"""Export plane-registered complex measurements and their original phase validity masks."""
import csv
import gzip
import hashlib
from pathlib import Path
import io
import math


PACKED_PHASE = {
    "v014-ring-phase-baseline.json": [
        314435,
        "f4a79cae2c6f44f7ec9c913dd8826e21ec43e42e05b31cea3069115da0c5291d"
    ],
    "v014-ring-phase-wall-r16-t6000.json": [
        153786,
        "48aae5f905518b2d250c465df172bb8a1d66f49f3ed8c799c60828c91e13e160"
    ],
    "v014-ring-phase-tidy3d.json": [
        160875,
        "df3c6580749cdf6c5fd4f075d809bbe0b888bedf68c9b645ac0117d4ca6a5a48"
    ],
    "v014-ring-phase-reciprocal.json": [
        331684,
        "c82f991c14437228283999bc449f314cbbfb7256620421be31e959621cf1501a"
    ],
    "v014-ring-phase-wall.json": [
        316005,
        "de429e1542943b03aa65108cf442731ce42a3854ec4372d79e5c900ffcabf94f"
    ]
}


def phase_bytes(path):
    """Read the original signed report, checking the inflated bytes against their acquisition."""
    path = Path(path)
    if path.name not in PACKED_PHASE:
        return path.read_bytes()
    size, expected = PACKED_PHASE[path.name]
    packed=path.with_suffix(".json.gz")
    source=gzip.open(packed,"rb") if packed.is_file() else path.open("rb")
    with source as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("The historical circuit phase report differs from its recorded source.")
    return data


def registered_csv(study):
    ports={'ring':('reflection','through','drop','add_side'),'grating':('reflection','guide')}[study['component']]
    stream=io.StringIO(newline='')
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(('vendor_geometry','mesh_cells_per_um','native_arrays_sha256','basis','wavelength_um','port',
                     'real','imag','power_fraction','native_spectrum_valid','phase_reportable','phase_rad',
                     'signed_phase_minus_vendor_rad'))
    for s in study['native_samples']:
        sources=[('frequency-specific',s['registered_complex_s_real'],s['registered_complex_s_imag'],s['valid_bins'],s['phase_ok'],None)]
        central=s.get('single_central_basis_band')
        if central:
            sources.append(('single central mode',central['registered_native_real'],central['registered_native_imag'],
                            central['native_valid_bins'],central['native_phase_ok'],central['signed_native_minus_vendor_phase_rad']))
        for basis,reals,imags,valid_bins,phases,residuals in sources:
            for i,(wave,valid,real,imag,usable) in enumerate(zip(s['wavelength_um'],valid_bins,reals,imags,phases,strict=True)):
                for j,(port,re,im,allowed) in enumerate(zip(ports,real,imag,usable,strict=True)):
                    allowed=bool(valid and allowed and math.hypot(re,im)>=study['amplitude_floor'])
                    residual=residuals[i][j] if allowed and residuals is not None else None
                    writer.writerow((study['vendor'],s['resolution'],s['arrays_sha256'],basis,wave,port,
                                     re,im,re*re+im*im,bool(valid),allowed,math.atan2(im,re) if allowed else None,residual))
    return stream.getvalue()
