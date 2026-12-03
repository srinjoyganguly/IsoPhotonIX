"""Portable comparison of two recorded material tables and conditional slab absorption."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from . import material_comparison
from .reproduce import _cell, _notebook


def bundle(inputs):
    result=material_comparison.compare_optical_tables(**inputs)
    def encode(value):
        return (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    raw=encode(inputs)
    script="""from pathlib import Path
import hashlib
import json
from material_comparison import compare_optical_tables

source = Path('inputs.json').read_bytes()
report = compare_optical_tables(**json.loads(source))
reference = json.loads(Path('reference.json').read_bytes())
if hashlib.sha256(source).hexdigest() == reference['inputs_sha256'] and report != reference['report']:
    raise ValueError('The result differs from the saved original comparison.')
Path('calculated.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n')
for row in report['rows']:
    print(row['wavelength_um'], row['rounded_k']['joint_interval'], row['film_flux_left']['A'], row['film_flux_right']['A'])
"""
    intro=('Compare source-specific optical constants at their exactly shared vacuum wavelengths. '
           'The table intervals apply the stated absolute and relative extinction tolerances and the printed '
           'rounding increments. They do not estimate experimental uncertainty. The normal-incidence slab '
           'powers are analytic air/film/air predictions for each source. When the original Schinke and Jellison '
           'tables are selected, the report also includes the separately sourced 295 K experimental uncertainty '
           'and a 293 to 303 K sensitivity from Schinke et al. (2015), https://doi.org/10.1063/1.4923379. '
           'Propagated Jellison error limits are from Table 1 (pp. 43–44), '
           'https://doi.org/10.1016/0925-3467(92)90015-F, transcribed by LupoLab at '
           +material_comparison.JELLISON_TRANSCRIPTION+
           '. The confidence level is unspecified. The 800 nm row helped calibrate the oxide correction. '
           'The published-index sensitivity holds a synthetic ellipsometric signal fixed while varying the native '
           'oxide by ±0.02 nm and the incidence by ±0.02 degrees. Raw instrument data were unavailable. '
           'Schinke gives a Tauc fit in this wavelength interval, anchored to ellipsometry and transmission. Edit inputs.json, then run '
           'python compare.py or run compare.ipynb in a Python 3.11 kernel.')
    files={'inputs.json':raw,'reference.json':encode(dict(inputs_sha256=hashlib.sha256(raw).hexdigest(),report=result)),
           'material_comparison.py':Path(material_comparison.__file__).read_bytes(),'compare.py':script.encode(),
           'compare.ipynb':_notebook([_cell('markdown','# Independent optical measurements\n\n'+intro,'scope'),
                                      _cell('code',script,'compare-tables')]),
           'README.md':(intro+'\n').encode(),'LICENSE':(Path(__file__).resolve().parents[1]/'LICENSE').read_bytes()}
    license_file=Path(__file__).resolve().parents[1]/'docs/licenses/REFRACTIVEINDEX-CC0-1.0.txt'
    files['data-license.txt']=license_file.read_bytes()
    output=BytesIO()
    with ZipFile(output,'w',ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
    return output.getvalue()
