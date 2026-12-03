"""Portable local Python and Jupyter replay of a measured SiEPIC EBeam mask check."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import public_mask_rules as rules
from .reproduce import _cell, _notebook


def bundle(mask, report):
    base=Path(__file__).resolve().parents[1]
    if report["mask_sha256"]!=hashlib.sha256(mask).hexdigest() or report["deck_sha256"]!=rules.DECK_SHA256:
        raise ValueError("The mask and native rule report do not match.")
    mask_name="design."+report["format"]
    code='''from pathlib import Path
import json
from public_mask_rules import check

reference=json.loads(Path("reference.json").read_text())
source=Path("design."+reference["format"]).read_bytes()
result=check(source,reference["top_cell"],deck_path=Path("SiEPIC_EBeam_DRC.lydrc"))
if result["mask_sha256"]==reference["mask_sha256"] and result["version"]==reference["version"] and result!=reference:
    raise ValueError("Native results differ from the original report on the same mask and KLayout version.")
Path("calculated.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\\n")
print(result["top_cell"], result["status"], result["total_markers"], "native markers")
'''
    intro=("Run this directory with a local KLayout application and Python 3.11 or later. "
           "Use python run.py or execute public-mask.ipynb from the extracted directory. "
           "Set ISOPHOTONIX_KLAYOUT when the KLayout binary is outside its normal install location. "
           "The original upstream DRC deck and layout are included. For another layout, replace the design file "
           "and update the top cell in reference.json. The report counts all native categories and includes the first 250 marker entries. "
           "The public rule deck is distributed under the MIT license. Fabrication acceptance is determined by the provider. "
           +rules.UPSTREAM)
    items={mask_name:mask,"reference.json":json.dumps(report,indent=2,allow_nan=False).encode(),
           "SiEPIC_EBeam_DRC.lydrc":(base/rules.DECK).read_bytes(),
           "public_mask_rules.py":Path(rules.__file__).read_bytes(),"run.py":code.encode(),
           "public-mask.ipynb":_notebook([_cell("markdown","# Public EBeam rule check\n\n"+intro,"scope"),
                                         _cell("code",code,"public-ebeam")]),
           "README.md":(intro+"\n").encode(),"LICENSE":(base/"LICENSE").read_bytes(),
           "SIEPIC-EBEAM-MIT.txt":(base/"docs/licenses/SIEPIC-EBEAM-MIT.txt").read_bytes()}
    target=BytesIO()
    with ZipFile(target,"w",ZIP_DEFLATED) as archive:
        for name,data in items.items():
            archive.writestr(name,data)
    return target.getvalue()
