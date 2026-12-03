"""Portable acquisition and measured guide-phase evidence for the hierarchical circuit."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .reproduce import _cell, _notebook

ROOT = Path(__file__).resolve().parents[1]
BASE = "examples/hierarchical-coupler/"
PROOF = "docs/verification/"
SOURCES = ("backend/__init__.py","scripts/measure_circuit_lead_phase.py",
           "scripts/calibrate_multiport.py","scripts/calibration_checkpoint.py","backend/calibrated_geometry.py",
           "scripts/qualify_circuit_lead_phase.py")


def measurement():
    result = json.loads((ROOT / PROOF / "hierarchy-travelling-phase.json").read_bytes())
    model = (ROOT / BASE / "lead-model.json").read_bytes()
    protocol = (ROOT / PROOF / "hierarchy-travelling-phase-protocol.json").read_bytes()
    if result["protocol_sha256"] != sha256(protocol).hexdigest() or not all(
        s["model_sha256"] == sha256(model).hexdigest() for s in result["stages"]
    ):
        raise ValueError("The measured waveguide differs from the bundled protocol or geometry.")
    dispersion = json.loads((ROOT / PROOF / 'hierarchy-longitudinal-yee.json').read_bytes())
    protocol = (ROOT / PROOF / 'hierarchy-longitudinal-yee-protocol.json').read_bytes()
    if sha256(protocol).hexdigest() != dispersion['protocol_sha256']:
        raise ValueError('The longitudinal comparison differs from its registered physical controls.')
    bloch = json.loads((ROOT / PROOF / "circuit-bloch-comparison.json").read_bytes())
    native = (ROOT / PROOF / "circuit-bloch-native-frequencies.json.gz").read_bytes()
    if (sha256(native).hexdigest() != bloch["native_receipt_archive_sha256"]
            or sha256((ROOT / PROOF / "hierarchy-travelling-phase.json").read_bytes()).hexdigest() != bloch["travelling_receipt_sha256"]):
        raise ValueError("The periodic-cell evidence differs from its native measurements or travelling reference.")
    vertical = json.loads((ROOT / PROOF / "circuit-bloch-vertical-comparison.json").read_bytes())
    if (sha256((ROOT / PROOF / "circuit-bloch-vertical-native.json.gz").read_bytes()).hexdigest() != vertical["native_receipts_sha256"]
            or sha256((ROOT / PROOF / "circuit-bloch-comparison.json").read_bytes()).hexdigest() != vertical["lateral_record_sha256"]):
        raise ValueError("The vertical comparison differs from its native controls or baseline.")
    return {**result, 'longitudinal_dispersion': dispersion, 'bloch_comparison': bloch,
            'vertical_comparison': vertical}


def terminal_measurement():
    evidence=json.loads((ROOT / PROOF / 'hierarchy-straight-referenced.json').read_bytes())
    protocol=(ROOT / PROOF / 'hierarchy-straight-referenced-protocol.json').read_bytes()
    if evidence['protocol_sha256'] != sha256(protocol).hexdigest():
        raise ValueError('The measured terminals differ from the registered circuit experiment.')
    return evidence


def bundle():
    reference = measurement()
    seal = json.loads((ROOT / BASE / "lead-source-sha256.json").read_bytes())
    if set(seal) != set(SOURCES):
        raise ValueError("The acquisition source inventory changed.")
    files = {name: (ROOT / name).read_bytes() for name in SOURCES}
    if any(sha256(body).hexdigest() != seal[name] for name,body in files.items()):
        raise ValueError("A numerical source differs from the measured acquisition.")
    files.update({
        "scripts/__init__.py": b"",
        "longitudinal-protocol.json": (ROOT / PROOF / "hierarchy-longitudinal-yee-protocol.json").read_bytes(),
        "model.json": (ROOT / BASE / "lead-model.json").read_bytes(),
        "design.gds": (ROOT / BASE / "design.gds").read_bytes(),
        "reference.json": json.dumps(reference,indent=2,allow_nan=False).encode(),
        "protocol.json": (ROOT / PROOF / "hierarchy-travelling-phase-protocol.json").read_bytes(),
        "run.py": (ROOT / BASE / "replay-lead.py").read_bytes(),
        "compare.py": (ROOT / BASE / "compare-lead.py").read_bytes(),
        "environment-meep-linux-64.lock": (ROOT / "environment-meep-linux-64.lock").read_bytes(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "MEEP-GPL-2.0.txt": (ROOT / "docs/licenses/MEEP-GPL-2.0.txt").read_bytes(),
        "MPB-GPL-2.0.txt": (ROOT / "docs/licenses/MPB-GPL-2.0.txt").read_bytes(),
    })
    text = ("Run python run.py or execute guide-phase.ipynb from this extracted directory. "
            "The default reproduces the measured 16-cell upper-left launch in real 3D Meep. "
            "Choose a registered mesh, launch and fresh output directory to repeat a different observation. "
            "Use the supplied Linux Meep lock or select the native interpreter with MEEP_PYTHON. "
            "Each run acquires complex electric and magnetic fields at two times and measures three signed "
            "mode planes. The output includes physical coordinates, all numerical arrays and a comparison "
            "with the measured reference. CPU wall times depend on the host.")
    code = ("import os, subprocess, sys\nfrom pathlib import Path\n\n"
            "mesh = 16\nlaunch = 'left_upper'\noutput = Path('notebook-measurement')\n"
            "subprocess.run([sys.executable, 'run.py', '--mesh', str(mesh), '--launch', launch, "
            "'--output', str(output)], check=True)\n"
            "print((output / f'r{mesh}-{launch}-comparison.json').read_text())")
    files["guide-phase.ipynb"] = _notebook([_cell("markdown","# Travelling phase in a finite-height circuit lead\n\n"+text,"scope"),
                                            _cell("code",code,"acquire")])
    files["terminal-measurement.json"] = json.dumps(terminal_measurement(),indent=2,allow_nan=False).encode()
    files["review-terminal.py"] = (ROOT / BASE / "review-terminal-phase.py").read_bytes()
    terminal_code = ("import subprocess, sys, json\nfrom pathlib import Path\n"
                     "subprocess.run([sys.executable, 'review-terminal.py'], check=True)\n"
                     "json.loads(Path('terminal-recomputed.json').read_text())['summary']")
    files["terminal-phase.ipynb"] = _notebook([_cell("markdown","# Phase relative to a measured straight\n"
        "Recalculate the 48 comparisons from measured signed Meep and FDTDX amplitudes and independently acquired 19 µm straight transfers."
        " The raw phase, relative phase, and original 0.12 rad tolerance are preserved.","scope"),_cell("code",terminal_code,"compare")])
    text += " Run review-terminal.py or terminal-phase.ipynb to recompute the 48 terminal comparisons from the bundled measured amplitudes."
    for name in ("circuit-bloch-cell-protocol.json", "circuit-bloch-homogeneous-holdout.json",
                 "circuit-bloch-comparison.json", "circuit-bloch-native-frequencies.json.gz",
                 "hierarchy-travelling-phase.json", "circuit-bloch-vertical-comparison.json",
                 "circuit-bloch-vertical-protocol.json", "circuit-bloch-vertical-native.json.gz"):
        files[PROOF+name] = (ROOT / PROOF / name).read_bytes()
    for script in ("scripts/measure_circuit_bloch.py", "scripts/review_circuit_bloch.py", "scripts/review_circuit_bloch_vertical.py"):
        files[script] = (ROOT/script).read_bytes()
    files["replay-bloch.py"] = (ROOT / BASE / "replay-bloch.py").read_bytes()
    bloch_text = ("Run replay-bloch.py or bloch-guide.ipynb to launch an independent fixed-wavevector "
                  "3D Meep calculation. It saves signed time traces, the local vector field plane, and "
                  "a frequency and mode comparison against one of 33 measured native controls. "
                  "Select a fresh output directory, one registered mesh and the nominal or translated rail. "
                  "The original native per-case field hashes, measured frequencies, and failed homogeneous "
                  "controls are in docs/verification/circuit-bloch-native-frequencies.json.gz.")
    bloch_code = ("import json, subprocess, sys\nfrom pathlib import Path\n"
                  "output = Path('bloch-notebook-measurement')\n"
                  "subprocess.run([sys.executable, 'replay-bloch.py', '--mesh', '20', '--role', 'shifted', "
                  "'--output', str(output)], check=True)\n"
                  "json.loads((output / 'comparison.json').read_text())")
    files["bloch-guide.ipynb"] = _notebook([_cell("markdown","# Native periodic guide phase\n\n"+bloch_text,"scope"),
                                            _cell("code",bloch_code,"replay")])
    text += " " + bloch_text
    files["README.md"] = (text+"\n").encode()
    files["source-sha256.json"] = json.dumps({p:sha256(b).hexdigest() for p,b in files.items()},indent=2).encode()
    out = BytesIO()
    with ZipFile(out,"w",ZIP_DEFLATED) as archive:
        for name,body in files.items():
            archive.writestr(name,body)
    return out.getvalue()
