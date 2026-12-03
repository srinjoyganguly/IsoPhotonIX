"""Run the pinned public SiEPIC EBeam rule deck in a local KLayout batch process."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

DECK = "examples/ebeam-public/SiEPIC_EBeam_DRC.lydrc"
DECK_SHA256 = "341bdbd7c2aa3d67643e1f549a1c6162fdf153ed4831fe2437078b653ccab38b"
UPSTREAM = "https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/363fbb52eefa8669100499ab531d3fe7befc4867/klayout/EBeam/drc/SiEPIC_EBeam_DRC.lydrc"
CATEGORIES = ("Boundary","Si_width","Si_space","SiN_width","SiN_space","M1_width","M1_space",
              "M2_width","M2_space","MLOpen_width","MLOpen_space","M2_M1_overlap","DT_Metal_separation")
LIMIT = 4 * 1024**2


def executable():
    custom=os.environ.get("ISOPHOTONIX_KLAYOUT")
    if custom:
        selected=shutil.which(custom)
        if selected:
            return str(Path(selected).resolve())
        raise ValueError("The configured ISOPHOTONIX_KLAYOUT executable is unavailable.")
    for name in ("klayout", "klayout_app", "klayout_app.exe"):
        if selected:=shutil.which(name):
            return selected
    if os.name=="nt" and os.environ.get("APPDATA"):
        candidate=Path(os.environ["APPDATA"])/"KLayout/klayout_app.exe"
    elif sys.platform=="linux" and os.environ.get("WSL_DISTRO_NAME") and shutil.which("cmd.exe") and shutil.which("wslpath"):
        # Query only the current Windows user's standard application directory.
        query=subprocess.run(["cmd.exe","/d","/c","echo","%APPDATA%"],stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL,timeout=8,check=False)
        result=query.stdout.decode(errors="replace").strip()
        if not result or query.returncode:
            raise ValueError("Set ISOPHOTONIX_KLAYOUT to the installed KLayout batch executable.")
        candidate=Path(subprocess.check_output(["wslpath","-u",result],text=True,timeout=8).strip())/"KLayout/klayout_app.exe"
    else:
        candidate=None
    if candidate and candidate.is_file():
        return str(candidate)
    raise ValueError("Install the local KLayout application or set ISOPHOTONIX_KLAYOUT to its executable.")


def report_xml(payload):
    root=ET.fromstring(payload)
    if root.tag!="report-database" or root.findtext("description")!="SiEPIC-EBeam-PDK DRC":
        raise ValueError("KLayout did not return the registered public rule report.")
    names=[node.findtext("name") for node in root.findall("categories/category")]
    if len(names)!=len(CATEGORIES) or set(names)!=set(CATEGORIES):
        raise ValueError("The native public rule categories changed.")
    counts=dict.fromkeys(CATEGORIES,0)
    examples=[]
    for item in root.findall("items/item"):
        category=item.findtext("category")
        multiplicity=int(item.findtext("multiplicity","1"))
        if category not in counts or multiplicity<1:
            raise ValueError("Unrecognized native DRC marker.")
        counts[category]+=multiplicity
        if len(examples)<250:
            examples.append(dict(category=category,cell=item.findtext("cell"),
                                 geometry=[v.text for v in item.findall("values/value")],multiplicity=multiplicity))
    return dict(top_cell=root.findtext("top-cell"),categories=counts,markers=examples,total_markers=sum(counts.values()))


def check(mask, top_cell=None, *, deck_path=None):
    if len(mask)>LIMIT or not mask.startswith((bytes.fromhex("00060002"),b"%SEMI-OASIS\r\n")):
        raise ValueError("Supply a native GDSII or OASIS mask of at most 4 MiB.")
    if top_cell is not None and (not isinstance(top_cell,str) or not top_cell.strip() or len(top_cell)>128
                                 or any(ord(ch)<32 for ch in top_cell)):
        raise ValueError("Specify a printable native top-cell name up to 128 characters.")
    if deck_path is None:
        deck_path=Path(__file__).resolve().parents[1]/DECK
    original=Path(deck_path).read_bytes()
    if hashlib.sha256(original).hexdigest()!=DECK_SHA256:
        raise ValueError("The installed public EBeam deck differs from its verified original.")
    program=executable()
    cross_windows=os.name!="nt" and program.lower().endswith(".exe")
    def native(path):
        return subprocess.check_output(["wslpath","-w",str(path)],text=True,timeout=8).strip() if cross_windows else str(path)
    macro=ET.fromstring(original)
    source=macro.find("text")
    header='report("SiEPIC-EBeam-PDK DRC")'
    if source is None or source.text.count(header)!=1:
        raise ValueError("The registered KLayout batch interface changed.")
    source.text=source.text.replace(header, ('source($mask_input, $mask_top)' if top_cell else 'source($mask_input)')
                      +'\nreport("SiEPIC-EBeam-PDK DRC", $report_file)\nFile.write($version_file, RBA::Application.instance.version)')
    with TemporaryDirectory(prefix="isophotonix-ebeam-") as directory:
        root=Path(directory).resolve()
        layout=root/("mask.oas" if mask.startswith(b"%SEMI-OASIS") else "mask.gds")
        layout.write_bytes(mask)
        run=root/"batch.lydrc";report=root/"report.lyrdb";version=root/"version.txt"
        ET.ElementTree(macro).write(run,encoding="utf-8",xml_declaration=True)
        args=[program,"-b","-r",native(run),"-rd","mask_input="+native(layout),
              "-rd","report_file="+native(report),"-rd","version_file="+native(version)]
        if top_cell:args.extend(["-rd","mask_top="+top_cell])
        try:
            status=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120,check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("The local KLayout public-deck run exceeded 120 seconds.") from exc
        if status.returncode or not report.is_file() or not version.is_file():
            raise ValueError("KLayout could not run the public deck. Check the mask and selected top cell.")
        if report.stat().st_size>32*1024**2:
            raise ValueError("The native report exceeds 32 MiB. Use KLayout to inspect the complete mask.")
        data=report_xml(report.read_bytes())
        if not data["top_cell"] or (top_cell is not None and data["top_cell"]!=top_cell):
            raise ValueError("KLayout measured a different top cell.")
        return dict(schema="isophotonix-public-ebeam-drc-v1",status="pass" if not data["total_markers"] else "fail",
                    engine="KLayout",version=version.read_text().strip(),format=layout.suffix[1:],
                    mask_sha256=hashlib.sha256(mask).hexdigest(),deck_sha256=DECK_SHA256,upstream=UPSTREAM,
                    scope="Public SiEPIC EBeam rule deck. Foundry acceptance depends on the fabrication provider.",**data)
