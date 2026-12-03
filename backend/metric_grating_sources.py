"""Restore bounded signed finite-grating acquisition sources for a downloadable local replay."""
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path, PurePosixPath

from .runtime import ROOT

BASE = "examples/metric-gratings"
SHARED = "examples/hierarchical-coupler/gpu-acquisition-sources.json.gz"


def checked_json(path, limit):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or oversized grating acquisition source index.")
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Expanded acquisition source exceeds the registered size.")
    else:
        data = path.read_bytes()
    return json.loads(data)


@lru_cache(maxsize=4)
def restore(case, root=ROOT):
    if case not in ("compact-40",):
        raise ValueError("Unknown measured finite-grating source.")
    index=checked_json(root / BASE / (case + "-members.json"), 28*1024)
    shared=checked_json(root/SHARED, 320*1024)["members"]
    bodies={}
    for segment in index["segments"]:
        if segment not in ("compact-source-1.json.gz","compact-source-2.json.gz","compact-source-3.json.gz"):
            raise ValueError("Unknown finite-grating source segment.")
        blob=checked_json(root/BASE/segment,256*1024)
        if set(bodies).intersection(blob):
            raise ValueError("Duplicated immutable source body.")
        bodies.update(blob)
    files={}
    for name,entry in index["members"].items():
        path=PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.parts[0] not in ("backend","scripts","docs"):
            raise ValueError("Invalid acquisition source member.")
        if entry["bytes"]>100*1024 or len(entry["sha256"])!=64:
            raise ValueError("Unexpected acquisition source size or identity.")
        record=shared.get(name,{})
        text=(record.get("text") if record.get("sha256")==entry["sha256"] else bodies.get(entry["sha256"]))
        if text is None:
            raise ValueError("Missing signed finite-grating source member: "+name)
        data=text.encode("utf-8")
        if len(data)!=entry["bytes"] or sha256(data).hexdigest()!=entry["sha256"]:
            raise ValueError("The immutable grating acquisition source differs: "+name)
        files[name]=data
    if sum(map(len,files.values()))>600*1024:
        raise ValueError("The measured project sources exceed the registered size.")
    return files

def frozen_export(case):
    from scripts.export_metric_grating import archive
    sources={"source/"+name:body for name,body in restore(case).items()}
    acquisition=checked_json(ROOT/BASE/(case+"-export.json"),64*1024)
    shared=checked_json(ROOT/SHARED,320*1024)["members"]
    for name,row in acquisition["members"].items():
        if name not in ("CREDITS.md","LICENSE","README.md","design.json","grating.ipynb","licenses/FDTDX-MIT.txt","requirements.txt","run.py"):
            raise ValueError("Unexpected acquired export member.")
        body=(shared[row["shared"]]["text"] if "shared" in row else row["text"]).encode()
        if len(body)!=row["bytes"] or sha256(body).hexdigest()!=row["sha256"]:
            raise ValueError("Historical replay entry differs: "+name)
        sources[name]=body
    result=archive(sources)
    if sha256(result).hexdigest()!=acquisition["sha256"]:
        raise ValueError("The downloadable replay no longer matches the tested original.")
    return result
