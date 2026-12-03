"""Recreate the measured ring solver archive from the public Git history."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/"docs/verification/ring-baseline-source-index.json"
EXPECTED="72d6e742ba71a5ff2894090834aa81fb823a77a9753c238fc1a4746e19e611eb"


def recover():
    source=json.loads(INDEX.read_bytes())
    if source["expected_archive_sha256"]!=EXPECTED:
        raise ValueError("Unexpected declared baseline.")
    rows=source["files"]
    names=[row["path"] for row in rows]
    if names!=sorted(set(names)) or any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
        raise ValueError("Invalid source member names.")
    output=io.BytesIO()
    manifest=dict(files={},git_head=source["git_head"],scope=source["scope"])
    with ZipFile(output,"w",compression=ZIP_DEFLATED) as archive:
        def add(name,payload):
            member=ZipInfo(name)
            member.create_system=3
            member.external_attr=0o600<<16
            member.compress_type=ZIP_DEFLATED
            archive.writestr(member,payload)
        for row in rows:
            oid=row["git_blob"]
            if not re.fullmatch(r"[0-9a-f]{40}",oid):
                raise ValueError("Invalid baseline Git object.")
            result=subprocess.run(["git","cat-file","blob",oid],cwd=ROOT,capture_output=True)
            if result.returncode:
                raise RuntimeError(f"Missing historic Git object {oid} for {row['path']}. Fetch the full published branch history.")
            sha=hashlib.sha256(result.stdout).hexdigest()
            if sha!=row["sha256"]:raise ValueError(f"Source SHA-256 mismatch for {row['path']}")
            manifest["files"][row["path"]]=sha
            add(row["path"],result.stdout)
        add("frozen-manifest.json",(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode())
    payload=output.getvalue()
    if hashlib.sha256(payload).hexdigest()!=EXPECTED:
        raise ValueError("Recreated archive differs from the pinned native solver. Verify the zlib runtime.")
    return payload


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    data=recover()
    if a.output.exists():
        if a.output.read_bytes()!=data:raise ValueError("A different artifact already occupies the output path.")
    else:
        with a.output.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    print(EXPECTED,a.output.name)
