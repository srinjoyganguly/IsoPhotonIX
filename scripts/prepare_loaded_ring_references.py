"""Prepare the two exact public Ansys inputs for the full-ring registration study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/verification/isolated-ring-vendor-references.json"
NAMES = {"project":"ansys-loaded-ring.fsp", "s_parameters":"ansys-four-port.txt"}


def verify_file(path, expected):
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"The byte count of {path} differs from the published fixture.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"The SHA-256 of {path} differs from the registered original.")
    return digest


def prepare(directory, verify_only=False):
    references = json.loads(MANIFEST.read_bytes())["files_fetched_and_verified"]
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    for source,name in NAMES.items():
        expected = references[source]
        target = directory/name
        if not target.exists() and not verify_only:
            request = Request(expected["url"],headers={"User-Agent":"IsoPhotonIX research example reproduction"})
            with tempfile.NamedTemporaryFile(dir=directory,prefix=".ansys-reference-") as temp:
                with urlopen(request,timeout=30) as response:
                    remaining = expected["bytes"]
                    while remaining:
                        chunk = response.read(min(65536,remaining))
                        if not chunk:
                            break
                        temp.write(chunk)
                        remaining -= len(chunk)
                    if response.read(1):
                        raise ValueError("Official download is larger than the registered source.")
                temp.flush()
                verify_file(Path(temp.name),expected)
                # An existing file always wins, including another concurrent verified download.
                try:
                    os.link(temp.name,target)
                except FileExistsError:
                    pass
        print(verify_file(target,expected),name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--verify-only",action="store_true",help="Use the existing files entirely offline.")
    args=cli.parse_args()
    prepare(args.directory,args.verify_only)
