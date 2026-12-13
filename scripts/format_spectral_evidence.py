"""Lossless, human-readable layout for long numerical JSON vectors."""
import json


def readable_spectral_json(document):
    """Group native sample vectors, retaining every scalar and every field in the receipt."""
    import re

    pretty = json.dumps(document, indent=2, allow_nan=False)
    scalar_lines = re.compile(r'\[\n(?P<indent> +)(?:[-+.0-9eE]+|true|false|null)(?:,\n +(?:[-+.0-9eE]+|true|false|null))*\n *\]')

    def rearrange(match):
        indent = match['indent']
        values = [line.strip().rstrip(',') for line in match[0].splitlines()[1:-1]]
        if len(values) <= 10:
            return '[' + ', '.join(values) + ']'
        lines = [indent + ', '.join(values[j:j+10]) for j in range(0,len(values),10)]
        return '[\n' + ',\n'.join(lines) + '\n' + indent[:-2] + ']'

    return scalar_lines.sub(rearrange, pretty) + '\n'



def historical_bytes(path, record):
    """Restore and authenticate the exact historical serialization of a stored spectrum."""
    import gzip
    import hashlib

    # An altered unpacked copy must still fail even when a valid archive is present.
    try:
        current = path.read_bytes()
    except FileNotFoundError:
        with gzip.open(path.with_suffix(path.suffix + ".gz"), "rb") as source:
            current = source.read(record["stored_bytes"] + 1)
    if len(current) != record["stored_bytes"] or hashlib.sha256(current).hexdigest() != record["stored_sha256"]:
        raise ValueError(f"Stored spectrum does not match its published identity: {path.name}")
    original = (json.dumps(json.loads(current), indent=2, allow_nan=False) + "\n").encode()
    if len(original) != record["original_bytes"] or hashlib.sha256(original).hexdigest() != record["original_sha256"]:
        raise ValueError(f"Historical bytes could not be reproduced: {path.name}")
    return original


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true", help="verify stored and historical hashes for every registered spectrum")
    group.add_argument("--restore", metavar="FILENAME", help="write one original numerical report with both SHA-256 identities checked")
    parser.add_argument("--output", type=Path, help="new file for the original historical bytes")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1] / "docs/verification"
    rows = {r["path"]: r for r in json.loads((base / "numerical-vector-format.json").read_bytes())["files"]}
    if args.verify:
        if args.output:
            parser.error("--output is used with --restore")
        for name, row in rows.items():
            historical_bytes(base / name, row)
        print(f"Verified both identities for {len(rows)} numerical reports.")
    else:
        if args.restore not in rows or args.output is None:
            parser.error("choose a registered filename and a new --output path")
        content = historical_bytes(base / args.restore, rows[args.restore])
        with args.output.open("xb") as output:
            output.write(content)


if __name__ == "__main__":
    main()
