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


