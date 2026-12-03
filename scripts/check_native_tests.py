"""Run the controller's native-only skipped tests in an explicitly selected worker.

First save the verbose controller unittest log. Use --list to inspect the selection.
Execute this script with the registered worker Python, keeping its native modules
ahead of the controller's site-packages. The script never provisions an environment.
"""
import argparse
import os
from pathlib import Path
import re
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--worker', choices=('meep', 'fdtdx', 'gds'), required=True)
    parser.add_argument('--controller-site', type=Path, required=True)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    controller_site = args.controller_site.resolve()
    if not controller_site.is_dir():
        parser.error('The controller site-packages directory does not exist.')
    text = args.log.read_text()
    # unittest represents a skipped whole module by a loader placeholder.
    # Import the actual module in the worker so all of its tests execute.
    cases = re.findall(r"\((?:unittest\.loader\.ModuleSkipped\.)?(test_[^)]+)\) \.\.\. skipped '([^']+)'", text)
    total = re.search(r'OK \(skipped=(\d+)\)', text)
    if not total or len(cases) != int(total[1]):
        parser.error('Supply the complete successful verbose unittest log with native skips.')
    selected = []
    for case, reason in cases:
        if 'gdstk/klayout' in reason.lower():
            worker = 'gds'
        elif 'meep' in case.split('.')[0].lower() or 'meep' in reason.lower():
            worker = 'meep'
        elif any(token in reason.lower() for token in ('scipy', 'fdtdx', 'numerical environment', 'scientific worker')):
            worker = 'fdtdx'
        else:
            parser.error('Review new skip reason for ' + case + ': ' + reason)
        if worker == args.worker:
            selected.append(case)
    if args.list:
        print('\n'.join(selected))
        return
    if not selected:
        parser.error('No matching native tests.')
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root/'src'), str(root/'tests')]
    sys.path.append(str(controller_site))
    if args.worker == 'fdtdx':
        os.environ['JAX_PLATFORMS'] = 'cpu'
    suite = unittest.defaultTestLoader.loadTestsFromNames(selected)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
