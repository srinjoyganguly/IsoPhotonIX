"""Locate controller resources in an installed wheel or in a source checkout."""
from pathlib import Path
import sys


def application_root():
    package = Path(__file__).resolve().parent
    packaged = package / '_app'
    if (packaged / 'backend' / '__init__.py').is_file():
        return packaged
    checkout = package.parents[1]
    if (checkout / 'workbench_build.py').is_file() and (checkout / 'backend' / 'project.py').is_file():
        return checkout
    raise RuntimeError('IsoPhotonIX application resources are missing. Reinstall the wheel or use a complete source checkout.')


def activate_backend():
    root = application_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
