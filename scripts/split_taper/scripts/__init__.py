"""Route only the registered taper dispatcher locally, all workers to the checkout."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2]))
