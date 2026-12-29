from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scripts.check_meep_scale import inspect


class Scale(TestCase):
    def test_upstream_drive_is_insufficient(self):
        x = (np.arange(160)-79.5)/20
        ey = np.broadcast_to((x<0).astype(float)[:,None,None], (160,)*3)
        with patch.object(np, "load", side_effect=[x,x,x,ey,ey]):
            with self.assertRaisesRegex(ValueError, "dark output"):
                inspect(Path("."))
