"""Make the repo root importable when pytest is run as a console script.

`python -m pytest` puts the cwd on sys.path; the `pytest` executable does not.
CI runs `pytest -q tests`, so we add the root explicitly.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
