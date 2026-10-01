"""MOVED to `hyppm.lightcone.lightcone_mosaic` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.lightcone.lightcone_mosaic` directly in new code. `import lightcone_mosaic` returns that very
module object (so attribute patches like `lightcone_mosaic.X = ...` still reach it), and `python lightcone_mosaic.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.lightcone.lightcone_mosaic", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.lightcone.lightcone_mosaic")
