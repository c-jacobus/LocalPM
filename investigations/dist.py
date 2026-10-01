"""MOVED to `hyppm.lightcone.dist` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.lightcone.dist` directly in new code. `import dist` returns that very
module object (so attribute patches like `dist.X = ...` still reach it), and `python dist.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.lightcone.dist", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.lightcone.dist")
