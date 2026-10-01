"""MOVED to `hyppm.lightcone.prof` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.lightcone.prof` directly in new code. `import prof` returns that very
module object (so attribute patches like `prof.X = ...` still reach it), and `python prof.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.lightcone.prof", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.lightcone.prof")
