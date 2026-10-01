"""MOVED to `hyppm.lightcone.probe_fisher` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.lightcone.probe_fisher` directly in new code. `import probe_fisher` returns that very
module object (so attribute patches like `probe_fisher.X = ...` still reach it), and `python probe_fisher.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.lightcone.probe_fisher", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.lightcone.probe_fisher")
