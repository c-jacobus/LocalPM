"""MOVED to `hyppm.tracer.hs_fisher_narrow` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.tracer.hs_fisher_narrow` directly in new code. `import hs_fisher_narrow` returns that very
module object (so attribute patches like `hs_fisher_narrow.X = ...` still reach it), and `python hs_fisher_narrow.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.tracer.hs_fisher_narrow", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.tracer.hs_fisher_narrow")
