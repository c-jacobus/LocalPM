"""MOVED to `hyppm.inference.ms_msl_analysis` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.ms_msl_analysis` directly in new code. `import ms_msl_analysis` returns that very
module object (so attribute patches like `ms_msl_analysis.X = ...` still reach it), and `python ms_msl_analysis.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.ms_msl_analysis", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.ms_msl_analysis")
