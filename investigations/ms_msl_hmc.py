"""MOVED to `hyppm.inference.ms_msl_hmc` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.ms_msl_hmc` directly in new code. `import ms_msl_hmc` returns that very
module object (so attribute patches like `ms_msl_hmc.X = ...` still reach it), and `python ms_msl_hmc.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.ms_msl_hmc", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.ms_msl_hmc")
