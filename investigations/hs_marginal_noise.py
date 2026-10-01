"""MOVED to `hyppm.tracer.hs_marginal_noise` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.tracer.hs_marginal_noise` directly in new code. `import hs_marginal_noise` returns that very
module object (so attribute patches like `hs_marginal_noise.X = ...` still reach it), and `python hs_marginal_noise.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.tracer.hs_marginal_noise", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.tracer.hs_marginal_noise")
