"""MOVED to `hyppm.inference.sampler_premise_posterior` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.sampler_premise_posterior` directly in new code. `import sampler_premise_posterior` returns that very
module object (so attribute patches like `sampler_premise_posterior.X = ...` still reach it), and `python sampler_premise_posterior.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.sampler_premise_posterior", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.sampler_premise_posterior")
