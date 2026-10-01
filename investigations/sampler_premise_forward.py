"""MOVED to `hyppm.inference.sampler_premise_forward` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.sampler_premise_forward` directly in new code. `import sampler_premise_forward` returns that very
module object (so attribute patches like `sampler_premise_forward.X = ...` still reach it), and `python sampler_premise_forward.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.sampler_premise_forward", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.sampler_premise_forward")
