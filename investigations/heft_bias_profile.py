"""MOVED to `hyppm.inference.heft_bias_profile` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.heft_bias_profile` directly in new code. `import heft_bias_profile` returns that very
module object (so attribute patches like `heft_bias_profile.X = ...` still reach it), and `python heft_bias_profile.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.heft_bias_profile", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.heft_bias_profile")
