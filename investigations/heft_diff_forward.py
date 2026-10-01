"""MOVED to `hyppm.inference.heft_diff_forward` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.heft_diff_forward` directly in new code. `import heft_diff_forward` returns that very
module object (so attribute patches like `heft_diff_forward.X = ...` still reach it), and `python heft_diff_forward.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.heft_diff_forward", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.heft_diff_forward")
