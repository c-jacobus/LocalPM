"""MOVED to `hyppm.inference.heft_common` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.heft_common` directly in new code. `import heft_common` returns that very
module object (so attribute patches like `heft_common.X = ...` still reach it), and `python heft_common.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.heft_common", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.heft_common")
