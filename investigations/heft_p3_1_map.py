"""MOVED to `hyppm.inference.heft_p3_1_map` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.heft_p3_1_map` directly in new code. `import heft_p3_1_map` returns that very
module object (so attribute patches like `heft_p3_1_map.X = ...` still reach it), and `python heft_p3_1_map.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.heft_p3_1_map", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.heft_p3_1_map")
