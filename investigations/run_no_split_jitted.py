"""MOVED to `hyppm.run_no_split_jitted` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.run_no_split_jitted` directly in new code. `import run_no_split_jitted` returns that very
module object (so attribute patches like `run_no_split_jitted.X = ...` still reach it), and `python run_no_split_jitted.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.run_no_split_jitted", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.run_no_split_jitted")
