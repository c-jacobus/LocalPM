"""MOVED to `hyppm.ic.local_2lpt` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.ic.local_2lpt` directly in new code. `import local_2lpt` returns that very
module object (so attribute patches like `local_2lpt.X = ...` still reach it), and `python local_2lpt.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.ic.local_2lpt", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.ic.local_2lpt")
