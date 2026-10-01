"""MOVED to `hyppm.inference.ladder_schedule` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.ladder_schedule` directly in new code. `import ladder_schedule` returns that very
module object (so attribute patches like `ladder_schedule.X = ...` still reach it), and `python ladder_schedule.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.ladder_schedule", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.ladder_schedule")
