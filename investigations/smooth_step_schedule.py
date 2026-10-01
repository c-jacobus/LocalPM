"""MOVED to `hyppm.inference.smooth_step_schedule` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.smooth_step_schedule` directly in new code. `import smooth_step_schedule` returns that very
module object (so attribute patches like `smooth_step_schedule.X = ...` still reach it), and `python smooth_step_schedule.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.smooth_step_schedule", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.smooth_step_schedule")
