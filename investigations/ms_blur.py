"""MOVED to `hyppm.inference.ms_blur` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.ms_blur` directly in new code. `import ms_blur` returns that very
module object (so attribute patches like `ms_blur.X = ...` still reach it), and `python ms_blur.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.ms_blur", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.ms_blur")
