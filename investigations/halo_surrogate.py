"""MOVED to `hyppm.tracer.halo_surrogate` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.tracer.halo_surrogate` directly in new code. `import halo_surrogate` returns that very
module object (so attribute patches like `halo_surrogate.X = ...` still reach it), and `python halo_surrogate.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.tracer.halo_surrogate", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.tracer.halo_surrogate")
