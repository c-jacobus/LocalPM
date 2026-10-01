"""MOVED to `hyppm.ic.fftfree_ic_chunked` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.ic.fftfree_ic_chunked` directly in new code. `import fftfree_ic_chunked` returns that very
module object (so attribute patches like `fftfree_ic_chunked.X = ...` still reach it), and `python fftfree_ic_chunked.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.ic.fftfree_ic_chunked", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.ic.fftfree_ic_chunked")
