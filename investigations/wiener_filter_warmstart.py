"""MOVED to `hyppm.inference.wiener_filter_warmstart` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.wiener_filter_warmstart` directly in new code. `import wiener_filter_warmstart` returns that very
module object (so attribute patches like `wiener_filter_warmstart.X = ...` still reach it), and `python wiener_filter_warmstart.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.wiener_filter_warmstart", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.wiener_filter_warmstart")
