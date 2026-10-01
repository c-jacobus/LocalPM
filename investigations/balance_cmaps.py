"""MOVED to `hyppm.balance_cmaps` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.balance_cmaps` directly in new code. `import balance_cmaps` returns that very
module object (so attribute patches like `balance_cmaps.X = ...` still reach it), and `python balance_cmaps.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.balance_cmaps", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.balance_cmaps")
