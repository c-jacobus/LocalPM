"""MOVED to `hyppm.lightcone.shard` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.lightcone.shard` directly in new code. `import shard` returns that very
module object (so attribute patches like `shard.X = ...` still reach it), and `python shard.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.lightcone.shard", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.lightcone.shard")
