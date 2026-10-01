"""MOVED to `hyppm.inference.heft_operators_jax` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.heft_operators_jax` directly in new code. `import heft_operators_jax` returns that very
module object (so attribute patches like `heft_operators_jax.X = ...` still reach it), and `python heft_operators_jax.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.heft_operators_jax", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.heft_operators_jax")
