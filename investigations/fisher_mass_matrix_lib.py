"""MOVED to `hyppm.inference.fisher_mass_matrix_lib` (promoted into hyppm, 2026-10-01).

Compatibility alias only -- import `hyppm.inference.fisher_mass_matrix_lib` directly in new code. `import fisher_mass_matrix_lib` returns that very
module object (so attribute patches like `fisher_mass_matrix_lib.X = ...` still reach it), and `python fisher_mass_matrix_lib.py ...`
runs its command-line entry point unchanged.
"""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("hyppm.inference.fisher_mass_matrix_lib", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("hyppm.inference.fisher_mass_matrix_lib")
