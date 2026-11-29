from . import operators, hyperbolic, forcesplit, driver, diagnostics
from . import jaxcache as _jaxcache

_jaxcache.install()  # Triton kernels: no source locations in the compile-cache key (hyppm/jaxcache.py)

# `paint`, `paint_scatter` and `dispersion` (the promoted RSD painting layer) are deliberately
# NOT imported here. The force solve must not acquire a dependency on the painting layer -- Gate
# Q6 captures `hyperbolic.step`/`operators.apply_laplacian` BEFORE importing them and asserts a
# 0.0 drift after, and that check is only meaningful if `import hyppm` has not already pulled
# them in. Import them explicitly: `from hyppm import paint`.
__all__ = ["operators", "hyperbolic", "forcesplit", "driver", "diagnostics"]
