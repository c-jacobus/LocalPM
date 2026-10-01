"""The shared multigrid (hyppm/mg.py) reproduces the IC coarse level's original periodic V-cycle
bit for bit, and its Dirichlet mode is a symmetric, convergent solver (dot-product and residual)."""
import importlib.util
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from hyppm import mg  # noqa: E402
from hyppm.ic import multilevel as ml  # noqa: E402

_ORIG = os.path.join(os.path.dirname(__file__), "data", "multilevel_before_mg.py")


def _orig_vcycle():
    spec = importlib.util.spec_from_file_location("ml_orig", _ORIG)
    m = importlib.util.module_from_spec(spec)
    sys.modules["ml_orig"] = m                   # dataclasses resolve the module by name
    spec.loader.exec_module(m)
    return m


def test_periodic_bit_identical():
    m0 = _orig_vcycle()
    taps, _ = ml.lap1d_bandopt(0.8 * onp.pi, 6)
    f = jax.random.normal(jax.random.PRNGKey(1), (32,) * 3, jnp.float64)
    for b in (1e-4, 0.3):
        a = m0.mg_apply(f, b, 7.8125, taps, 3)
        c = ml.mg_apply(f, b, 7.8125, taps, 3)
        assert float(jnp.max(jnp.abs(a - c))) == 0.0


def _dirichlet_op(n, b, h, taps):
    return lambda u: b * u - mg.apply_stencil(u, h, taps, "dirichlet")


def test_dirichlet_symmetric_and_convergent():
    n, h = 31, 7.0
    f = jax.random.normal(jax.random.PRNGKey(2), (n,) * 3, jnp.float64)
    g = jax.random.normal(jax.random.PRNGKey(3), (n,) * 3, jnp.float64)
    for taps in (mg.TAPS_2ND,):
        S = lambda r: mg.mg_apply(r, 0.0, h, taps, 3, "dirichlet")
        # self-adjoint fixed-count solve: <g, S f> = <S g, f>
        lhs, rhs = float(jnp.vdot(g, S(f))), float(jnp.vdot(S(g), f))
        assert abs(lhs - rhs) / abs(lhs) < 1e-12
        A = _dirichlet_op(n, 0.0, h, taps)
        res = [float(jnp.linalg.norm(f - A(mg.mg_apply(f, 0.0, h, taps, c, "dirichlet"))) / jnp.linalg.norm(f))
               for c in (1, 2, 3, 4)]
        rho = res[-1] / res[-2]
        # IC settings (weighted Jacobi 0.7, nu = 2) give 0.29 per cycle; the gravity L0 smoother is
        # chosen in G1 against P1 (<= 0.1), not here
        assert rho < 0.35, res
