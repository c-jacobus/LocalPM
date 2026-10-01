"""Gate G8 -- adjoint (FFT_FREE_IC_LPT.md sec 4/G8). The fine synthesis is linear; its adjoint is
`jax.linear_transpose`. Criterion: the transpose, contracted with a random direction, matches a
finite-difference directional derivative of a random projection to < 1e-5 relative in float32.
Also reported: the dot-product identity <u, A e> = <A^T u, e>, and that jax.grad (reverse mode, what
HMC uses) agrees with linear_transpose.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g8.py
"""
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

CORE = 96


def main():
    fd, fp = gf.fits_from_ledger(0.15)
    spec = sc.make_spec(fd, fp)
    H = spec.halo
    n_in = CORE + 2 * H
    out = {}
    for dtype in [jnp.float32, jnp.float64]:
        jax.config.update("jax_enable_x64", dtype == jnp.float64)
        k = jax.random.split(jax.random.PRNGKey(11), 4)
        e = jax.random.normal(k[0], (n_in,) * 3, dtype)
        v = jax.random.normal(k[1], (n_in,) * 3, dtype)
        ud = jax.random.normal(k[2], (CORE,) * 3, dtype)
        up = jax.random.normal(k[3], (3,) + (CORE,) * 3, dtype)

        A = jax.jit(lambda x: sc.synthesize_fine(x, spec, H))
        AT = jax.jit(jax.linear_transpose(lambda x: sc.synthesize_fine(x, spec, H), e))
        proj = jax.jit(lambda x: jnp.vdot(ud, A(x)["delta"]) + jnp.vdot(up, A(x)["psi"]))

        (g,) = AT(dict(delta=ud, psi=up))
        lhs = proj(e)
        rhs = jnp.vdot(g, e)
        dot_err = float(abs(lhs - rhs) / abs(lhs))
        # FD directional derivative (exact for a linear map up to roundoff; step chosen O(1))
        hstep = 1.0
        fd_ = (proj(e + hstep * v) - proj(e - hstep * v)) / (2 * hstep)
        an = jnp.vdot(g, v)
        fd_err = float(abs(fd_ - an) / abs(an))
        gr = jax.grad(proj)(e)
        grad_vs_T = float(jnp.max(jnp.abs(gr - g)) / jnp.max(jnp.abs(g)))
        name = "f32" if dtype == jnp.float32 else "f64"
        out[name] = dict(dot_identity_rel=dot_err, fd_directional_rel=fd_err,
                         grad_vs_linear_transpose=grad_vs_T)
        print(name, out[name], flush=True)
    record("G8", dict(criterion="FD directional derivative vs linear_transpose < 1e-5 rel, float32",
                      config=dict(core=CORE, halo=H, passes=spec.n_passes), measured=out,
                      passed=out["f32"]["fd_directional_rel"] < 1e-5))


if __name__ == "__main__":
    main()
