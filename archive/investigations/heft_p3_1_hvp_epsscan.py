"""Is the measured Fisher a genuine LOCAL CURVATURE, or an artifact of a chaotic landscape?

At RES=128/dx=0.25 the shell-Fisher probe at `s_true` returns `F = 9.58e7` (lowest shell), which
via `c = F/(1+F)` predicts the MAP sits essentially ON the truth. But an optimizer started AT the
truth descends from `-lnP = 1.0486e6` to `7.09e5` within 20 iterations -- far lower than any such
tiny shrinkage could produce (a pure rescale `c` gives prior `c^2 * 1.0486e6`, so `7.09e5` implies
`c ~ 0.82`, i.e. ~18% shrinkage, against a predicted ~1e-8 at low k and 1.6% at high k).

Those cannot both be right. Either the probe is measuring something other than the local curvature,
or the objective is not locally quadratic over any distance the optimizer actually travels.

The discriminator is an eps-scan, the same discipline already applied at RES=16 (where `v^T H v`
was stable to `5e-12` relative across a 1000x eps range -- a genuinely quadratic landscape). If the
measured curvature at RES=128 instead VARIES strongly with eps, the "Fisher" is not a derivative at
all: it is the finite-difference of a rough/chaotic surface, and every downstream use of it (the
preconditioner, `A_pred = F/(1+F)`) is meaningless at this configuration.

Config-portable via HEFT_RES / HEFT_BOXSIZE.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import _ip

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-1
    dx = BOXSIZE / RES
    print(f"=== HVP eps-scan: RES={RES}, BOXSIZE={BOXSIZE} (dx={dx:.4f}), "
          f"noise_frac={noise_frac:.1e} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    nv = float(jnp.var(d_target)) * noise_frac + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    grad_ll = jax.grad(loglik_x)
    x_true = s2x(s_true)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    prng = onp.random.default_rng(42)
    for si in (0, 4):                      # lowest and highest shell
        lo, hi = k_edges[si], k_edges[si + 1]
        m = (kmag >= lo) & (kmag < hi)
        n = int(m.sum())
        v_np = onp.zeros(kmag.shape)
        v_np[m] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
        v = jnp.asarray(v_np, dtype=jnp.float64)
        print(f"\n--- shell k=[{lo:.4f},{hi:.4f}), n={n} ---", flush=True)
        print(f"{'eps':>10} {'F = v^T H v':>16} {'rel change vs prev':>20}", flush=True)
        prev = None
        for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
            t0 = time.time()
            gp = grad_ll(x_true + eps * v)
            gm = grad_ll(x_true - eps * v)
            F = -float(jnp.sum(v * jnp.real(gp - gm))) / (2 * eps)
            rc = "" if prev is None else f"{abs(F - prev)/abs(prev):20.3e}"
            print(f"{eps:10.1e} {F:16.6e} {rc}   ({time.time()-t0:.0f}s)", flush=True)
            prev = F

    print("\nStable across eps (as at RES=16, 5e-12) => genuine local curvature.", flush=True)
    print("Strongly eps-dependent => not a derivative; the surface is rough at these scales and "
          "F/(1+F) predictions built on it are meaningless.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
