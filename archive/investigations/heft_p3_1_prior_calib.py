"""Is `s_true` actually a draw from the INFERENCE prior? The cheapest resolution of the +666 puzzle.

THE ARGUMENT THIS TESTS. The mock is self-consistent: `d = forward(s_true) + n`. If `s_true` is a
draw from the prior the posterior uses, and `n` a draw from the noise the likelihood assumes, then
`s_true` IS a draw from `P(s|d)` -- that is the standard calibration property of a correctly
specified generative model. A posterior draw cannot sit in a region holding `e^-666` of the
posterior mass; that would be a probability-`e^-666` coincidence. Descent from `s_true` defines the
"TRUTH basin", and descent from a point in a basin lands in THAT basin, so `s_true` is IN the truth
basin. The Laplace comparison says the RECON basin holds `e^+666` more mass. Those two statements
are inconsistent, so at least one input is wrong -- and a prior/generator mismatch is both the
cheapest to check and the one with direct precedent in this project (the `COSMO_KWARGS`
import-by-value bug had the prior running Eisenstein-Hu at the default cosmology while the forward
model ran Abacus's, and an earlier config in `PHASE_RESULTS.md` showed a 4.2% excess on exactly the
quantity below, i.e. ~80 sigma).

THE CHECK. In whitened coordinates `log_prior(x) = -0.5 sum|x|^2`, so if `x` is calibrated then
`-2 log_prior(x)` equals the number of INDEPENDENT REAL degrees of freedom, `RES^3`, with relative
scatter `sqrt(2/RES^3)`. Reported three ways because the normalization convention is exactly what a
bug would corrupt:

  * against `RES^3` (the independent real dofs of a real field) -- the physically correct divisor;
  * against `2 * n_rfft` (naive twice-the-stored-coefficients) -- differs by the Hermitian
    redundancy, and quoting both makes a convention error visible instead of absorbed;
  * PER SHELL. This is the test that matters. A GLOBAL ratio of 1.000 can hide a wrong P(k) SHAPE
    -- a transfer function that is too high at low `k` and too low at high `k` integrates to the
    right total while making the prior badly miscalibrated shell by shell, which is precisely what
    a cosmology/transfer-function mismatch looks like. `E[|x|^2] = 1` per real dof must hold in
    EVERY shell independently, with per-shell scatter `sqrt(2/n_real_shell)`.

CONTROLS. The same statistics on fresh draws from the same `draw()`, and on an INDEPENDENTLY
constructed unit-variance whitened field. `draw()` and `lpw()` come from one
`build_whitening_heft` call so they SHOULD agree by construction -- the point is to verify that
numerically rather than by reading the source, since "they come from the same call" is exactly what
was believed in the `COSMO_KWARGS` case too.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE
from hyppm.inference.heft_prior import build_whitening_heft


def main():
    n_ctrl = int(os.environ.get("PC_NCTRL", "5"))
    print(f"=== prior calibration of s_true: RES={RES}, BOXSIZE={BOXSIZE} ===", flush=True)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    seed = int(os.environ.get("HEFT_TRUTH_SEED", "0"))
    s_true = draw(onp.random.default_rng(seed))
    x_true = s2x(s_true)

    n_rfft = int(onp.prod(x_true.shape))
    n_indep = RES ** 3
    print(f"  stored rfft entries = {n_rfft:,}   2*n_rfft = {2*n_rfft:,}   "
          f"independent real dofs = RES^3 = {n_indep:,}", flush=True)

    def ratios(x):
        m2 = float(jnp.sum(jnp.abs(x) ** 2))
        lp = float(lpw(x))
        return m2, lp, -2.0 * lp / n_indep, -2.0 * lp / (2 * n_rfft)

    m2, lp, r_indep, r_naive = ratios(x_true)
    tol = onp.sqrt(2.0 / n_indep)
    print(f"\n  log_prior(s_true) = {lp:.6e}   sum|x|^2 = {m2:.6e}", flush=True)
    print(f"  -2*log_prior / RES^3        = {r_indep:.6f}   (must be 1.000 +/- {tol:.4f}) "
          f"-> {abs(r_indep-1)/tol:.1f} sigma", flush=True)
    print(f"  -2*log_prior / (2*n_rfft)   = {r_naive:.6f}", flush=True)
    print(f"  (the two divisors differ by the Hermitian redundancy factor "
          f"{2*n_rfft/n_indep:.6f})", flush=True)

    print(f"\n  CONTROL: fresh draws from the same draw()", flush=True)
    rs = []
    for i in range(n_ctrl):
        xi = s2x(draw(onp.random.default_rng(1000 + i)))
        _, _, ri, _ = ratios(xi)
        rs.append(ri)
        print(f"    seed {1000+i}: -2*lp/RES^3 = {ri:.6f}  -> {abs(ri-1)/tol:.1f} sigma",
              flush=True)
    print(f"    mean {onp.mean(rs):.6f}  sd {onp.std(rs, ddof=1):.6f}  "
          f"(expected sd {tol:.6f})", flush=True)

    # ---- PER-SHELL: the test a global ratio can hide -------------------------------------
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    edges = onp.geomspace(k_f, k_nyq * 1.001, 13)
    xt = onp.asarray(x_true)
    # per-shell independent-real-dof count, apportioned by the stored entries' share
    # EXACT per-shell dof count. `heft_prior.build_p_lin_grid` sets weight=2 everywhere except
    # the `kz in {0, Nyquist}` planes (`[...,0]` and `[...,-1]`) where it is 1, and `draw` forces
    # `im=0` there -- so a weight-2 entry carries TWO unit-variance real dofs and a weight-1 entry
    # carries ONE. Hence `E[sum|x|^2] = 2*n_w2 + n_w1`, which for RES=64 is
    # `2*126976 + 8192 = 262144 = RES^3` exactly. Dividing by `2` uniformly (as this file's first
    # version did) understates the divisor by the Hermitian factor 1.03125 and makes every shell
    # read ~0.972 while the global reads 1.002 -- the same number, wrongly normalized.
    wgrid = onp.full(kmag.shape, 2.0)
    wgrid[..., 0] = 1.0
    wgrid[..., -1] = 1.0
    print(f"\n  PER-SHELL  E[|x|^2] per real dof (must be 1.000 in EVERY shell):", flush=True)
    print(f"  {'k range':>20} {'entries':>9} {'mean|x|^2/2':>12} {'tol':>8} {'sigma':>8}",
          flush=True)
    worst = (0.0, None)
    ctrl_x = [onp.asarray(s2x(draw(onp.random.default_rng(2000 + i)))) for i in range(n_ctrl)]
    for i in range(len(edges) - 1):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        n = int(m.sum())
        if n < 4:
            continue
        # each stored complex entry carries 2 real numbers of unit variance if calibrated,
        # so mean(|x|^2)/2 is the per-real-dof variance
        ndof = float(wgrid[m].sum())                       # = 2*n_w2 + n_w1 in this shell
        v = float((onp.abs(xt[m]) ** 2).sum()) / ndof
        t = onp.sqrt(2.0 / ndof)       # sd of a chi2_ndof/ndof variate
        sig = abs(v - 1.0) / t
        if sig > worst[0]:
            worst = (sig, (edges[i], edges[i + 1], v, n))
        cv = onp.mean([float((onp.abs(c[m]) ** 2).sum()) / ndof for c in ctrl_x])
        flag = "  <-- OFF" if sig > 4 else ""
        print(f"  [{edges[i]:8.4f},{edges[i+1]:8.4f}) {n:9d} {v:12.5f} {t:8.4f} {sig:8.1f}"
              f"{flag}   (ctrl {cv:.5f})", flush=True)

    print(f"\n=== VERDICT ===", flush=True)
    ok_global = abs(r_indep - 1.0) < 5 * tol
    ok_shell = worst[0] < 5.0
    if ok_global and ok_shell:
        print(f"  s_true IS a properly calibrated draw from the inference prior "
              f"(global {abs(r_indep-1)/tol:.1f} sigma, worst shell {worst[0]:.1f} sigma).",
              flush=True)
        print(f"  -> option (a) is EXCLUDED: the +666 cannot be explained by a prior/generator\n"
              f"     mismatch, and the next candidates are (b) the Laplace estimate, (c) many\n"
              f"     basins rather than two, and only then (d) genuine misspecification.",
              flush=True)
    else:
        lo, hi, v, n = worst[1]
        print(f"  MISCALIBRATED. global ratio {r_indep:.6f} "
              f"({abs(r_indep-1)/tol:.1f} sigma); worst shell [{lo:.4f},{hi:.4f}) has "
              f"per-dof variance {v:.5f} ({worst[0]:.1f} sigma, {n} entries).", flush=True)
        print(f"  -> `s_true` is NOT a draw from the inference prior, so it is not a draw from\n"
              f"     P(s|d) either, and the calibration argument that makes the +666 paradoxical\n"
              f"     does not apply. This would explain the +666 directly.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
