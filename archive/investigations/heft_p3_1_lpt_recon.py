"""Score a Zel'dovich-reconstruction initializer -- on PHASE, before spending any optimizer time.

Why phase only: the amplitude question is settled (amplitude-matching the Wiener filter made the
fit 11x WORSE, so an initializer whose advantage is amplitude will fail), and `cos(dphi)` is
invariant under any real positive rescaling. Decision rule: **beat the Wiener filter's per-shell
`cos(dphi)` or do not bother running the optimizer.**

Wiener-filter reference at RES=64 (`heft_p3_1_wf_distance.py`):
    shell 1 (k=0.031-0.063): 0.7876     shell 4 (0.252-0.503): 0.3408
    shell 2 (0.063-0.126):   0.9512     shell 5 (0.503-1.006): 0.0140
    shell 3 (0.126-0.252):   0.7340

CORRECTION to this file's own first version: it scanned only the smoothing scale `R` and asserted
the displacement's AMPLITUDE was "irrelevant for phase". That is FALSE -- reconstruction is
nonlinear in the field (the displacement magnitude sets where mass lands), so a wrong amplitude
scrambles phase. The symptom was unmistakable and is kept on the record: undoing the displacement
with `sign=-1` (the physically correct direction) gave cos(dphi) = **-0.74, -0.91** in the two
lowest shells -- an ANTI-correlation as strong as the raw data's own positive correlation, exactly
what over-shooting a displacement correction looks like. So `alpha` (a displacement prefactor
absorbing the effective bias and growth factor) is now scanned alongside `R`.

Arms, weakest to strongest:
  RAW        -- the observed field, no reconstruction (the floor any of this must beat).
  RECON      -- scan over (`R`, `alpha`, sign): the deployable estimator.
  RECON-REG  -- `alpha` set by REGRESSION against the true displacement (uses the truth: a
                diagnostic ceiling for the scan, not a deployable initializer).
  ORACLE     -- undo the EXACT displacement the forward model actually applied (`psi_total`).
                This is the upper bound on ANY un-advection-based initializer, and it is the
                decisive arm: at RES=64 the arm-C experiment showed advection is what destroys
                phase (`cos(dphi)` 0.978 -> 0.175 when advection is switched on). If undoing it
                exactly RESTORES phase, a better displacement estimator is worth building; if even
                the oracle fails, the damage is not invertible by un-advection at all and this whole
                family is dead -- a far more useful thing to learn than one more estimator's score.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter, gather

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, WORDER, CS, LAM, N_BULLFROG_STEPS, build_q_grid,
                               make_forward)
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_barrier_test import build_wf_start

WF_COSDPHI = [0.787551, 0.951162, 0.733981, 0.340792, 0.013985]


def _kgrid(res, boxsize):
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kx, ky, kz = onp.broadcast_arrays(*kv)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    inv_k2 = onp.where(k2 > 0, 1.0 / onp.where(k2 > 0, k2, 1.0), 0.0)
    return (kx, ky, kz), k2, inv_k2


def zeldovich_displacement(delta, boxsize, res, R_smooth):
    """The Zel'dovich displacement implied by `delta`, UNNORMALIZED (no bias/growth division).

    Convention check, done by hand rather than assumed: numpy's `irfftn` synthesizes
    `f(x) = sum_k F_k e^{+ikx}`, so `d/dx -> i*k`, and `delta = -div(Psi)` gives
    `delta_k = -i k.Psi_k`; substituting `Psi_k = i k/k^2 delta_k` returns `delta_k` exactly.
    """
    (kx, ky, kz), k2, inv_k2 = _kgrid(res, boxsize)
    dh = onp.fft.rfftn(onp.asarray(delta)) * onp.exp(-0.5 * k2 * R_smooth ** 2) * inv_k2
    return onp.stack([onp.fft.irfftn(1j * kc * dh, s=(res,) * 3, axes=(0, 1, 2))
                      for kc in (kx, ky, kz)], axis=-1).reshape(-1, 3)


def deposit_undisplaced(psi, d_obs, boxsize, res, worder=3, uniform_weight=False):
    """Place the observed mass at the grid, move it by `-psi`, deposit. Returns delta.

    `uniform_weight=True` replaces the `(1+delta)` weight with 1 -- a MECHANISM CONTROL, not a
    variant to deploy. To first order in the displacement, a weighted deposit gives
    `delta_new ~= delta - div(u) - div(delta*u)` with `u = -alpha*Psi` and `div(Psi) = -delta_s`,
    i.e. `delta_new ~= delta + alpha*delta_s - div(delta*u)`. The first two terms are a pure
    per-mode REAL rescale and cannot move `cos(dphi)` at all; only the quadratic `div(delta*u)`
    coupling can. Dropping the `(1+delta)` weight removes exactly that quadratic term (leaving
    `delta_new ~= alpha*delta_s`, a rescale of the smoothed observed field), so if the measured
    phase gain survives with uniform weight it is NOT the quadratic coupling, and if it vanishes
    it is."""
    dx = boxsize / res
    idx = onp.arange(res) * dx
    q = onp.stack(onp.meshgrid(idx, idx, idx, indexing="ij"), axis=-1).reshape(-1, 3)
    pos = onp.mod(q - onp.asarray(psi), boxsize)
    if uniform_weight:
        w = onp.ones((q.shape[0], 1))
    else:
        w = onp.clip((1.0 + onp.asarray(d_obs)).reshape(-1, 1), 0.0, None)
    dep = onp.asarray(scatter(jnp.zeros((res,) * 3, dtype=jnp.float64), jnp.asarray(pos),
                              int(q.shape[0]), res, boxsize, weight=jnp.asarray(w),
                              dtype_num=64, worder=worder))
    return dep / max(dep.mean(), 1e-30) - 1.0


def gather_undisplaced(psi, d_obs, boxsize, res, worder=3):
    """The EXACT inverse of `advect_operators_jax`'s advection: that function scatters a value
    stored at Lagrangian `q` onto the mesh at `q + psi(q)`, so reading the observed mesh back at
    `q + psi(q)` and storing it at `q` un-advects it exactly.

    This is NOT the same operation as `deposit_undisplaced` (a scatter by `-psi`), and the
    difference is not cosmetic: `psi` is indexed by LAGRANGIAN coordinate, so a scatter-by-`-psi`
    applies each displacement at the wrong (Eulerian) location. Standard reconstruction makes
    exactly that approximation because it has no Lagrangian frame to work in -- fine for a
    DEPLOYABLE estimator, wrong for an oracle that is supposed to bound the family from above."""
    dx = boxsize / res
    idx = onp.arange(res) * dx
    q = onp.stack(onp.meshgrid(idx, idx, idx, indexing="ij"), axis=-1).reshape(-1, 3)
    pos = onp.mod(q + onp.asarray(psi), boxsize)
    got = onp.asarray(gather(jnp.asarray(onp.asarray(d_obs)), jnp.asarray(pos),
                             int(q.shape[0]), res, boxsize, dtype_num=64, worder=worder))
    return got.reshape(res, res, res)


def true_displacement(cosmo, q_grid, s_true):
    """`psi_total` -- the EXACT displacement `make_forward` applies, extracted by rerunning its own
    dynamics block (same functions, same arguments), not re-derived."""
    from hyppm.ic.local_2lpt import fft_2lpt
    from hyppm.run_no_split_jitted import run_no_split_jitted
    from hyppm import hyperbolic
    boxsize, res = BOXSIZE, RES
    tau = float(hyperbolic.critical_damping(CS, 2 * (2 * onp.pi / boxsize)))
    q_flat = q_grid.reshape(-1, 3)
    delta_L = jnp.fft.irfftn(s_true, s=(res, res, res))
    psi_1, _ = fft_2lpt(delta_L, boxsize)
    out = run_no_split_jitted(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, boxsize, res,
                              hc.A_INI, hc.A_END, N_BULLFROG_STEPS, cs=CS, tau=tau,
                              dtype_num=64, worder=WORDER, check_momentum=False)
    return onp.asarray(wrap_pm_diff(out["pos"] - q_flat, boxsize))


def main():
    R_list = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                                 else ["3.125", "6.25", "12.5"])]
    A_list = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2
                                 else ["0.02", "0.05", "0.1", "0.2", "0.5", "1.0"])]

    print(f"=== recon PHASE score, RES={RES}, BOXSIZE={BOXSIZE} (dx={BOXSIZE/RES:.4f}) ===",
          flush=True)
    print(f"Target to beat (Wiener filter cos(dphi) by shell): "
          f"{['%.4f' % v for v in WF_COSDPHI]}", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get('HEFT_TRUTH_SEED', '0'))))
    d_target = onp.asarray(jax.lax.stop_gradient(forward(s_true)))
    # Optional REAL noise realization, so the initializer is scored on data it would actually see.
    # `HEFT_NBAR` gives a Poisson tracer density; the per-voxel variance is `1/(nbar*dx^3)` (derived
    # in `heft_p3_1_real_noise.py`). Without this the reconstruction is built from a NOISELESS field,
    # which flatters any estimator that differentiates the data -- and `Psi ~ i k/k^2 delta` is one.
    _nbar = os.environ.get("HEFT_NBAR")
    if _nbar:
        _nv = 1.0 / (float(_nbar) * (BOXSIZE / RES) ** 3)
        _sig = float(onp.var(d_target))
        d_target = d_target + onp.random.default_rng(1000).normal(
            scale=onp.sqrt(_nv), size=d_target.shape)
        print(f"  NOISY data: n_bar={float(_nbar):.2e}, noise_var={_nv:.4f}, Var(signal)={_sig:.4f}"
              f"  -> per-voxel SNR = {_sig/_nv:.4f}", flush=True)

    kmag = onp.sqrt(_kgrid(RES, BOXSIZE)[1])
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    hdr = f"\n{'variant':>30} " + " ".join(f"{'sh%d' % (i+1):>8}" for i in range(5))
    print(hdr, flush=True)

    def score(field, tag, keep=None):
        rows = decompose(jnp.fft.rfftn(jnp.asarray(field)), s_true, kmag, k_edges)
        cd = [r[5] for r in rows]
        print(f"{tag:>30} " + " ".join(f"{v:8.4f}" for v in cd), flush=True)
        s = sum(c - w for c, w in zip(cd, globals()['WF_COSDPHI']))
        if keep is not None and (keep[0] is None or s > keep[0][0]):
            keep[0] = (s, tag, cd, rows)
        return s, cd, rows

    score(d_target, "RAW data (no recon)")
    # The Wiener filter is COMPUTED here rather than read from the hardcoded RES=64 table, so this
    # comparison is resolution-portable. (This track has already had one conclusion flip between
    # resolutions -- the advection-vs-quadratic-bias mechanism -- so a recon-beats-WF claim needs
    # to be checkable at more than the resolution it was found at.)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)
    x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
    wf_rows = decompose(x2s(x_wf), s_true, kmag, k_edges)
    wf_cd = [r[5] for r in wf_rows]
    print(f"{'Wiener filter (computed)':>30} " + " ".join(f"{v:8.4f}" for v in wf_cd), flush=True)
    if RES == 64 and abs(BOXSIZE - 200.0) < 1e-9:
        print(f"{'  (RES=64 table, x-check)':>30} " +
              " ".join(f"{v:8.4f}" for v in WF_COSDPHI), flush=True)
    globals()["WF_COSDPHI"] = wf_cd

    # --- ORACLE: undo the exact displacement the forward model applied -----------------------
    psi_true = true_displacement(cosmo, q_grid, s_true)
    rms = float(onp.sqrt((psi_true ** 2).sum(axis=1).mean()))
    print(f"\n  true |psi_total| RMS = {rms:.4f} Mpc/h  ({rms/(BOXSIZE/RES):.3f} cells)",
          flush=True)
    oracle = [None]
    score(gather_undisplaced(psi_true, d_target, BOXSIZE, RES, WORDER),
          "ORACLE un-advect (gather)", oracle)
    # the scatter-by--psi version of the same exact psi, for the record: it is the operation the
    # deployable estimator performs, so the gap between these two rows prices the Lagrangian-vs-
    # Eulerian indexing approximation ALONE, with the displacement held exact.
    score(deposit_undisplaced(psi_true, d_target, BOXSIZE, RES, WORDER),
          "  same psi, scatter by -psi")
    for a in (0.1, 0.2, 0.35, 0.5):
        score(gather_undisplaced(a * psi_true, d_target, BOXSIZE, RES, WORDER),
              f"  ORACLE gather, a={a:g}")

    # --- RECON-REG: alpha by regression against the true displacement (diagnostic ceiling) ---

    print("", flush=True)
    for R in R_list:
        psi_hat = zeldovich_displacement(d_target, BOXSIZE, RES, R)
        num = float((psi_hat * psi_true).sum())
        den = float((psi_hat * psi_hat).sum())
        a_reg = num / den if den > 0 else 0.0
        rr = num / onp.sqrt(den * float((psi_true ** 2).sum())) if den > 0 else 0.0
        print(f"  R={R:<6g} regression alpha = {a_reg:+.5f}   corr(psi_hat, psi_true) = {rr:+.4f}",
              flush=True)

    # --- MECHANISM CONTROL: same displacement, uniform weight (kills the quadratic coupling) ---
    print("", flush=True)
    for R in R_list:
        psi_hat = zeldovich_displacement(d_target, BOXSIZE, RES, R)
        for a in A_list:
            score(deposit_undisplaced(a * psi_hat, d_target, BOXSIZE, RES, WORDER,
                                      uniform_weight=True), f"  CTRL unifw R={R:g} a={a:+.4g}")

    best = [None]
    # --- WF-SOURCED displacement -------------------------------------------------------------
    # On noise-dominated data the raw-sourced estimator collapses, and the mechanism is structural:
    # `Psi = i k/k^2 delta` gives WHITE measurement noise a displacement power `~1/k^2`, i.e. the
    # noise in the displacement is worst exactly at the LOW k where the displacement itself lives.
    # Smoothing at scale `R` cannot fix that -- it suppresses high k, not low k.
    # Sourcing `Psi` from the Wiener filter's own linear-field estimate instead of the raw field is
    # both the noise fix (the WF is explicitly noise-weighted, so it does not hand `1/k^2` a white
    # spectrum) AND the physically correct construction: the Zel'dovich displacement is a functional
    # of the LINEAR field, which is what the WF estimates, whereas `delta_obs` is the late-time
    # biased tracer. This is the standard Wiener-filtered variant of grid reconstruction.
    print("", flush=True)
    d_wf = onp.asarray(jnp.fft.irfftn(x2s(x_wf), s=(RES,) * 3))

    # --- FULLY WF-BASED: displacement AND deposited mass both from the WF field --------------
    # The WF-sourced-`Psi` arm still leaks noise through the DEPOSITED WEIGHT `(1+delta_obs)`,
    # which at per-voxel SNR `0.13` is mostly noise (and the `clip(w,0,None)` that keeps mass
    # non-negative rectifies it, turning symmetric noise into a positive bias). Depositing the WF
    # field instead removes the last raw-data path, making this a reconstruction OF the Wiener
    # filter -- which asks the sharp question directly: does displacing the WF's own estimate
    # improve on the WF itself?
    print("", flush=True)
    for R in R_list:
        psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, R)
        for a in A_list:
            score(deposit_undisplaced(a * psi_wf, d_wf, BOXSIZE, RES, WORDER),
                  f"WFFULL R={R:g} a={a:+.4g}", best)
    for R in R_list:
        psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, R)
        for a in A_list:
            score(deposit_undisplaced(a * psi_wf, d_target, BOXSIZE, RES, WORDER),
                  f"WFPSI R={R:g} a={a:+.4g}", best)

    print("", flush=True)
    for R in R_list:
        psi_hat = zeldovich_displacement(d_target, BOXSIZE, RES, R)
        num = float((psi_hat * psi_true).sum())
        den = float((psi_hat * psi_hat).sum())
        a_reg = num / den if den > 0 else 0.0
        for a in sorted(set(A_list + [round(a_reg, 6)])):
            score(deposit_undisplaced(a * psi_hat, d_target, BOXSIZE, RES, WORDER),
                  f"recon R={R:g} a={a:+.4g}" + ("*reg" if abs(a - a_reg) < 1e-9 else ""), best)

    print(f"\nORACLE   summed (arm - WF) cos(dphi) = {oracle[0][0]:+.4f}", flush=True)
    report(oracle[0][3], "ORACLE undo (exact psi_total)")
    n_or = sum(1 for c, w in zip(oracle[0][2], WF_COSDPHI) if c > w)
    print(f">>> ORACLE beats the WF in {n_or}/5 shells.", flush=True)

    print(f"\nbest RECON: {best[0][1]}   summed (recon - WF) cos(dphi) = {best[0][0]:+.4f}",
          flush=True)
    report(best[0][3], f"best deployable reconstruction ({best[0][1]})")
    n_better = sum(1 for c, w in zip(best[0][2], WF_COSDPHI) if c > w)
    print(f">>> best RECON beats the WF in {n_better}/5 shells.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
