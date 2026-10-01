"""Run the MAP from the RECONSTRUCTION start and compare, like-for-like, against the WF start.

The recon initializer beats the Wiener filter on per-shell `cos(dphi)` in all 5 shells at RES=64
(shell 3 `0.734 -> 0.875`, shell 4 `0.341 -> 0.602`, shell 5 `0.014 -> 0.138`), verified against a
phase-randomized and a matched-Gaussian displacement null (both of which DEGRADE the statistic
below the raw field, and the unweighted `med|dphi|` moves the same way as the weighted one -- so
this is information, not amplitude-weighting artefact). Since this track's own norm-preserving
ladder showed initializer quality maps CONTINUOUSLY onto result quality with no threshold, a better
phase start should buy a proportionately better MAP -- that is the prediction under test here.

Reference points at RES=64, `noise_frac=1e-1`, 120 L-BFGS iterations (identical settings):
    truth start   -lnP = 1.992e4     r = 1.000, 1.000, 0.996, 0.926, 0.577
    WF start      -lnP = 4.038e4
    WF-AMP start  -lnP = 4.428e5     (amplitude-matching the WF is 11x WORSE -- its shrinkage is
                                      protective, so the recon's own shrinkage is left alone too)

GLOBAL SCALE: the reconstruction's normalization is arbitrary (it absorbs `alpha`, the effective
bias, and the growth factor), so a scale has to be chosen. It is chosen by a 1-D scan minimizing
`-lnP` at the start -- which uses only the DATA, never the truth, so the resulting initializer is
deployable, unlike the WF-AMP diagnostic that had to be told the true shell amplitudes.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, WORDER, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, assert_descent_direction
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_barrier_test import build_wf_start
from heft_p3_1_wf_distance import equiv_pert
from heft_p3_1_lpt_recon import zeldovich_displacement, deposit_undisplaced

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def main():
    # arg1: either a bare `noise_frac` (the placeholder convention, `nv = frac*Var(d)`) or
    # `nbar=<value>` for a REAL Poisson tracer, `nv = 1/(nbar*dx^3)` -- the per-voxel variance of
    # `delta = (N-N_bar)/N_bar`, equivalently a shot-noise power `1/nbar` divided by `dx^3`
    # (`heft_p3_1_real_noise.py` derives this and verifies `F ∝ 1/nv` holds exactly).
    arg1 = sys.argv[1] if len(sys.argv) > 1 else "1e-1"
    nbar = float(arg1.split("=")[1]) if arg1.startswith("nbar=") else None
    noise_frac = None if nbar else float(arg1)
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    R = float(sys.argv[3]) if len(sys.argv) > 3 else 6.25
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
    which = sys.argv[5] if len(sys.argv) > 5 else "RECON"
    # A REAL noise realization, not just a noise-weighted likelihood over noiseless data. Every
    # run in this track so far used `d_target = forward(s_true)` exactly, with the noise entering
    # only through the likelihood's assumed variance -- a legitimate posterior to study, but NOT
    # the realistic case, and at loose (real-tracer) noise the difference is not small: at
    # `n_bar=3e-4` the assumed `noise_var=109` exceeds `Var(d_target)=14.1` by 7.7x, so a genuine
    # realization makes the data noise-dominated per voxel. `noise_seed < 0` keeps the noiseless
    # convention so earlier numbers remain reproducible.
    noise_seed = int(sys.argv[6]) if len(sys.argv) > 6 else -1

    print(f"=== RECON-start MAP: RES={RES}, BOXSIZE={BOXSIZE}, noise={arg1}, "
          f"n_iters={n_iters}, R={R}, alpha={alpha} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get('HEFT_TRUTH_SEED', '0'))))
    d_target = jax.lax.stop_gradient(forward(s_true))
    if nbar is not None:
        nv = 1.0 / (nbar * (BOXSIZE / RES) ** 3)
        print(f"  REAL tracer noise: n_bar={nbar:.2e} (h/Mpc)^3 -> N_per_cell="
              f"{nbar*(BOXSIZE/RES)**3:.4e}, noise_var={nv:.6e}  "
              f"({nv/(float(jnp.var(d_target))*1e-1):.4g}x the 1e-1 placeholder)", flush=True)
    else:
        nv = float(jnp.var(d_target)) * noise_frac + 1e-12
    if noise_seed >= 0:
        rngn = onp.random.default_rng(1000 + noise_seed)
        noise = rngn.normal(scale=onp.sqrt(nv), size=(RES,) * 3)
        d_clean = d_target
        d_target = d_target + jnp.asarray(noise)
        print(f"  ADDED noise realization seed={noise_seed}: sd={onp.sqrt(nv):.4f}, "
              f"Var(signal)={float(jnp.var(d_clean)):.4f}, Var(data)={float(jnp.var(d_target)):.4f}"
              f"  -> per-voxel SNR = {float(jnp.var(d_clean))/nv:.4f}", flush=True)
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    vg = jax.value_and_grad(U)
    x_true = s2x(s_true)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    print("\n--- measuring preconditioner Fisher at this config ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    starts = {}
    if "RECON" in which or "RECONWFAMP" in which:
        psi_hat = zeldovich_displacement(onp.asarray(d_target), BOXSIZE, RES, R)
        rec = deposit_undisplaced(alpha * psi_hat, onp.asarray(d_target), BOXSIZE, RES, WORDER)
        x_rec = s2x(jnp.fft.rfftn(jnp.asarray(rec)))
        print("\n--- choosing the recon's global scale by minimizing -lnP (data only) ---",
              flush=True)
        best = None
        for c in onp.geomspace(1e-3, 3.0, 19):
            u = float(U(c * x_rec))
            if best is None or u < best[0]:
                best = (u, c)
            print(f"    c={c:9.4f}   -lnP={u:.6e}", flush=True)
        print(f"  chosen c = {best[1]:.5f}  (-lnP = {best[0]:.6e})", flush=True)
        starts["RECON"] = best[1] * x_rec
    if "WF" in which or "RECONWFAMP" in which or "WFRECON" in which:
        x_wf_ = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
        starts["WF"] = x_wf_
    if "WFRECON" in which:
        # The DEPLOYABLE initializer: a reconstruction OF the Wiener filter -- displacement AND
        # deposited mass both taken from the WF's own linear-field estimate, never from the raw
        # data. On noise-dominated data this is the only variant that beats the WF (5/5 shells);
        # the raw-data-sourced version collapses to 0/5, because `Psi ~ i k/k^2 delta` hands white
        # measurement noise a `1/k^2` displacement power, worst exactly at low k.
        # Amplitude is NOT tuned on a scalar objective (that lesson cost 3 arms): each shell is
        # rescaled to the WF's OWN RMS, which is available without the truth.
        d_wf = onp.asarray(jnp.fft.irfftn(x2s(x_wf_), s=(RES,) * 3))
        psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, R)
        rec_wf = deposit_undisplaced(alpha * psi_wf, d_wf, BOXSIZE, RES, WORDER)
        xr2 = onp.asarray(s2x(jnp.fft.rfftn(jnp.asarray(rec_wf)))).copy()
        xw2 = onp.asarray(x_wf_)
        for i in range(len(k_edges) - 1):
            m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
            if m.sum() == 0:
                continue
            a_ = onp.sqrt(onp.sum(onp.abs(xr2[m]) ** 2))
            b_ = onp.sqrt(onp.sum(onp.abs(xw2[m]) ** 2))
            if a_ > 0:
                xr2[m] *= (b_ / a_)
        starts["WFRECON"] = jnp.asarray(xr2)
    if "RECONWFAMP" in which:
        # CONTROLLED ARM: the recon's PHASES carried on the WF's OWN per-shell amplitude profile.
        # The WF and recon starts differ in BOTH phase and amplitude (the recon's -lnP-optimal
        # global scale shrinks it hard), so their endpoints cannot attribute the difference to
        # either. Rescaling each shell of the recon to the WF's own RMS -- phases untouched --
        # leaves phase as the ONLY difference from the WF arm.
        # NOTE this is deployable-equivalent, unlike the retired WF-AMP diagnostic: it matches the
        # WF's own amplitudes (available without the truth), never the truth's.
        xr = onp.asarray(x_rec).copy()
        xw = onp.asarray(x_wf_)
        for i in range(len(k_edges) - 1):
            m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
            if m.sum() == 0:
                continue
            a = onp.sqrt(onp.sum(onp.abs(xr[m]) ** 2))
            b = onp.sqrt(onp.sum(onp.abs(xw[m]) ** 2))
            if a > 0:
                xr[m] *= (b / a)
        starts["RECONWFAMP"] = jnp.asarray(xr)
    if "TRUTH" in which:
        starts["TRUTH"] = x_true

    for nm in which.split(","):
        x0 = starts[nm]
        print(f"\n===== START {nm} =====", flush=True)
        print(f"  equivalent pert = {equiv_pert(x0, x_true):.4f}   -lnP = {float(U(x0)):.6e}",
              flush=True)
        report(decompose(x2s(x0), s_true, kmag, k_edges), f"{nm} START")
        _, g0 = vg(x0)
        assert_descent_direction(U, x0, g0, mass, label=f", {nm}")
        t0 = time.time()
        x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=nm)
        print(f"  ({time.time()-t0:.0f}s)   final -lnP = {float(U(x)):.6e}", flush=True)
        report(decompose(x2s(x), s_true, kmag, k_edges), f"{nm} FINAL")
        print(f"  REFERENCE  truth start -lnP=1.992e4 (r=1.000,1.000,0.996,0.926,0.577);  "
              f"WF start -lnP=4.038e4;  WF-AMP start -lnP=4.428e5", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
