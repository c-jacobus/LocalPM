"""Fixed-amplitude vs MAP initial fields for the collapse-only anneal (sec 54).

The MAP of a Gaussian prior shrinks every mode the data do not constrain toward zero, so the fitted
initial field has no small-scale power (the user's observation on the sec 53 movie). The fixed-
amplitude runs hold each mode's modulus at its prior expectation and fit phases only -- everywhere
(`fixamp`) or above `k_pin` (hybrid `fixampk0.3`, amplitudes free with the Gaussian prior below).

Two parts, each aggregated within a shell BEFORE ratioing:
  IC    (numpy only)  P(k) of the fitted initial field against the truth and linear theory, and the
                      per-shell r / A / cos(dphi) table in the four standard shells;
  LATE  (one GPU)     each final field forwarded at s = 8: the likelihood on ONE shared objective
                      (s = 8, k_max = k_Nyq/4 taper -- where every tslaved arm ends), the galaxy
                      (RSD) field's P(k) ratio and r(k) against the NOISELESS truth galaxy field,
                      and the same for the matter field. The runners' own `-lnP` is not
                      comparable across parametrisations: the fixed-amplitude objective drops the
                      prior, which is a constant there.

Usage: python hs_fixamp_eval.py [late [alpha]]   (no argument: IC part only, safe on CPU;
       "alpha" adds the large-scale amplitude scan, 36 extra forwards)
"""
import json
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.ladder_schedule import kmax_for_ngrid

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTJ = Path(__file__).resolve().parent.parent / "results" / "HS_FIXAMP_EVAL.json"
RES, BOX = 128, 250.0
ARMS = [(0, "MAP (free amplitudes)", "hs_collapse_anneal_tslaved"),
        (0, "fixed amplitudes", "hs_collapse_anneal_tslaved_fixamp"),
        (0, "hybrid, pinned above 0.3", "hs_collapse_anneal_tslaved_fixampk0.3"),
        (0, "MAP + Laplace fluctuations", "hs_collapse_anneal_tslaved_cr"),
        (1, "MAP (free amplitudes)", "hs_collapse_anneal_tslaved_t1"),
        (1, "fixed amplitudes", "hs_collapse_anneal_tslaved_fixamp_t1"),
        (1, "hybrid, pinned above 0.3", "hs_collapse_anneal_tslaved_fixampk0.3_t1"),
        (1, "MAP + Laplace fluctuations", "hs_collapse_anneal_tslaved_cr_t1"),
        (0, "frozen above 0.3", "hs_collapse_anneal_tslaved_freezek0.3"),
        (1, "frozen above 0.3", "hs_collapse_anneal_tslaved_freezek0.3_t1"),
        (0, "frozen above 0.5", "hs_collapse_anneal_tslaved_freezek0.5"),
        (0, "MAP, +200 iterations", "hs_collapse_anneal_fixed_from_tslaved"),
        (0, "frozen above 0.3, other draw", "hs_collapse_anneal_tslaved_freezek0.3_fz11"),
        (1, "frozen above 0.3, other draw", "hs_collapse_anneal_tslaved_freezek0.3_t1_fz11"),
        (0, "frozen above 0.3, no anneal", "hs_collapse_anneal_fixed_freezek0.3"),
        (0, "frozen above 0.3, +200 iterations", "hs_collapse_anneal_fixed_freezek0.3_cont"),
        # sec 55: freeze scale SLIDING with the band (k_pin = c k_max), band opened to 0.6
        (0, "sliding, held", "hs_collapse_anneal_tslavedfull_freezeslide1_kf0.6"),
        (1, "sliding, held", "hs_collapse_anneal_tslavedfull_freezeslide1_kf0.6_t1"),
        (0, "sliding, resampled", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6"),
        (1, "sliding, resampled", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1"),
        (0, "sliding, resampled, other stream", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_fz11"),
        (0, "sliding 0.75, held", "hs_collapse_anneal_tslavedfull_freezeslide0.75_kf0.6"),
        (0, "MAP, band to 0.6", "hs_collapse_anneal_tslavedfull_kf0.6"),
        (0, "frozen above 0.6, band to 0.6", "hs_collapse_anneal_tslavedfull_freezek0.6_kf0.6"),
        (0, "sliding, resampled + fluctuations", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_cr"),
        (1, "sliding, resampled + fluctuations", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1_cr"),
        (0, "sliding 1.25, resampled", "hs_collapse_anneal_tslavedfull_freezeslide1.25rs_kf0.6"),
        (0, "sliding, resampled, 300 its", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_i300"),
        (1, "sliding, resampled, 300 its", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1_i300"),
        # sec 56: annealed IC power (damped above the band) vs all modes free, blur-only anneal
        (0, "damped c=1, slaved", "hs_collapse_anneal_tslavedfull_damp1_kf0.6"),
        (0, "damped c=0.41, slaved", "hs_collapse_anneal_tslavedfull_damp0.408248_kf0.6"),
        (0, "damped c=1, blur only", "hs_collapse_anneal_tblur_damp1_kf0.6"),
        (1, "damped c=1, blur only", "hs_collapse_anneal_tblur_damp1_kf0.6_t1"),
        (0, "damped c=1, blur only, zero start", "hs_collapse_anneal_tblur_damp1z_kf0.6"),
        (0, "all free, blur only", "hs_collapse_anneal_tblur_kf0.6"),
        (1, "all free, blur only", "hs_collapse_anneal_tblur_kf0.6_t1"),
        (0, "sliding resampled, blur only", "hs_collapse_anneal_tblur_freezeslide1rs_kf0.6"),
        (1, "sliding resampled, blur only", "hs_collapse_anneal_tblur_freezeslide1rs_kf0.6_t1"),
        (1, "MAP, band to 0.6", "hs_collapse_anneal_tslavedfull_kf0.6_t1"),
        (0, "damped + renorm barrier, blur only", "hs_collapse_anneal_tblur_damp1rn_kf0.6"),
        (1, "damped + renorm barrier, blur only", "hs_collapse_anneal_tblur_damp1rn_kf0.6_t1"),
        (0, "damped + renorm barrier, slaved", "hs_collapse_anneal_tslavedfull_damp1rn_kf0.6"),
        (1, "damped + renorm barrier, slaved", "hs_collapse_anneal_tslavedfull_damp1rn_kf0.6_t1"),
        # sec 57: Wiener-filter start, held modes = WF + calibrated noise (pCN refresh), 160 its
        (0, "WF + calibrated noise, rho=0.8", "hs_collapse_anneal_tslavedfull_freezeslide1rswf0.8_kf0.6_i160"),
        (1, "WF + calibrated noise, rho=0.8", "hs_collapse_anneal_tslavedfull_freezeslide1rswf0.8_kf0.6_t1_i160"),
        (0, "WF + calibrated noise, rho=0", "hs_collapse_anneal_tslavedfull_freezeslide1rswf0_kf0.6_i160"),
        (0, "sliding, resampled, 160 its", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_i160"),
        # sec 58: oracle, M = 4 draw-averaged gradient, k_pin capped at 0.6 with the band to 1.2
        (0, "oracle: truth start, true release", "hs_collapse_anneal_tslavedfull_freezeslide1rsor_kf0.6"),
        (0, "M=4 draw-averaged gradient, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsM4_kf0.6"),
        (0, "k_pin cap 0.6, band to 1.2", "hs_collapse_anneal_tslavedfull_freezeslide1rscap0.6_kf1.2"),
        (1, "k_pin cap 0.6, band to 1.2", "hs_collapse_anneal_tslavedfull_freezeslide1rscap0.6_kf1.2_t1"),
        (1, "M=4 draw-averaged gradient, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsM4_kf0.6_t1"),
        (0, "oracle, M=4, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsM4or_kf0.6"),
        (0, "oracle, M=1, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rsor_kf0.6_i100"),
        (0, "resampled, M=1, 100 its", "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_i100")]
import os as _os
if _os.environ.get("EVAL_ONLY"):
    # restrict to arms whose label contains one of the comma-separated tokens (the JSON keeps the rest)
    _tok = _os.environ["EVAL_ONLY"].split(",")
    ARMS = [a for a in ARMS if any(t in a[1] for t in _tok)]
SHELLS = np.geomspace(2 * np.pi / BOX, np.pi * RES / BOX * 1.001, 6)


def binned(a, b, kmag, edges, wH):
    """Hermitian-weighted shell aggregates: P_a, P_b, cross -> (k_mean, n, Pa, Pb, r)."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (kmag >= lo) & (kmag < hi)
        if not m.any():
            continue
        w = wH[m]
        pa = np.sum(w * np.abs(a[m]) ** 2)
        pb = np.sum(w * np.abs(b[m]) ** 2)
        pc = np.sum(w * np.real(a[m] * np.conj(b[m])))
        out.append((float(np.sum(w * kmag[m]) / np.sum(w)), int(np.sum(w)), pa, pb,
                    pc / np.sqrt(pa * pb)))
    return out


def main():
    late = len(sys.argv) > 1 and sys.argv[1] == "late"
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    p_lin, _, _ = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    p_lin = np.asarray(p_lin)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    norm = RES ** 6 / BOX ** 3
    fine = np.geomspace(2 * np.pi / BOX, np.pi * RES / BOX * 1.001, 25)
    x_start = s2x(draw(np.random.default_rng(7))).at[0, 0, 0].set(0.0)
    s_start = np.asarray(x2s(x_start))
    res_all = json.load(open(OUTJ)) if OUTJ.exists() else {}
    truth, fields = {}, {}

    # ---------------- IC part ----------------
    print("  IC per shell  cos / A / r   (0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701"
          " | 0.701-1.61)")
    for seed, lab, d in ARMS:
        p = R / d
        if not (p / "frames.npz").exists():
            print(f"  seed {seed} {lab:<26s} (not finished)")
            continue
        if seed not in truth:
            truth[seed] = np.asarray(x2s(s2x(draw(np.random.default_rng(seed)))
                                         .at[0, 0, 0].set(0.0)))
        st = truth[seed]
        s_fit = np.asarray(x2s(jnp.asarray(np.load(p / "frames.npz")["x_final"])))
        fields[(seed, lab)] = s_fit
        tbl = rAcosdphi_by_kshell(s_fit, st, kmag, SHELLS)
        fb = binned(s_fit, st, kmag, fine, wH)
        key = f"seed{seed}|{lab}"
        res_all.setdefault(key, {})
        res_all[key]["ic_shells"] = [dict(k_lo=float(t[0]), k_hi=float(t[1]), n=t[2],
                                          r=float(t[3]), A=float(t[4]), cos=float(t[5]))
                                     for t in tbl]
        res_all[key]["ic_pk"] = dict(k=[b[0] for b in fb], n=[b[1] for b in fb],
                                     P_fit=[b[2] / (b[1] * norm) for b in fb],
                                     P_true=[b[3] / (b[1] * norm) for b in fb],
                                     r=[b[4] for b in fb])
        print(f"  seed {seed} {lab:<26s} " + " | ".join(
            f"{t[5]:+.3f}/{t[4]:.2f}/{t[3]:+.3f}" for t in tbl))
    # linear theory and the start, binned identically
    fb0 = binned(s_start, s_start, kmag, fine, wH)
    res_all["theory_ic_pk"] = dict(
        k=[b[0] for b in fb0],
        P_lin=[float(np.sum((wH * p_lin)[(kmag >= lo) & (kmag < hi)])
                     / np.sum(wH[(kmag >= lo) & (kmag < hi)]))
               for lo, hi in zip(fine[:-1], fine[1:])
               if ((kmag >= lo) & (kmag < hi)).any()],
        P_start=[b[2] / (b[1] * norm) for b in fb0])

    if late:
        from hyppm.tracer import hs_collapse_anneal as A
        cosmo = hc.build_cosmo()
        B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
        fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
        dx = BOX / RES
        noise_var = 1.0 / (3.0e-4 * dx ** 3)
        norm_ll = 1.0 / (RES ** 3 * noise_var)
        Wl = np.asarray(smoothstep_taper(kmag, float(kmax_for_ngrid(RES, BOX)), 6.0) ** 2) * wH
        # second shared objective: the band opened to k_max = 0.6 (where the sec 55 runs end)
        Wl6 = np.asarray(smoothstep_taper(kmag, 0.6, 6.0) ** 2) * wH
        Wl12 = np.asarray(smoothstep_taper(kmag, 1.2, 6.0) ** 2) * wH   # sec 58's cap arm ends here
        print("\n  LATE (s = 8)   -lnL on the shared objective | galaxy P/P_true, r | matter"
              " P/P_true, r   at k ~ 0.05 / 0.1 / 0.2 / 0.4")
        tru = {}
        for seed in sorted(truth):
            g, m = fwd(jnp.asarray(truth[seed]), bvec, None, 8.0, with_matter=True)
            g, m = np.asarray(g), np.asarray(m)
            m = m / m.mean() - 1.0
            D = np.fft.rfftn(g + np.random.default_rng(12345).normal(scale=np.sqrt(noise_var),
                                                                     size=g.shape))
            G, Mh = np.fft.rfftn(g), np.fft.rfftn(m)
            lik_t = 0.5 * norm_ll * float(np.sum(Wl * np.abs(G - D) ** 2))
            lik_t6 = 0.5 * norm_ll * float(np.sum(Wl6 * np.abs(G - D) ** 2))
            lik_t12 = 0.5 * norm_ll * float(np.sum(Wl12 * np.abs(G - D) ** 2))
            tru[seed] = (D, G, Mh)
            res_all[f"seed{seed}|truth"] = dict(nlL=lik_t, nlL06=lik_t6, nlL12=lik_t12)
            print(f"  seed {seed} {'truth':<26s} -lnL {lik_t:10.1f}  [k_max 0.6: {lik_t6:10.1f}]"
                  f"  [k_max 1.2: {lik_t12:10.1f}]")
        for (seed, lab), s_fit in fields.items():
            D, G, Mh = tru[seed]
            g, m = fwd(jnp.asarray(s_fit), bvec, None, 8.0, with_matter=True)
            g, m = np.asarray(g), np.asarray(m)
            m = m / m.mean() - 1.0
            Gf, Mf = np.fft.rfftn(g), np.fft.rfftn(m)
            lik = 0.5 * norm_ll * float(np.sum(Wl * np.abs(Gf - D) ** 2))
            lik6 = 0.5 * norm_ll * float(np.sum(Wl6 * np.abs(Gf - D) ** 2))
            lik12 = 0.5 * norm_ll * float(np.sum(Wl12 * np.abs(Gf - D) ** 2))
            bg = binned(Gf, G, kmag, fine, wH)
            bm = binned(Mf, Mh, kmag, fine, wH)
            key = f"seed{seed}|{lab}"
            res_all[key]["late"] = dict(
                nlL=lik, nlL06=lik6, nlL12=lik12, k=[b[0] for b in bg],
                gal_Pratio=[b[2] / b[3] for b in bg], gal_r=[b[4] for b in bg],
                mat_Pratio=[b[2] / b[3] for b in bm], mat_r=[b[4] for b in bm])
            kk = np.array([b[0] for b in bg])
            idx = [int(np.argmin(np.abs(kk - k0))) for k0 in (0.05, 0.1, 0.2, 0.4)]
            print(f"  seed {seed} {lab:<26s} -lnL {lik:10.1f} [0.6: {lik6:9.1f}] [1.2: {lik12:9.1f}] | "
                  + " ".join(f"{bg[i][2]/bg[i][3]:.2f}/{bg[i][4]:.3f}" for i in idx) + " | "
                  + " ".join(f"{bm[i][2]/bm[i][3]:.2f}/{bm[i][4]:.3f}" for i in idx))
        # ---- amplitude scan: does the likelihood-optimal LARGE-scale amplitude depend on what
        # the SMALL scales carry? Truth modes at k <= 0.3 scaled by alpha; above 0.3 one of
        #   truth : the truth's own modes            (control: optimum must be alpha = 1)
        #   hybrid: the hybrid fit's pinned modes     (full amplitude, fitted/unconstrained phases)
        #   zero  : nothing                          (the MAP's situation, amplitude ~ 0.01-0.1)
        #   draw  : an UNTOUCHED prior draw (the runs' start, seed 7) -- random, not planted
        hyb = fields.get((0, "hybrid, pinned above 0.3"))
        if hyb is not None and "alpha" in sys.argv:
            D, G, Mh = tru[0]
            low = jnp.asarray(kmag <= 0.3)
            alphas = [0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6]
            print("\n  ALPHA SCAN (seed 0): -lnL on the shared objective, truth's k <= 0.3 modes x "
                  "alpha, small scales above 0.3 from ...")
            scan = {}
            for lab, hi in (("truth", jnp.asarray(truth[0])), ("hybrid", jnp.asarray(hyb)),
                            ("zero", jnp.zeros_like(jnp.asarray(hyb))),
                            ("draw", jnp.asarray(s_start))):
                vals = []
                for a in alphas:
                    s = jnp.where(low, a * jnp.asarray(truth[0]), hi)
                    g = np.asarray(fwd(s, bvec, None, 8.0))
                    vals.append(0.5 * norm_ll * float(np.sum(Wl * np.abs(np.fft.rfftn(g) - D) ** 2)))
                scan[lab] = vals
                i = int(np.argmin(vals))
                print(f"    {lab:7s} " + " ".join(f"{a:.1f}:{v:9.0f}" for a, v in zip(alphas, vals))
                      + f"   -> best alpha {alphas[i]}", flush=True)
            res_all["alpha_scan_seed0"] = dict(alphas=alphas, **scan)
    json.dump(res_all, open(OUTJ, "w"), indent=1)
    print(f"  wrote {OUTJ}")


if __name__ == "__main__":
    main()
