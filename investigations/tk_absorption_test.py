"""Does a free, smooth T(k) nuisance absorb the amplitude deficit that a coarse force mesh
introduces? Tested at the depth SUMMARY.md sec 14.6 actually measured (`res_pm=320`, `P_ratio`
down to 0.54 at the F(k)=1 ceiling) and at `res_pm=512`.

THE ACCEPTANCE BAR IS IN NATS, not percent -- this project's own standing rule (48.67 nats is
"0.037%" of a large -lnP and also an odds ratio of 1e21). The log-likelihood shift a residual
model error costs is

    Delta(-lnL) = 0.5 * sum_modes  P_err(k) / P_noise(k)

and the model-error power decomposes EXACTLY into an amplitude part and a phase part:

    P_err = P_a + P_b - 2 r sqrt(P_a P_b)          (P_a = ours, P_b = truth)
          = P_b * (1 + T^2 - 2 r T)                 with T = sqrt(P_a/P_b)

    -> at T = 1 (perfect amplitude absorption):  P_err = 2 (1 - r) P_b

So a PERFECT T(k) leaves exactly `2(1-r) P_b`, set entirely by the PHASE channel, and a
parametric T(k) leaves that plus its own misfit. **A real, mode-diagonal T(k) provably cannot
change r(k)** (a standing result in this project), so reporting the two terms separately is the
whole test: if the T-fit misfit term is small compared with the irreducible 2(1-r) term, then
"T(k) absorbs the amplitude deficit" is true in the only sense that matters, and phase -- not
absorbability -- is the binding constraint.

Two nuisance families are fitted, because functional form is exactly what is at risk at this
depth:
  (a) `T(k) = 1 - c1 k^2 - c2 k^4`  -- the parametrization the PHASE_INFERENCE/HEFT track's own
      sampler actually uses. A degree-4 polynomial asked to fall to T~0.53 is the case in doubt.
  (b) `T(k)^2 = 1/(1 + (k/k0)^n)`   -- this project's own quasi-N-body deficit fit form.

Noise model: measured on this project's own Abacus halos (LRG-like row, `n_bar=3.90e-4`,
`alpha0=0.663`, `p_eps2=-2.10`), `P_eps(k) = (alpha0 + p_eps2 k^2)/n_bar`, with the tracer signal
`P_sig = b_E^2 P_matter` at the measured `b_E=1.75`.

Usage: python3 tk_absorption_test.py [--aperiodic]
"""
import json
import sys
from pathlib import Path

import numpy as onp
from scipy.optimize import least_squares

from abacus_realphase_wholebox_vs_abacus_res768 import _k_bins, _bin_radially
from quijote_realphase_wholebox_compare import (
    BOXSIZE_SUPER, RES_PM as RES, CACHE_DIR as WB)

SWEEP_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
BUDGET_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

K_CEILING = 0.456      # F(k)=1 at DESI LRG density (measured P_eps)
N_BAR = 3.90e-4        # LRG-like row of the measured P_eps table
ALPHA0 = 0.663
P_EPS2 = -2.10
B_E = 1.75             # measured large-scale Eulerian bias


def p_noise(k):
    """Measured stochastic power, floored so the (negative-slope) fit cannot go non-positive
    inside the evaluation range -- the fit-domain trap this project already recorded for P_eps."""
    return onp.maximum((ALPHA0 + P_EPS2 * k ** 2) / N_BAR, 0.05 / N_BAR)


def curves(delta_path, fb, Pbb_b, k, kmag, edges):
    fa = onp.fft.rfftn(onp.load(delta_path).astype(onp.float64))
    Paa = onp.abs(fa) ** 2 * BOXSIZE_SUPER ** 3 / RES ** 6
    Pab = (fa * onp.conj(fb)).real * BOXSIZE_SUPER ** 3 / RES ** 6
    del fa
    _, Paa_b, _ = _bin_radially(Paa, kmag, edges)
    _, Pab_b, _ = _bin_radially(Pab, kmag, edges)
    r = Pab_b / onp.sqrt(Paa_b * Pbb_b)
    return Paa_b, r


def fit_poly(k, T_meas, w):
    def resid(c):
        return (1.0 - c[0] * k ** 2 - c[1] * k ** 4 - T_meas) * w
    s = least_squares(resid, [0.5, 0.0])
    return s.x, 1.0 - s.x[0] * k ** 2 - s.x[1] * k ** 4


def fit_pow(k, T_meas, w):
    def resid(p):
        k0, n = abs(p[0]) + 1e-6, abs(p[1]) + 1e-6
        return (1.0 / onp.sqrt(1.0 + (k / k0) ** n) - T_meas) * w
    s = least_squares(resid, [0.5, 2.0])
    k0, n = abs(s.x[0]), abs(s.x[1])
    return (k0, n), 1.0 / onp.sqrt(1.0 + (k / k0) ** n)


def nats(P_err_over_Pb, P_matter, n_modes, k, m):
    """0.5 * sum_modes P_err/P_noise, with P_err expressed as a fraction of the matter P(k)
    and the tracer signal scaled by b_E^2."""
    return 0.5 * onp.sum(n_modes[m] * P_err_over_Pb[m] * B_E ** 2 * P_matter[m] / p_noise(k[m]))


def main():
    truth = onp.load(WB / "quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    fb = onp.fft.rfftn(truth); del truth
    Pbb = onp.abs(fb) ** 2 * BOXSIZE_SUPER ** 3 / RES ** 6
    kmag, edges = _k_bins((RES,) * 3, BOXSIZE_SUPER, n_bins=RES // 2)
    k, Pbb_b, n_modes = _bin_radially(Pbb, kmag, edges); del Pbb

    arms = [("res_pm=320", BUDGET_DIR / "delta_respm320_bf1_u8.npy"),
            ("res_pm=320,N_P=8", BUDGET_DIR / "delta_respm320_bf1_u8_np8.npy"),
            ("res_pm=512", SWEEP_DIR / "delta_meshres512.npy"),
            ("res_pm=768", SWEEP_DIR / "delta_meshres768.npy"),
            ("res_pm=1024", SWEEP_DIR / "delta_meshres1024.npy")]

    out = {"k_ceiling": K_CEILING, "n_bar": N_BAR, "alpha0": ALPHA0, "p_eps2": P_EPS2,
           "b_E": B_E, "arms": []}
    for label, path in arms:
        if not path.exists():
            print(f"{label}: missing {path}"); continue
        Paa_b, r = curves(path, fb, Pbb_b, k, kmag, edges)
        T_meas = onp.sqrt(onp.maximum(Paa_b / Pbb_b, 0.0))
        print(f"\n{'='*84}\n{label}\n{'='*84}")
        rec = {"arm": label}
        for kmax, bname in ((K_CEILING, f"k<={K_CEILING}"), (0.1, "k<=0.1")):
            m = (k > 0) & (k <= kmax)
            w = onp.sqrt(n_modes[m])          # per-mode-count weighting
            # -- irreducible phase term: what a PERFECT T(k) leaves behind
            perr_phase = 2.0 * (1.0 - r)
            nat_phase = nats(perr_phase, Pbb_b, n_modes, k, m)
            # -- no absorption at all (T left at its measured value, i.e. T=1 assumed by model)
            perr_raw = 1.0 + T_meas ** 2 - 2.0 * r * T_meas
            nat_raw = nats(perr_raw, Pbb_b, n_modes, k, m)
            line = {"band": bname, "n_modes_total": float(n_modes[m].sum()),
                    "nats_no_absorption": float(nat_raw),
                    "nats_perfect_T_phase_only": float(nat_phase)}
            print(f"  [{bname}]  modes={n_modes[m].sum():.3g}")
            print(f"    T_meas range: {T_meas[m].min():.4f} .. {T_meas[m].max():.4f}"
                  f"   (1/T max = {1.0/T_meas[m].min():.3f})")
            print(f"    Delta(-lnL), NO absorption        : {nat_raw:12.4g} nats")
            print(f"    Delta(-lnL), PERFECT T (phase only): {nat_phase:12.4g} nats"
                  f"   <- irreducible, T cannot touch r(k)")
            for fname, fn in (("poly 1-c1k^2-c2k^4", fit_poly), ("T^2=1/(1+(k/k0)^n)", fit_pow)):
                par, T_fit_full = fn(k[m], T_meas[m], w)
                T_fit = onp.ones_like(T_meas); T_fit[m] = T_fit_full
                eps = onp.zeros_like(T_meas)
                eps[m] = T_meas[m] / T_fit[m] - 1.0        # residual fractional amplitude misfit
                perr_fit = perr_phase + eps ** 2           # phase term + T-misfit term
                nat_fit = nats(perr_fit, Pbb_b, n_modes, k, m)
                nat_misfit = nats(eps ** 2, Pbb_b, n_modes, k, m)
                print(f"    {fname:22s} par={onp.array2string(onp.asarray(par), precision=4)}"
                      f"  max|misfit|={onp.max(onp.abs(eps[m]))*100:6.2f}%"
                      f"  misfit nats={nat_misfit:10.4g}  total={nat_fit:10.4g}")
                line[f"fit_{fname}"] = {"par": [float(v) for v in onp.atleast_1d(par)],
                                       "max_abs_misfit": float(onp.max(onp.abs(eps[m]))),
                                       "nats_misfit": float(nat_misfit),
                                       "nats_total": float(nat_fit)}
            rec.setdefault("bands", []).append(line)
        out["arms"].append(rec)

    p = RESULTS_DIR / "tk_absorption_test.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
