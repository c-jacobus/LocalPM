"""HEFT_FORWARD_MODEL.md Session 5, item 2 (§5.5 addition): project the composite T(k) onto the
counterterm basis {1, k^2, k^4} over the fit band and report the orthogonal residual. A coherent
T(k) deficit of this shape is exactly what b_1/b_lap already absorb in a real (non-frozen) fit --
it costs nothing unless cosmology-dependent or outside this span. Pure post-processing of the
already-saved `h3_transfer_grid.json` composite rows (`sec_5_4_2[target][lam][0.6]['rows']`) --
no new advection/deposit needed.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc


def fit_counterterm(rows, k_fit):
    ks = onp.array([r["k"] for r in rows if r["k"] <= k_fit and r["k"] > 0])
    Ts = onp.array([r["T"] for r in rows if r["k"] <= k_fit and r["k"] > 0])
    ns = onp.array([r["n_modes"] for r in rows if r["k"] <= k_fit and r["k"] > 0])
    X = onp.stack([onp.ones_like(ks), ks ** 2, ks ** 4], axis=1)
    w = onp.sqrt(ns)
    Xw = X * w[:, None]
    Tw = Ts * w
    coeffs, *_ = onp.linalg.lstsq(Xw, Tw, rcond=None)
    T_fit = X @ coeffs
    resid = Ts - T_fit
    rms_resid = float(onp.sqrt(onp.average(resid ** 2, weights=ns)))
    max_resid = float(onp.max(onp.abs(resid)))
    k_at_max = float(ks[onp.argmax(onp.abs(resid))])
    # Residual AT k_fit specifically (nearest bin), vs the raw |1-T(k_fit)| the gate measures.
    i_fit = int(onp.argmin(onp.abs(ks - k_fit)))
    resid_at_kfit = float(resid[i_fit])
    T_at_kfit = float(Ts[i_fit])
    dev_raw = abs(1 - T_at_kfit)
    return dict(coeffs=[float(c) for c in coeffs], rms_resid=rms_resid, max_resid=max_resid,
               k_at_max_resid=k_at_max, resid_at_kfit=resid_at_kfit, dev_raw_at_kfit=dev_raw,
               frac_of_deviation_that_is_residual=abs(resid_at_kfit) / dev_raw if dev_raw > 0 else onp.nan)


def main():
    d = json.load(open(hc.RESULTS_DIR / "h3_transfer_grid.json"))
    K_FIT = 0.6
    print(f"=== T(k) counterterm projection, {{1,k^2,k^4}}, fit band k<={K_FIT} ===\n", flush=True)
    print(f"{'target':12s} {'Lambda':6s} {'a0':>8s} {'a2':>9s} {'a4':>9s} {'raw|1-T|':>9s} "
         f"{'resid@kfit':>11s} {'frac_resid':>11s} {'rms_resid':>10s}", flush=True)
    out = {}
    for target in d["sec_5_4_2"]:
        out[target] = {}
        for lam in d["sec_5_4_2"][target]:
            rows = d["sec_5_4_2"][target][lam][str(K_FIT)]["rows"] if str(K_FIT) in d["sec_5_4_2"][target][lam] else d["sec_5_4_2"][target][lam][K_FIT]["rows"]
            fit = fit_counterterm(rows, K_FIT)
            out[target][lam] = fit
            print(f"{target:12s} {lam:6s} {fit['coeffs'][0]:8.4f} {fit['coeffs'][1]:9.4f} "
                 f"{fit['coeffs'][2]:9.4f} {fit['dev_raw_at_kfit']:9.4f} "
                 f"{fit['resid_at_kfit']:11.4f} {fit['frac_of_deviation_that_is_residual']:11.2%} "
                 f"{fit['rms_resid']:10.4f}", flush=True)

    print("\nInterpretation: 'frac_resid' is the share of the raw |1-T(k_fit)| gate deviation "
         "that survives projection onto the counterterm span -- i.e. the part NOT absorbable by "
         "b_1/b_lap recalibration in a real (non-frozen) analysis. A small frac_resid means the "
         "raw gate FAIL is largely cosmetic (coherent, smooth, absorbable); a large frac_resid "
         "means it's a genuine shape mismatch outside the counterterm span.", flush=True)

    with open(hc.RESULTS_DIR / "s5_counterterm.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's5_counterterm.json'}", flush=True)


if __name__ == "__main__":
    main()
