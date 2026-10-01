"""Accuracy of `res_pm=512, N_P=8` (+ Pallas fused gather) against real Quijote N-body, reported
at the k=0.3 target the science case requires, BEFORE and AFTER a fitted T(k) nuisance.

Also regression-checks the Pallas-fused arm against the non-fused arm at the same configuration
(end-to-end, on the final deconvolved density), which the isolated gate does not cover.

"After T(k)" means: fit T(k) over the reported band, divide the model's amplitude by it, and report
what is LEFT. `r(k)` is reported unchanged, because a real mode-diagonal T(k) provably cannot
change a correlation coefficient -- that is the whole point of separating the two channels.
"""
import json
from pathlib import Path

import numpy as onp
from scipy.optimize import least_squares

from abacus_realphase_wholebox_vs_abacus_res768 import _k_bins, _bin_radially
from quijote_realphase_wholebox_compare import (
    BOXSIZE_SUPER, RES_PM as RES, CACHE_DIR as WB)

SWEEP = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
BUD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
N_BAR, ALPHA0, P_EPS2, B_E = 3.90e-4, 0.663, -2.10, 1.75


def p_noise(k):
    return onp.maximum((ALPHA0 + P_EPS2 * k ** 2) / N_BAR, 0.05 / N_BAR)


def main():
    truth = onp.load(WB / "quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    fb = onp.fft.rfftn(truth); del truth
    Pbb = onp.abs(fb) ** 2 * BOXSIZE_SUPER ** 3 / RES ** 6
    kmag, edges = _k_bins((RES,) * 3, BOXSIZE_SUPER, n_bins=RES // 2)
    k, Pbb_b, nm = _bin_radially(Pbb, kmag, edges); del Pbb

    arms = {"res_pm=512 N_P=16 (baseline)": SWEEP / "delta_meshres512.npy",
            "res_pm=512 N_P=16 +pallas": BUD / "delta_respm512_pallas_b64.npy",
            "res_pm=512 N_P=8  +pallas": BUD / "delta_respm512_pallas_b64_np8.npy",
            "res_pm=320 N_P=8  +pallas": BUD / "delta_respm320_pallas_b64_np8.npy",
            "res_pm=768 N_P=8  +pallas": BUD / "delta_respm768_pallas_b64_np8.npy",
            "res_pm=768 N_P=16 (baseline)": SWEEP / "delta_meshres768.npy",
            "res_pm=1024 N_P=16 (ref)": SWEEP / "delta_meshres1024.npy"}
    fields, out = {}, {"arms": []}
    for lbl, p in arms.items():
        if not p.exists():
            print(f"MISSING {lbl}: {p}"); continue
        d = onp.load(p).astype(onp.float64)
        fa = onp.fft.rfftn(d)
        Paa = onp.abs(fa) ** 2 * BOXSIZE_SUPER ** 3 / RES ** 6
        Pab = (fa * onp.conj(fb)).real * BOXSIZE_SUPER ** 3 / RES ** 6
        del fa
        _, Paa_b, _ = _bin_radially(Paa, kmag, edges)
        _, Pab_b, _ = _bin_radially(Pab, kmag, edges)
        fields[lbl] = (Paa_b, Pab_b / onp.sqrt(Paa_b * Pbb_b), d)

    print(f"{'arm':32s} | {'r(0.1)':>8s} {'r(0.2)':>8s} {'r(0.3)':>8s} | "
          f"{'P(0.1)':>8s} {'P(0.2)':>8s} {'P(0.3)':>8s}")
    print("-" * 100)
    for lbl, (Paa_b, r, _) in fields.items():
        ratio = Paa_b / Pbb_b
        def at(kt):
            i = int(onp.argmin(onp.abs(k - kt))); return r[i], ratio[i]
        v = [at(x) for x in (0.1, 0.2, 0.3)]
        print(f"{lbl:32s} | " + " ".join(f"{a:8.4f}" for a, _ in v) + " | "
              + " ".join(f"{b:8.4f}" for _, b in v))

    print(f"\n{'='*100}\nBAND k<=0.3, BEFORE and AFTER a fitted T(k) nuisance\n{'='*100}")
    print(f"{'arm':32s} | {'max|dP| raw':>12s} {'max|dP| post-T':>15s} | "
          f"{'max(1-r)':>10s} | {'nats raw':>10s} {'nats post-T':>12s}   decomposition")
    print("-" * 140)
    for lbl, (Paa_b, r, _) in fields.items():
        m = (k > 0) & (k <= 0.3)
        T_meas = onp.sqrt(onp.maximum(Paa_b / Pbb_b, 0.0))
        w = onp.sqrt(nm[m])
        sol = least_squares(lambda c: (1.0 - c[0] * k[m] ** 2 - c[1] * k[m] ** 4
                                       - T_meas[m]) * w, [0.5, 0.0])
        T_fit = 1.0 - sol.x[0] * k ** 2 - sol.x[1] * k ** 4
        eps = T_meas / T_fit - 1.0
        raw_dP = onp.max(onp.abs(Paa_b[m] / Pbb_b[m] - 1.0))
        post_dP = onp.max(onp.abs((T_meas[m] / T_fit[m]) ** 2 - 1.0))
        perr_raw = 1.0 + T_meas ** 2 - 2.0 * r * T_meas
        perr_post = 2.0 * (1.0 - r) + eps ** 2
        nat_raw = 0.5 * onp.sum(nm[m] * perr_raw[m] * B_E ** 2 * Pbb_b[m] / p_noise(k[m]))
        nat_post = 0.5 * onp.sum(nm[m] * perr_post[m] * B_E ** 2 * Pbb_b[m] / p_noise(k[m]))
        nat_phase = 0.5 * onp.sum(nm[m] * (2.0 * (1.0 - r[m])) * B_E ** 2 * Pbb_b[m]
                                  / p_noise(k[m]))
        nat_misfit = 0.5 * onp.sum(nm[m] * (eps[m] ** 2) * B_E ** 2 * Pbb_b[m] / p_noise(k[m]))
        print(f"{lbl:32s} | {raw_dP*100:11.2f}% {post_dP*100:14.2f}% | "
              f"{onp.max(1-r[m]):10.3e} | {nat_raw:10.4g} {nat_post:12.4g}"
              f" = {nat_phase:9.4g}(phase) + {nat_misfit:8.3g}(T misfit)")
        out["arms"].append({"arm": lbl, "band": "k<=0.3",
                            "T_fit_c1": float(sol.x[0]), "T_fit_c2": float(sol.x[1]),
                            "max_abs_dP_raw": float(raw_dP),
                            "max_abs_dP_post_T": float(post_dP),
                            "max_1_minus_r": float(onp.max(1 - r[m])),
                            "nats_raw": float(nat_raw), "nats_post_T": float(nat_post),
                            "nats_phase_only": float(nat_phase),
                            "nats_T_misfit": float(nat_misfit)})

    a, b = "res_pm=512 N_P=16 (baseline)", "res_pm=512 N_P=16 +pallas"
    if a in fields and b in fields:
        da, db = fields[a][2], fields[b][2]
        rel = float(onp.max(onp.abs(da - db)) / onp.std(da))
        print(f"\nPALLAS REGRESSION (end-to-end density, res_pm=512 N_P=16): "
              f"max|d|/std = {rel:.3e}")
        out["pallas_regression_max_rel"] = rel

    p = RESULTS_DIR / "tk_k03_accuracy.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
