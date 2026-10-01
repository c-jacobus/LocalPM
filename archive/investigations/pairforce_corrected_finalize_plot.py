"""Finalize step: load the already-cached pair-force-corrected fields (respm768, respm1024 --
each produced by a SEPARATE process invocation of `run_pairforce_corrected_single.py`, avoiding
the same-process res_pm=768->1024 OOM `run_pairforce_corrected_meshres_compare.py`'s own combined
main() hit) plus the already-cached UNCORRECTED baselines and real Quijote truth, and produce the
k-resolved P(k)-ratio / r(k) comparison plot -- no dynamics rerun, no GPU needed.
"""
import json
from pathlib import Path

import numpy as onp

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE, build_quijote_true_field
from run_pairforce_corrected_meshres_compare import load_fit, MESHRES_CACHE_DIR, OUT_CACHE_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def compare_vs_truth(delta, delta_truth, label):
    k, Pa, Pb, r, nm = power_and_cross(delta.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    valid = nm > 0
    for kmax in (0.1, 0.5, 1.0):
        band = valid & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.4f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)
    return k[valid], ratio[valid], r[valid]


def main():
    delta_truth = build_quijote_true_field()

    results = {}
    for res_pm in (768, 1024):
        c1, c2 = load_fit(res_pm)
        delta_uncorrected = onp.load(MESHRES_CACHE_DIR / f"delta_meshres{res_pm}.npy")
        delta_corrected = onp.load(OUT_CACHE_DIR / f"delta_pairforce_corrected_respm{res_pm}.npy")

        print(f"\n--- res_pm={res_pm} (c1={c1:.4e}, c2={c2:.4e}) ---", flush=True)
        k_u, ratio_u, r_u = compare_vs_truth(delta_uncorrected, delta_truth,
                                             f"res_pm={res_pm} UNCORRECTED")
        k_c, ratio_c, r_c = compare_vs_truth(delta_corrected, delta_truth,
                                             f"res_pm={res_pm} pair-force CORRECTED")
        results[res_pm] = {"k_u": k_u, "ratio_u": ratio_u, "r_u": r_u,
                          "k_c": k_c, "ratio_c": ratio_c, "r_c": r_c, "c1": c1, "c2": c2}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for col, res_pm in enumerate((768, 1024)):
        res = results[res_pm]
        ax = axes[0, col]
        ax.semilogx(res["k_u"], res["ratio_u"], "-", lw=1.5, color="tab:red", label="uncorrected")
        ax.semilogx(res["k_c"], res["ratio_c"], "-", lw=1.5, color="tab:blue",
                   label="pair-force corrected")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio (ours / real Quijote truth)")
        ax.set_title(f"res_pm={res_pm}: P(k) ratio vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.5, 1.5)

        ax = axes[1, col]
        ax.semilogx(res["k_u"], res["r_u"], "-", lw=1.5, color="tab:red", label="uncorrected")
        ax.semilogx(res["k_c"], res["r_c"], "-", lw=1.5, color="tab:blue",
                   label="pair-force corrected")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
        ax.set_title(f"res_pm={res_pm}: phase correlation vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.9, 1.02)

    outpath = RESULTS_DIR / "pairforce_corrected_meshres_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)

    summary = {res_pm: {"c1": results[res_pm]["c1"], "c2": results[res_pm]["c2"]}
              for res_pm in results}
    with open(RESULTS_DIR / "pairforce_corrected_meshres_compare.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
