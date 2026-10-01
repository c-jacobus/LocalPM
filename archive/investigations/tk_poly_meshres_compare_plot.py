"""Compares the degree-6 lambda_disc-polynomial-corrected fields against the already-cached
uncorrected baselines and real Quijote ground truth, for res_pm in (384, 512, 768); produces one
spectral-ratio plot (P_ratio(k), r(k), before/after) and one before/after density-slice image per
resolution. Pure CPU/plotting, no GPU needed -- reads already-cached .npy fields only.
"""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE, build_quijote_true_field
from tk_poly_meshres_run import MESHRES_CACHE_DIR, OUT_CACHE_DIR, DEGREE

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RES_PMS = (384, 512, 768)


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
    for res_pm in RES_PMS:
        delta_u = onp.load(MESHRES_CACHE_DIR / f"delta_meshres{res_pm}.npy")
        delta_c = onp.load(OUT_CACHE_DIR / f"delta_tk_poly_deg{DEGREE}_respm{res_pm}.npy")
        print(f"\n--- res_pm={res_pm} ---", flush=True)
        k_u, ratio_u, r_u = compare_vs_truth(delta_u, delta_truth, f"res_pm={res_pm} UNCORRECTED")
        k_c, ratio_c, r_c = compare_vs_truth(delta_c, delta_truth,
                                             f"res_pm={res_pm} tk_poly deg{DEGREE} CORRECTED")
        results[res_pm] = dict(delta_u=delta_u, delta_c=delta_c, k_u=k_u, ratio_u=ratio_u, r_u=r_u,
                              k_c=k_c, ratio_c=ratio_c, r_c=r_c)

    # spectral-ratio plot: one figure, 2 rows (P_ratio, r) x 3 columns (res_pm)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for col, res_pm in enumerate(RES_PMS):
        res = results[res_pm]
        ax = axes[0, col]
        ax.semilogx(res["k_u"], res["ratio_u"], "-", lw=1.5, color="tab:red", label="uncorrected")
        ax.semilogx(res["k_c"], res["ratio_c"], "-", lw=1.5, color="tab:blue",
                   label=f"tk_poly deg{DEGREE}")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio (ours / real Quijote truth)")
        ax.set_title(f"res_pm={res_pm}: P(k) ratio vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.3, 1.6)

        ax = axes[1, col]
        ax.semilogx(res["k_u"], res["r_u"], "-", lw=1.5, color="tab:red", label="uncorrected")
        ax.semilogx(res["k_c"], res["r_c"], "-", lw=1.5, color="tab:blue",
                   label=f"tk_poly deg{DEGREE}")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
        ax.set_title(f"res_pm={res_pm}: phase correlation vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.85, 1.02)

    outpath = RESULTS_DIR / f"tk_poly_deg{DEGREE}_meshres_spectral_ratio.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)

    # density-slice plot: 2 rows (before/after) x 3 columns (res_pm), same thin slice each
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    slice_thickness_mpc = 20.0
    for col, res_pm in enumerate(RES_PMS):
        res = results[res_pm]
        n = RES_PARTICLE
        dx_analysis = BOXSIZE_SUPER / n
        n_slice = max(1, int(round(slice_thickness_mpc / dx_analysis)))
        for row, (tag, delta) in enumerate([("uncorrected", res["delta_u"]),
                                            (f"tk_poly deg{DEGREE}", res["delta_c"])]):
            img = (delta[:, :, :n_slice].mean(axis=2) + 1.0)
            ax = axes2[row, col]
            im = ax.imshow(img.T, origin="lower", norm=LogNorm(vmin=0.1, vmax=10.0),
                          cmap="gray_r", extent=[0, BOXSIZE_SUPER, 0, BOXSIZE_SUPER],
                          interpolation="nearest")
            ax.set_title(f"res_pm={res_pm}, {tag}")
            ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    outpath2 = RESULTS_DIR / f"tk_poly_deg{DEGREE}_meshres_density_slices.png"
    fig2.savefig(outpath2, dpi=140)
    print(f"Saved {outpath2}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
