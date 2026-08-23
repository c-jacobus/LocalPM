"""Final comparison across all tested correction variants, per explicit user request to evaluate
candidate mechanics fixes for the r(k)/P(k) gap and report their impact. Compares:
  baseline: tiled 2x2x2, 100 Mpc/h buffer, tapered upsample, warm-start relaxation -- NO composite-
            ratio force correction, NO cross-step phi growth-scaled predictor, N_p=6.
  v2:       baseline + composite-ratio force correction + growth-scaled warm-start predictor, N_p=6.
  v3:       v2 + N_p=16 (finer BullFrog time resolution, testing the "few large steps under-
            produce small-scale power" hypothesis against a static force-correction hypothesis).
P(k) reported against Abacus's OWN OFFICIAL precomputed spectrum (not the contaminated 3%-
subsample reduction). r(k) reported against the 3%-subsample field directly (verified robust to
deconvolution choice). All spectral plots use log-k per explicit user instruction, going forward.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table

from hyppm.diagnostics import power_spectrum, cross_power_spectrum
from abacus_matched_ic_500mpc_tiled import RES_CORE_TOTAL, BOXSIZE_CORE_TOTAL, DX
from abacus_matched_ic_500mpc_openboundary import deconvolve

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
POWER_DIR = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/power/"
            "AbacusSummit_base_c000_ph000/z0.200")

N_PART_CORE = dict(baseline=23219951, v2=23216153, v3=23215956)
FIELD_PATH = dict(baseline="/tmp/delta_ours_deconv.npy", v2="/tmp/delta_v2_deconv.npy",
                 v3="/tmp/delta_v3_deconv.npy")
LABELS = dict(baseline="baseline (N_p=6, no force correction)",
             v2="v2 (+composite-ratio force corr. +growth-scaled warm start)",
             v3="v3 (v2 + N_p=16)")
COLORS = dict(baseline="#2a6f97", v2="#c1440e", v3="#3a923a")


def load_official_spectrum(label="pack9"):
    t = Table.read(f"{POWER_DIR}/{label}/power_nfft2048.csv", format="ascii.ecsv")
    kavg = onp.asarray(t["kavg"], dtype=onp.float64)
    power = onp.asarray(t["power"], dtype=onp.float64)
    valid = ~onp.isnan(kavg) & (kavg > 0)
    return kavg[valid], power[valid]


def main():
    delta_abacus_deconv = onp.load("/tmp/delta_abacus_deconv.npy")

    kavg_off, power_off = load_official_spectrum("pack9")
    n_bins = RES_CORE_TOTAL // 2

    results = {}
    for tag in ("baseline", "v2", "v3"):
        delta = onp.load(FIELD_PATH[tag])
        n_part = N_PART_CORE[tag]
        P_shot = BOXSIZE_CORE_TOTAL ** 3 / n_part

        k_c, P_binned, n_modes = power_spectrum(delta, BOXSIZE_CORE_TOTAL, n_bins=n_bins)
        P_signal = P_binned - P_shot
        _, P_abacus_binned, n_modes_a = power_spectrum(delta_abacus_deconv, BOXSIZE_CORE_TOTAL,
                                                        n_bins=n_bins)
        _, C, _ = cross_power_spectrum(delta, delta_abacus_deconv, BOXSIZE_CORE_TOTAL, n_bins=n_bins)

        valid = (n_modes > 0) & (n_modes_a > 0)
        P_official_interp = onp.interp(k_c[valid], kavg_off, power_off)
        P_ratio = P_signal[valid] / P_official_interp
        r_k = C[valid] / onp.sqrt(onp.clip(P_binned[valid] * P_abacus_binned[valid], 1e-300, None))

        results[tag] = dict(k=k_c[valid], P_ratio=P_ratio, r_k=r_k, n_modes=n_modes[valid])

    k_nyq = onp.pi * RES_CORE_TOTAL / BOXSIZE_CORE_TOTAL
    print(f"=== Corrections summary (k_Nyq={k_nyq:.3f}, dx={DX:.4f} Mpc/h) ===", flush=True)
    print(f"{'k':>8s} " + " ".join(f"{'P_'+t:>10s}" for t in ('baseline', 'v2', 'v3')) +
         " " + " ".join(f"{'r_'+t:>10s}" for t in ('baseline', 'v2', 'v3')), flush=True)
    k_ref = results["baseline"]["k"]
    for kk in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 1.8):
        row_p = [onp.interp(kk, results[t]["k"], results[t]["P_ratio"]) for t in ("baseline", "v2", "v3")]
        row_r = [onp.interp(kk, results[t]["k"], results[t]["r_k"]) for t in ("baseline", "v2", "v3")]
        print(f"{kk:8.3f} " + " ".join(f"{v:10.4f}" for v in row_p) + " " +
             " ".join(f"{v:10.4f}" for v in row_r), flush=True)

    for tag in ("baseline", "v2", "v3"):
        r = results[tag]
        mask_sci = r["k"] <= 0.1
        mask_k1 = r["k"] <= 1.0
        print(f"\n{tag}: P_ratio k<=0.1 mean={r['P_ratio'][mask_sci].mean():.4f}  "
             f"r(k) k<=0.1 mean={onp.nanmean(r['r_k'][mask_sci]):.4f}", flush=True)
        print(f"  Fraction of k<=1.0 bins with |P_ratio-1|<=1%: "
             f"{(onp.abs(r['P_ratio'][mask_k1]-1)<=0.01).mean()*100:.1f}%  "
             f"with r(k)>=0.99: {(r['r_k'][mask_k1]>=0.99).mean()*100:.1f}%", flush=True)

    with open(RESULTS_DIR / "abacus_matched_ic_500mpc_corrections_summary.json", "w") as f:
        json.dump({t: {kk: vv.tolist() for kk, vv in r.items()} for t, r in results.items()}, f,
                  indent=2)

    # --- Figure: log-k axis throughout, per explicit user instruction going forward ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10), sharex=True)
    for tag in ("baseline", "v2", "v3"):
        r = results[tag]
        ax1.plot(r["k"], r["P_ratio"], "o-", ms=2.5, lw=0.9, color=COLORS[tag], label=LABELS[tag])
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax1.axvline(1.0, color="gray", lw=0.8, ls="-.")
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus,\ OFFICIAL}$")
    ax1.set_title("P(k) ratio vs Abacus's official spectrum -- corrections comparison (log k)")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0.5, 2.0)

    for tag in ("baseline", "v2", "v3"):
        r = results[tag]
        ax2.plot(r["k"], r["r_k"], "o-", ms=2.5, lw=0.9, color=COLORS[tag], label=LABELS[tag])
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2.axvline(1.0, color="gray", lw=0.8, ls="-.", label="k=1.0")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)"); ax2.set_ylabel(r"$r(k)$")
    ax2.set_title("r(k) vs the 3%-subsample field -- corrections comparison (log k)")
    ax2.legend(fontsize=8)
    ax2.set_ylim(-0.1, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_matched_ic_500mpc_corrections_summary.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
