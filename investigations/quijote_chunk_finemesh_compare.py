"""Compresses the finemesh sweep (`quijote_chunk_finemesh_run.py`, F=1,2,3,...) plus the
whole-box (unchunked) reference into ONE figure: P(k) ratio and r(k), all evaluated over the
IDENTICAL 250 Mpc/h core region (native grid range [0,128) per axis) against Quijote's own real
ground truth cropped the same way -- isolating force-mesh fineness as the only variable across
the sweep, per direct user request ("does improvement look monotonic with resolution").

Methodological caveat, stated once here rather than buried: every quantity compared (ground
truth, whole-box-ours, each F-level's own core-owned particles) is a HARD CROP of a larger
periodic volume, analyzed as if it were its own small periodic box. This project's own standing
rule (CLAUDE.md) is that such a crop is leakage-convolved relative to the true spectrum, worst at
low k -- but since every quantity here shares the IDENTICAL crop (same 250 Mpc/h core, same code),
that leakage is a common-mode systematic, not something that differentially favors one F level
over another. RELATIVE comparisons across the sweep (is F=2 better than F=1? is the trend
monotonic?) are the point of this figure and are not undermined by the shared leakage; absolute
P_ratio/r(k) values should not be over-interpreted as the final, decisive number the way the
whole-box (no-crop) tests elsewhere in this project are.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched,
)
from quijote_chunk_finemesh_run import (
    CACHE_DIR, RES_CORE_NATIVE, BOXSIZE_CORE,
)
from quijote_realphase_wholebox_compare import CACHE_DIR as WHOLEBOX_CACHE_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
})


def crop_native_core(path):
    """Real-space crop of an already-deconvolved, native-resolution (512^3) cached field down
    to the SAME [0,128) native core block used by the finemesh sweep."""
    full = onp.load(path, mmap_mode="r")
    return onp.asarray(full[:RES_CORE_NATIVE, :RES_CORE_NATIVE, :RES_CORE_NATIVE])


def level_delta_from_owned_particles(npz_path):
    d = onp.load(npz_path)
    pos = d["pos_global"]
    in_core = d["in_core"]
    pos_owned = pos[in_core]
    n_owned = pos_owned.shape[0]
    assert n_owned == RES_CORE_NATIVE ** 3, (
        f"ownership count mismatch: {n_owned} != {RES_CORE_NATIVE**3}")
    delta = onp.asarray(scatter_batched(jnp.asarray(pos_owned, dtype=jnp.float64), n_owned,
                                        RES_CORE_NATIVE, BOXSIZE_CORE, 64, 2,
                                        batch_size=n_owned))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_owned) / n_owned
    print(f"  [{npz_path.name}] mass audit: sum(1+delta)={mass_total:.6f} "
         f"(expect {n_owned}), rel_err={rel_err:.3e}, F={int(d['F'])}, "
         f"res_local_mesh={int(d['res_local_mesh'])}, dx_local_mesh={float(d['dx_local_mesh']):.6f}, "
         f"wall_time_s={float(d['wall_time_s']):.1f}", flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"
    return deconvolve_full(delta, BOXSIZE_CORE, worder=2), dict(d)


def main():
    print("=== building the cropped ground truth and whole-box reference (cheap -- reusing "
         "already-cached native-resolution fields, no new compute) ===", flush=True)
    delta_truth = crop_native_core(WHOLEBOX_CACHE_DIR / "quijote_true_delta_deconv_res512_z0.npy")
    delta_wholebox = crop_native_core(
        WHOLEBOX_CACHE_DIR / "our_wholebox_realphase_delta_deconv512.npy")

    levels = []  # (label, delta, F, dx_local_mesh)
    k1, P1, P2, r1, n_modes1 = power_and_cross(delta_wholebox.astype(onp.float64),
                                               delta_truth.astype(onp.float64),
                                               BOXSIZE_CORE, n_bins=RES_CORE_NATIVE // 2)
    levels.append(("whole-box (no chunking, dx=1.953)", k1, P1, P2, r1, n_modes1, None, 1.953125))

    print("\n=== finemesh sweep levels ===", flush=True)
    for F in (1, 2, 3, 4, 5, 6):
        npz_path = CACHE_DIR / f"level_F{F}.npz"
        if not npz_path.exists():
            print(f"  F={F}: not yet available, skipping", flush=True)
            continue
        delta_f, meta = level_delta_from_owned_particles(npz_path)
        k, Pa, Pb, r, n_modes = power_and_cross(delta_f.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_CORE, n_bins=RES_CORE_NATIVE // 2)
        dx_local = float(meta["dx_local_mesh"])
        levels.append((f"chunked F={F} (dx_mesh={dx_local:.4f})", k, Pa, Pb, r, n_modes, F, dx_local))

    print("\n=== summary (k<=0.5, matching KALEIDO's own target range) ===", flush=True)
    summary = []
    for label, k, Pa, Pb, r, n_modes, F, dx_local in levels:
        valid = (n_modes > 0) & (k <= 0.5)
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        dev = onp.abs(ratio[valid] - 1)
        print(f"{label:38s}  mean(P_ratio)={onp.nanmean(ratio[valid]):.4f}  "
             f"max|P_ratio-1|={onp.nanmax(dev):.4f}  max(1-r)={onp.nanmax(1-r[valid]):.4e}",
             flush=True)
        summary.append({"label": label, "F": F, "dx_local_mesh": dx_local,
                        "mean_P_ratio_k_le_0p5": float(onp.nanmean(ratio[valid])),
                        "max_abs_P_ratio_minus1_k_le_0p5": float(onp.nanmax(dev)),
                        "max_1_minus_r_k_le_0p5": float(onp.nanmax(1 - r[valid]))})

    with open(RESULTS_DIR / "quijote_chunk_finemesh_compare.json", "w") as f:
        json.dump({"summary": summary,
                  "res_core_native": RES_CORE_NATIVE, "boxsize_core": BOXSIZE_CORE,
                  "levels": [{"label": l[0], "F": l[6], "dx_local_mesh": l[7],
                              "k": l[1].tolist(), "P_ratio": (l[2] / l[3]).tolist(),
                              "r": l[4].tolist(), "n_modes": l[5].tolist()}
                             for l in levels]}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    n_levels = len(levels)

    ax = axes[0]
    for i, (label, k, Pa, Pb, r, n_modes, F, dx_local) in enumerate(levels):
        valid = (n_modes > 0) & (k <= 0.5)
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        color = "black" if F is None else cmap(i / max(1, n_levels - 1))
        ls = "--" if F is None else "-"
        ax.semilogx(k[valid], ratio[valid], ls, marker="o", ms=3, color=color, label=label)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08, label="1% target")
    ax.axvline(0.1, color="gray", ls=":", lw=0.7)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$ (cropped 250 Mpc/h core)")
    ax.set_title("P(k) ratio vs force-mesh fineness")
    ax.set_ylim(0.5, 1.5)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for i, (label, k, Pa, Pb, r, n_modes, F, dx_local) in enumerate(levels):
        valid = (n_modes > 0) & (k <= 0.5)
        color = "black" if F is None else cmap(i / max(1, n_levels - 1))
        ls = "--" if F is None else "-"
        ax.semilogx(k[valid], r[valid], ls, marker="o", ms=3, color=color, label=label)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08, label="1% target")
    ax.axvline(0.1, color="gray", ls=":", lw=0.7)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k) (cropped 250 Mpc/h core)")
    ax.set_title("Phase correlation vs force-mesh fineness")
    ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Quijote finemesh sweep: same 250 Mpc/h core, same particles -- only the LOCAL "
                f"force-mesh resolution differs (N_P={16})", fontsize=12)

    outpath = RESULTS_DIR / "quijote_chunk_finemesh_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
