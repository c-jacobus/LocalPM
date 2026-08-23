"""Seed-variance check plot for the res_super=512 multi-chunk tiling anomaly (RESULTS.md,
twenty-second session's open question, continued in this session). Plots the FULL r(k)/P(k)
diagnostics for tag="512_seed1" (this session's `multi_chunk_resolution_scan_seedcheck.py`,
seed=1) and marks where seed=0's own committed anomaly sits (P_ratio=1.15254 relative deviation
i.e. P_ratio~1.153 -- actually the committed max_ampdev_science_band=0.15254 at k~k_F=0.00628,
per RESULTS.md's twenty-second-session narrative and `results/p_suite/
multi_chunk_resolution_scan_512.json`) as a reference marker, since seed=0's raw density-field
caches were produced on a different filesystem (the original Sherlock run) and are not available
here to replot in full -- only its committed scalar summary travelled with the repo. This is an
intentional, disclosed asymmetry: a fresh full curve for seed=1 against a single anecdotal
reference point for seed=0, sufficient to answer the actual question (does seed=1 show a
comparably large low-k outlier, or does it look ordinary like 128/256's ~0.003-0.005 range) without
paying to regenerate seed=0's expensive monolithic 512^3 reference a second time.

Reuses the cached monolithic/chunk arrays from this session's `multi_chunk_resolution_scan_
seedcheck.py` run ($SCRATCH/hyppm_runs/multichunk_ic_cache/) -- pure post-processing, no GPU
needed.
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyppm import diagnostics
from multi_chunk_resolution_scan import chunk_bounds, N_CHUNKS_PER_AXIS, BOXSIZE_TARGET

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "multichunk_ic_cache"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES_SUPER = 512
TAG_NEW = "512_seed1"
SEED0_JSON = RESULTS_DIR / "multi_chunk_resolution_scan_512.json"
K_F_SUPER = 2 * onp.pi / BOXSIZE_TARGET  # 0.00628


def load_fields(tag, res_super):
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    delta_mono = onp.load(CACHE_DIR / f"mono_{tag}.npy")
    assembled = onp.zeros((res_super,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                delta_c_core = onp.load(CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy")
                assembled[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_c_core
    return assembled, delta_mono


def main():
    with open(SEED0_JSON) as f:
        seed0 = json.load(f)
    seed0_ampdev = seed0["max_ampdev_science_band"]
    seed0_1mr = seed0["max_1mr_science_band"]
    print(f"seed=0 (committed): max_ampdev_science_band={seed0_ampdev:.5f}  "
         f"max_1mr_science_band={seed0_1mr:.5f}  (RESULTS.md: located at k~k_F={K_F_SUPER:.5f})")

    assembled, delta_mono = load_fields(TAG_NEW, RES_SUPER)
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(
        jnp.asarray(assembled), jnp.asarray(delta_mono), BOXSIZE_TARGET)
    k_t, p_asm, n_modes_t = diagnostics.power_spectrum(jnp.asarray(assembled), BOXSIZE_TARGET)
    _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE_TARGET)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = onp.asarray(p_asm / p_mono)

    valid_t = onp.asarray(n_modes_t) > 0
    lowest = int(onp.argmax(valid_t))
    print(f"seed=1 (fresh): lowest valid k_t={float(k_t[lowest]):.5f}  "
         f"P_ratio={float(t_k[lowest]):.4f}  max|amp-1| (k<0.1)="
         f"{float(onp.max(onp.abs(t_k[valid_t & (onp.asarray(k_t) <= 0.1)] - 1))):.5f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)

    valid_r = onp.asarray(n_modes_r) > 0
    mask = valid_r & (onp.asarray(k_r) <= 0.12)
    axes[0, 0].semilogy(onp.asarray(k_r)[mask], 1 - onp.asarray(r_k)[mask], color="tab:red",
                        label="seed=1 (fresh)", marker="o", ms=3)
    axes[0, 0].axhline(seed0_1mr, color="tab:blue", ls="--", lw=1.3,
                       label=f"seed=0 max(1-r) k<0.1 = {seed0_1mr:.4f} (committed)")
    axes[0, 0].axvline(0.1, color="gray", ls=":", lw=1)
    axes[0, 0].set_xlabel("k [h/Mpc]"); axes[0, 0].set_ylabel("1 - r(k)")
    axes[0, 0].set_title("Cross-correlation deficit, res_super=512")
    axes[0, 0].legend(fontsize=8)

    mask_t = valid_t & (onp.asarray(k_t) <= 0.12)
    axes[0, 1].plot(onp.asarray(k_t)[mask_t], t_k[mask_t], color="tab:red",
                    label="seed=1 (fresh)", marker="o", ms=3)
    axes[0, 1].axhline(1.0, color="gray", ls="--", lw=1)
    axes[0, 1].axhline(1.0 + seed0_ampdev, color="tab:blue", ls="--", lw=1.3,
                       label=f"seed=0 max|amp-1| k<0.1 = {seed0_ampdev:.4f} (committed, at k~k_F)")
    axes[0, 1].axvline(0.1, color="gray", ls=":", lw=1)
    axes[0, 1].set_xlabel("k [h/Mpc]"); axes[0, 1].set_ylabel("P_assembled / P_mono")
    axes[0, 1].set_title("Power ratio, res_super=512")
    axes[0, 1].legend(fontsize=8)

    # Low-k zoom: the specific region seed=0's spike (k~k_F=0.00628) lives in.
    k_zoom_max = 8 * K_F_SUPER
    mask_zoom_r = valid_r & (onp.asarray(k_r) <= k_zoom_max)
    axes[1, 0].plot(onp.asarray(k_r)[mask_zoom_r], 1 - onp.asarray(r_k)[mask_zoom_r], color="tab:red",
                    label="seed=1 (fresh)", marker="o", ms=5)
    axes[1, 0].axvline(K_F_SUPER, color="gray", ls=":", lw=1, label="k_F(super)")
    axes[1, 0].set_xlabel("k [h/Mpc]"); axes[1, 0].set_ylabel("1 - r(k)")
    axes[1, 0].set_title(f"Low-k zoom (k<{k_zoom_max:.3f}): 1-r(k)")
    axes[1, 0].legend(fontsize=8)

    mask_zoom_t = valid_t & (onp.asarray(k_t) <= k_zoom_max)
    axes[1, 1].plot(onp.asarray(k_t)[mask_zoom_t], t_k[mask_zoom_t], color="tab:red",
                    label="seed=1 (fresh)", marker="o", ms=5)
    axes[1, 1].axhline(1.0, color="gray", ls="--", lw=1)
    axes[1, 1].axhline(1.0 + seed0_ampdev, color="tab:blue", ls="--", lw=1.3,
                       label="seed=0's spike level (committed)")
    axes[1, 1].axvline(K_F_SUPER, color="gray", ls=":", lw=1, label="k_F(super)")
    axes[1, 1].set_xlabel("k [h/Mpc]"); axes[1, 1].set_ylabel("P_assembled / P_mono")
    axes[1, 1].set_title(f"Low-k zoom (k<{k_zoom_max:.3f}): power ratio")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("res_super=512 multi-chunk tiling: seed=1 (fresh) vs seed=0's committed anomaly\n"
                "-- does the low-k spike recur, or was it seed=0-specific sample variance?",
                fontsize=11)
    outpath = RESULTS_DIR / "multichunk_512_seedcheck_pk_diagnostics.png"
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved {outpath}")


if __name__ == "__main__":
    main()
