"""Visualize the buffer-width scan at res_super=512 (this session, following the edge-vacuum-
deficit root cause and the buffer-width fix): k-resolved P(k) ratio and r(k) vs the monolithic
DISCO-DJ reference, for buffer widths 50/100/150 Mpc/h. Same style/conventions as
`plot_multi_chunk_resolution_scan.py` (which plots vs RESOLUTION; this plots vs BUFFER WIDTH at
FIXED resolution).

Reuses cached per-chunk and monolithic-reference arrays -- no GPU/recomputation needed. Tag
naming: buf=100 is the pre-existing baseline under tag "512_seed1" (no "_buf100" suffix, predates
this session's buffer-width ablation); buf=50/150 use "512_seed1_buf{50,150}".
"""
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
BUF_CONFIGS = [(50, "512_seed1_buf50"), (100, "512_seed1"), (150, "512_seed1_buf150")]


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
    per_buf = {}
    for buf_mpc, tag in BUF_CONFIGS:
        assembled, delta_mono = load_fields(tag, RES_SUPER)

        k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(
            jnp.asarray(assembled), jnp.asarray(delta_mono), BOXSIZE_TARGET)
        k_t, p_asm, n_modes_t = diagnostics.power_spectrum(jnp.asarray(assembled), BOXSIZE_TARGET)
        _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE_TARGET)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_asm / p_mono

        per_buf[buf_mpc] = dict(k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k,
                                n_modes_t=n_modes_t)
        print(f"buf={buf_mpc} Mpc/h (tag={tag}): loaded + measured")

    # --- Combined overlay across all three buffer widths, k<0.1 science band ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {50: "tab:red", 100: "tab:orange", 150: "tab:green"}
    for buf_mpc, _ in BUF_CONFIGS:
        d = per_buf[buf_mpc]
        valid_r = d["n_modes_r"] > 0
        mask = valid_r & (d["k_r"] <= 0.12)
        ax[0].semilogy(d["k_r"][mask], 1 - d["r_k"][mask], color=colors[buf_mpc],
                      label=f"buffer={buf_mpc} Mpc/h", marker="o", ms=3)
    ax[0].axvline(0.1, color="gray", ls=":", lw=1, label="k=0.1 (science band edge)")
    ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("1 - r(k)")
    ax[0].set_title("Cross-correlation deficit vs buffer width (k<0.1 science band)")
    ax[0].legend(fontsize=8)

    for buf_mpc, _ in BUF_CONFIGS:
        d = per_buf[buf_mpc]
        valid_t = d["n_modes_t"] > 0
        mask = valid_t & (d["k_t"] <= 0.12)
        ax[1].plot(d["k_t"][mask], d["t_k"][mask], color=colors[buf_mpc],
                  label=f"buffer={buf_mpc} Mpc/h", marker="o", ms=3)
    ax[1].axhline(1.0, color="gray", ls="--", lw=1)
    ax[1].axvline(0.1, color="gray", ls=":", lw=1)
    ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel("P_assembled / P_mono")
    ax[1].set_title("Power ratio vs buffer width (k<0.1 science band)")
    ax[1].legend(fontsize=8)

    fig.suptitle("Multi-chunk tiling assembly vs DISCO-DJ: buffer-width scan, res_super=512 "
                "(twenty-fifth session)", fontsize=11)
    outpath = RESULTS_DIR / "bufwidth_scan_512_combined_pk.png"
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved {outpath}")

    # --- Full k-range version too (not just the science band) -- for completeness/context ---
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for buf_mpc, _ in BUF_CONFIGS:
        d = per_buf[buf_mpc]
        valid_r = d["n_modes_r"] > 0
        ax2[0].semilogy(d["k_r"][valid_r], 1 - d["r_k"][valid_r], color=colors[buf_mpc],
                       label=f"buffer={buf_mpc} Mpc/h")
    ax2[0].axvline(0.1, color="gray", ls=":", lw=1, label="k=0.1")
    k_nyq = onp.pi * RES_SUPER / BOXSIZE_TARGET
    ax2[0].axvline(k_nyq / 2, color="gray", ls="--", lw=1, label="k_Nyquist/2")
    ax2[0].set_xlabel("k [h/Mpc]"); ax2[0].set_ylabel("1 - r(k)"); ax2[0].set_xscale("log")
    ax2[0].set_title("Full k range")
    ax2[0].legend(fontsize=8)

    for buf_mpc, _ in BUF_CONFIGS:
        d = per_buf[buf_mpc]
        valid_t = d["n_modes_t"] > 0
        ax2[1].semilogx(d["k_t"][valid_t], d["t_k"][valid_t], color=colors[buf_mpc],
                       label=f"buffer={buf_mpc} Mpc/h")
    ax2[1].axhline(1.0, color="gray", ls="--", lw=1)
    ax2[1].axvline(0.1, color="gray", ls=":", lw=1)
    ax2[1].axvline(k_nyq / 2, color="gray", ls="--", lw=1)
    ax2[1].set_xlabel("k [h/Mpc]"); ax2[1].set_ylabel("P_assembled / P_mono")
    ax2[1].set_title("Full k range")
    ax2[1].legend(fontsize=8)

    fig2.suptitle("Buffer-width scan, res_super=512: full k-range context "
                 "(quote k<=k_Nyquist/2 only, per project convention)", fontsize=10)
    outpath2 = RESULTS_DIR / "bufwidth_scan_512_fullrange_pk.png"
    fig2.savefig(outpath2, dpi=150)
    plt.close(fig2)
    print(f"Saved {outpath2}")


if __name__ == "__main__":
    main()
