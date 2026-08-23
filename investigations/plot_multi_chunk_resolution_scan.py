"""Visualize the multi-chunk resolution scan (RESULTS.md, twenty-second session):
side-by-side 2D slices (assembled vs monolithic vs residual) and r(k)/P(k) comparisons, per
resolution and combined across resolutions to show the 256->512 reversal directly.

Reuses the cached per-chunk and monolithic-reference arrays from `multi_chunk_resolution_scan.py`
($SCRATCH/hyppm_runs/multichunk_ic_cache/) -- no GPU/recomputation needed, this is pure
post-processing of already-computed results.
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

RES_TARGETS = [128, 256, 512]
SLICE_THICKNESS_MPC = 15.625   # matches the gpc_volume convention (4 cells at dx=3.90625)


def log_density(delta, floor=-0.99):
    return onp.log10(1.0 + onp.maximum(delta, floor))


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
    per_res = {}
    for res_target in RES_TARGETS:
        tag = str(res_target)
        dx = BOXSIZE_TARGET / res_target
        thickness_cells = max(1, int(round(SLICE_THICKNESS_MPC / dx)))
        assembled, delta_mono = load_fields(tag, res_target)

        k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(
            jnp.asarray(assembled), jnp.asarray(delta_mono), BOXSIZE_TARGET)
        k_t, p_asm, n_modes_t = diagnostics.power_spectrum(jnp.asarray(assembled), BOXSIZE_TARGET)
        _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE_TARGET)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_asm / p_mono

        mid = res_target // 2
        lo, hi = mid - thickness_cells // 2, mid + thickness_cells // 2
        slice_asm = assembled[:, :, lo:hi].mean(axis=2)
        slice_mono = delta_mono[:, :, lo:hi].mean(axis=2)
        residual_slice = slice_asm - slice_mono

        per_res[res_target] = dict(
            k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
            slice_asm=slice_asm, slice_mono=slice_mono, residual_slice=residual_slice,
            dx=dx, thickness_cells=thickness_cells, mid=mid,
        )
        print(f"res={res_target}: loaded + measured, slice thickness={thickness_cells} cells "
             f"({thickness_cells*dx:.2f} Mpc)")

        # --- Per-resolution slice comparison (3-panel) ---
        log_asm = log_density(slice_asm)
        log_mono = log_density(slice_mono)
        extent = [0, BOXSIZE_TARGET, 0, BOXSIZE_TARGET]
        vmin = onp.percentile(onp.concatenate([log_asm.ravel(), log_mono.ravel()]), 1)
        vmax = onp.percentile(onp.concatenate([log_asm.ravel(), log_mono.ravel()]), 99.5)
        res_lim = onp.percentile(onp.abs(residual_slice), 99)

        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)
        im0 = axes[0].imshow(log_asm.T, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0].set_title(f"Assembled (8 chunks, res_super={res_target})\n$\\log_{{10}}(1+\\delta)$")
        axes[0].set_xlabel("$x$ [$h^{-1}$ Mpc]"); axes[0].set_ylabel("$y$ [$h^{-1}$ Mpc]")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(log_mono.T, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1].set_title("Monolithic reference\n$\\log_{10}(1+\\delta)$")
        axes[1].set_xlabel("$x$ [$h^{-1}$ Mpc]")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(residual_slice.T, origin="lower", extent=extent, cmap="RdBu_r",
                             vmin=-res_lim, vmax=res_lim)
        axes[2].set_title("Residual\n$\\delta_{\\rm assembled} - \\delta_{\\rm mono}$")
        axes[2].set_xlabel("$x$ [$h^{-1}$ Mpc]")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        fig.suptitle(f"Multi-chunk tiling, res_super={res_target}$^3$ (L_core=500, buffer=100 Mpc/h) "
                    f"| slice: {thickness_cells}-cell avg at index {mid}/{res_target}", fontsize=10)
        outpath = RESULTS_DIR / f"multi_chunk_resolution_scan_{tag}_slice.png"
        fig.savefig(outpath, dpi=150)
        plt.close(fig)
        print(f"Saved {outpath}")

        # --- Per-resolution r(k)/P(k) diagnostics (2-panel) ---
        valid_r = n_modes_r > 0
        valid_t = n_modes_t > 0
        fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        ax2[0].semilogx(k_r[valid_r], 1 - r_k[valid_r])
        ax2[0].axvline(0.1, color="gray", ls=":", lw=1, label="k=0.1 (science band edge)")
        ax2[0].set_xlabel("k [h/Mpc]"); ax2[0].set_ylabel("1 - r(k)"); ax2[0].set_yscale("log")
        ax2[0].set_title(f"Cross-correlation deficit, res_super={res_target}"); ax2[0].legend()

        ax2[1].semilogx(k_t[valid_t], t_k[valid_t])
        ax2[1].axhline(1.0, color="gray", ls="--", lw=1)
        ax2[1].axvline(0.1, color="gray", ls=":", lw=1)
        ax2[1].set_xlabel("k [h/Mpc]"); ax2[1].set_ylabel("P_assembled / P_mono")
        ax2[1].set_title("Power ratio")
        outpath2 = RESULTS_DIR / f"multi_chunk_resolution_scan_{tag}_pk_diagnostics.png"
        fig2.savefig(outpath2, dpi=150)
        plt.close(fig2)
        print(f"Saved {outpath2}")

    # --- Combined overlay across all three resolutions ---
    fig3, ax3 = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {128: "tab:blue", 256: "tab:orange", 512: "tab:green"}
    for res_target in RES_TARGETS:
        d = per_res[res_target]
        valid_r = d["n_modes_r"] > 0
        mask = valid_r & (d["k_r"] <= 0.12)
        ax3[0].semilogy(d["k_r"][mask], 1 - d["r_k"][mask], color=colors[res_target],
                        label=f"res_super={res_target}", marker="o", ms=3)
    ax3[0].axvline(0.1, color="gray", ls=":", lw=1)
    ax3[0].set_xlabel("k [h/Mpc]"); ax3[0].set_ylabel("1 - r(k)")
    ax3[0].set_title("Cross-correlation deficit vs resolution (k<0.1 science band)")
    ax3[0].legend()

    for res_target in RES_TARGETS:
        d = per_res[res_target]
        valid_t = d["n_modes_t"] > 0
        mask = valid_t & (d["k_t"] <= 0.12)
        ax3[1].plot(d["k_t"][mask], d["t_k"][mask], color=colors[res_target],
                   label=f"res_super={res_target}", marker="o", ms=3)
    ax3[1].axhline(1.0, color="gray", ls="--", lw=1)
    ax3[1].axvline(0.1, color="gray", ls=":", lw=1)
    ax3[1].set_xlabel("k [h/Mpc]"); ax3[1].set_ylabel("P_assembled / P_mono")
    ax3[1].set_title("Power ratio vs resolution (k<0.1 science band)")
    ax3[1].legend()

    fig3.suptitle("Multi-chunk tiling assembly: resolution scan, 128/256/512 (twenty-second session)",
                  fontsize=11)
    outpath3 = RESULTS_DIR / "multi_chunk_resolution_scan_combined_pk.png"
    fig3.savefig(outpath3, dpi=150)
    plt.close(fig3)
    print(f"Saved {outpath3}")


if __name__ == "__main__":
    main()
