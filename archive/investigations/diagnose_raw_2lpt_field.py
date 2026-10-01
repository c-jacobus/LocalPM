"""Cheapest remaining diagnostic: does the RAW 2LPT-displaced density/potential field -- computed
directly on the FULL RES_SUPER=1104 super-box, with NO chunk extraction, NO ghost decoupling, NO
open-boundary dynamics at all -- already show grid-aligned artifacts? Every isolated, smaller-scale
test (RES_SUPER in {592,600,588}, all clean) has ruled out wraparound, ghost-index rounding,
decoupling degree/presence, a_end/duration, and TAU as the cause. The one untested variable is
RES_SUPER=1104 itself (2^4*3*23 -- a less "FFT-friendly" factorization than the smaller test sizes,
e.g. 600=2^3*3*5^2, 592=2^4*37, 588=2^2*3*7^2) -- if the 2LPT computation's own FFT-based Poisson
solve has reduced numerical accuracy at this specific size (a real possibility for sizes with a
large, non-power-of-2/3/5/7 prime factor), it would show up as a grid-aligned defect ALREADY
present in the bare potential field, before any chunking/dynamics.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit

IC_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone4_cache_res256/superbox_ic_res1104_box4312_seed0.npz"
RES_SUPER = 1104
BOXSIZE_SUPER = 4312.5

if __name__ == "__main__":
    t0 = time.time()
    with onp.load(IC_PATH) as d:
        q_grid = d["q_grid"]; gp_grid = d["grad_phi_ini_grid"]; gm_grid = d["grad_inv_mu2_grid"]
    print(f"loaded in {time.time()-t0:.1f}s, shape={q_grid.shape}")

    # A representative D_mid/E_mid matching chunk1's own dynamics roughly midway through its run
    # (D~0.6ish typical for these z's; exact value doesn't matter -- looking for a GRID artifact,
    # not a precise physical comparison).
    D_mid, E_mid = 0.6, 0.6

    with jax.default_device(jax.devices("cpu")[0]):
        q_full = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
        gp_full = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
        gm_full = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
        n_part_full = q_full.shape[0]
        del q_grid, gp_grid, gm_grid
        chunk_size_full = max(1, n_part_full // 64)

        t1 = time.time()
        x_2lpt_full = q_full + D_mid * gp_full + E_mid * gm_full
        mesh0_super = jnp.zeros((RES_SUPER,) * 3, dtype=jnp.float64)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RES_SUPER, BOXSIZE_SUPER,
                                  dtype_num=64, worder=2, chunk_size=chunk_size_full)
        print(f"scattered in {time.time()-t1:.1f}s")

        t2 = time.time()
        phi_2lpt_full = onp.asarray(driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER))
        print(f"FFT-solved in {time.time()-t2:.1f}s")
        delta_2lpt_full = onp.asarray(delta_2lpt_full)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/raw_2lpt_field_stats.npz",
             delta_slice=delta_2lpt_full[:, :, 500:540].mean(axis=2),
             phi_slice=phi_2lpt_full[:, :, 500:540].mean(axis=2))

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    slab_delta = delta_2lpt_full[:, :, 500:540].mean(axis=2)
    axes[0].imshow(slab_delta.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("raw 2LPT delta, full 1104^3 box, z-slab [500:540]")
    slab_phi = phi_2lpt_full[:, :, 500:540].mean(axis=2)
    im = axes[1].imshow(slab_phi.T, origin="lower", cmap="RdBu_r")
    axes[1].set_title("raw 2LPT phi (FFT-solved), same slab")
    fig.colorbar(im, ax=axes[1])
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/raw_2lpt_field.png", dpi=140)

    # Also zoom into chunk1's own local region specifically (global x in [258,590) roughly, per the
    # earlier logs) at fine resolution, to directly check for grid-alignment right where the
    # ringing appears in the real pipeline.
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    zoom = delta_2lpt_full[130:600, 0:400, 500:540].mean(axis=2)
    ax2.imshow(zoom.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    ax2.set_title("raw 2LPT delta, zoom on chunk1's own extraction region")
    fig2.tight_layout()
    fig2.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/raw_2lpt_field_zoom.png", dpi=140)
    print("saved")
    print("DONE")
