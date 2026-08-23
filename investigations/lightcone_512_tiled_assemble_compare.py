"""Assemble the 8 tiled sub-chunks (via Lagrangian ownership -- each sub-chunk keeps only particles
whose q_local grid index falls in its OWN owned 256^3 region, avoiding the Eulerian double-count/
gap issue this project already diagnosed and fixed elsewhere for exactly this kind of tiling), then
compute P(k)/r(k) against the periodic-ablation/spectral-reference baselines built from the SAME
(bigger) super-box's own core, and produce the final comparison figure.
"""
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.scatter_and_gather import scatter
from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast
from lightcone_512_tiled_extract import (
    N_CHUNKS_PER_AXIS, RES_SUB_CHUNK, BUF_CELLS, CACHE_DIR,
)

BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE
K_HALF_NYQ = K_NYQ / 2

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_subchunk_owned(ix, iy, iz=0, suffix=""):
    path = CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}{suffix}.npz"
    with onp.load(path) as d:
        pos_raw_final = d["pos_raw_final"]
        res_local = int(d["res_local"])
        buf_cells = int(d["buf_cells"])
        res_sub_chunk = int(d["res_sub_chunk"])

    assert res_local == res_sub_chunk + 2 * buf_cells
    idx = onp.arange(res_local)
    owned_1d = (idx >= buf_cells) & (idx < buf_cells + res_sub_chunk)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    owned_flat = owned_3d.reshape(-1)
    assert owned_flat.sum() == res_sub_chunk ** 3, (
        f"expected {res_sub_chunk**3} owned particles, got {owned_flat.sum()}")

    pos_owned = pos_raw_final[owned_flat]
    print(f"  sub-chunk ({ix},{iy},{iz}): {pos_raw_final.shape[0]} total, "
         f"{pos_owned.shape[0]} owned", flush=True)
    return pos_owned


def scatter_to_mesh(pos, boxsize=BOXSIZE, res=RES):
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def report(label, delta_a, delta_b, name_a, name_b):
    k, r, n = cross_correlation_coefficient_fast(delta_a, delta_b, BOXSIZE)
    _, p_a, _ = power_spectrum_fast(delta_a, BOXSIZE)
    _, p_b, _ = power_spectrum_fast(delta_b, BOXSIZE)
    ratio = onp.where(p_a > 0, p_b / p_a, onp.nan)
    valid = (n > 0) & (k <= K_HALF_NYQ)
    band = valid & (k < 0.1)
    print(f"\n{label} ({name_a} vs {name_b}):", flush=True)
    print(f"  k<=k_Nyq/2={K_HALF_NYQ:.3f}: max(1-r)={onp.nanmax(1-r[valid]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[valid]-1)):.4e}", flush=True)
    print(f"  k<0.1 (science band):        max(1-r)={onp.nanmax(1-r[band]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[band]-1)):.4e}", flush=True)
    return k, r, ratio, n


def main(suffix="", fig_name="lightcone_512_tiled_pk_comparison.png"):
    t0 = time.time()
    print(f"=== assembling 8 sub-chunks via Lagrangian ownership (suffix={suffix!r}) ===", flush=True)
    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                all_pos.append(load_subchunk_owned(ix, iy, iz, suffix=suffix))
    pos_tiled = onp.concatenate(all_pos, axis=0)
    del all_pos
    expected_total = (N_CHUNKS_PER_AXIS * RES_SUB_CHUNK) ** 3
    print(f"... assembled {pos_tiled.shape[0]} particles (expected {expected_total}), "
         f"{time.time()-t0:.1f}s", flush=True)
    assert pos_tiled.shape[0] == expected_total

    delta_tiled = scatter_to_mesh(pos_tiled)
    del pos_tiled
    print(f"... tiled assembly scattered, {time.time()-t0:.1f}s", flush=True)

    with onp.load(CACHE_DIR / "periodic_ablation_tiled_core.npz") as d:
        pos_periodic = d["pos"]
    delta_periodic = scatter_to_mesh(pos_periodic)
    del pos_periodic
    print(f"... periodic-ablation (tiled-core) scattered, {time.time()-t0:.1f}s", flush=True)

    with onp.load(CACHE_DIR / "spectral_reference_tiled_core.npz") as d:
        pos_spectral = d["pos"]
    delta_spectral = scatter_to_mesh(pos_spectral)
    del pos_spectral
    print(f"... spectral-reference (tiled-core) scattered, {time.time()-t0:.1f}s", flush=True)

    k_tp, r_tp, ratio_tp, n_tp = report("tiled vs periodic-ablation (architecture-specific error)",
                                        delta_periodic, delta_tiled, "periodic", "tiled")
    k_ts, r_ts, ratio_ts, n_ts = report("tiled vs spectral-reference (combined: architecture + FD-vs-spectral)",
                                        delta_spectral, delta_tiled, "spectral", "tiled")
    k_ps, r_ps, ratio_ps, n_ps = report("periodic-ablation vs spectral-reference (pure FD-vs-spectral)",
                                        delta_spectral, delta_periodic, "spectral", "periodic")

    k_arr = k_tp

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    for name, delta, ls in [("tiled", delta_tiled, "-"), ("periodic", delta_periodic, "--"),
                            ("spectral", delta_spectral, ":")]:
        k, p, n = power_spectrum_fast(delta, BOXSIZE)
        v = (n > 0) & (k <= K_NYQ)
        ax.loglog(k[v], p[v], ls, label=name)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_HALF_NYQ, color="gray", ls="--", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k) [(Mpc/h)^3]")
    ax.set_title("P(k), tiled 2x2x2 assembly vs references\nRES=512, BOXSIZE=1000 Mpc/h")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    v = (n_tp > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_tp[v], label="tiled vs periodic")
    v = (n_ts > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_ts[v], label="tiled vs spectral")
    v = (n_ps > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_ps[v], label="periodic vs spectral")
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1 - r(k)")
    ax.set_yscale("log")
    ax.set_title("Phase accuracy (lower = better)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for label, ratio, n in [("tiled/periodic", ratio_tp, n_tp), ("tiled/spectral", ratio_ts, n_ts),
                            ("periodic/spectral", ratio_ps, n_ps)]:
        v = (n > 0) & (k_arr <= K_HALF_NYQ)
        ax.semilogx(k_arr[v], ratio[v], label=label)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio(k)")
    ax.set_title("Amplitude ratio")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    valid = (n_tp > 0) & (k_arr <= 0.1)
    ax.semilogx(k_arr[valid], 1 - r_tp[valid], "o-", ms=3, label="1-r (tiled vs periodic)")
    ax2 = ax.twinx()
    ax2.semilogx(k_arr[valid], onp.abs(ratio_tp[valid] - 1), "s-", ms=3, color="tab:orange",
                label="|P_ratio-1|")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1-r(k)", color="tab:blue")
    ax2.set_ylabel("|P_ratio(k)-1|", color="tab:orange")
    ax.set_title("Science band (k<0.1) detail")

    outpath = RESULTS_DIR / fig_name
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    fig_name = sys.argv[2] if len(sys.argv) > 2 else "lightcone_512_tiled_pk_comparison.png"
    main(suffix=suffix, fig_name=fig_name)
