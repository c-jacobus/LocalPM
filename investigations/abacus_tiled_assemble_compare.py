"""Assemble the 2x2x2=8 Abacus-cosmology tiled sub-chunks (Lagrangian ownership, per this
project's own established fix for the Eulerian double-count/gap defect -- each sub-chunk keeps
only particles whose q_local grid index falls in its OWN owned 256^3 region), then compare
k-resolved P(k)/r(k) against Abacus's own real, precomputed z=0.1 spectrum -- the chunked/mosaic
analogue of `abacus_res768_compare.py`'s own single-global-mesh comparison.

Assembled core: BOXSIZE=1000 Mpc/h, RES=512 (dx=1.953125 Mpc/h) -- 1.33x finer than the single-
global res_pm=768 test's own dx=2.604, via 8 independently-evolved 500 Mpc/h sub-chunks instead of
one global mesh.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm.diagnostics import _k_bins, _bin_radially

from abacus_tiled_extract import N_CHUNKS_PER_AXIS, RES_SUB_CHUNK, CACHE_DIR
from abacus_forward_model_compare import POWER_DIR
from abacus_tiled_window_filter import filter_to_window

BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE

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
    assert owned_flat.sum() == res_sub_chunk ** 3

    pos_owned = pos_raw_final[owned_flat]
    print(f"  sub-chunk ({ix},{iy},{iz}): {pos_raw_final.shape[0]} total, "
         f"{pos_owned.shape[0]} owned", flush=True)
    return pos_owned


def scatter_to_mesh(pos, boxsize=BOXSIZE, res=RES):
    # FIXED (same bug found and fixed in abacus_tiled_windowed_compare.py / abacus_tiled_
    # density_slices.py, per direct user report of edge effects on the tiled volume's outer
    # border): DISCO-DJ's own scatter() unconditionally wraps positions via np.mod(pos, boxsize)
    # -- correct for a periodic box, wrong for this non-periodic OPEN [0,1000)^3 window. Filter
    # (drop), don't wrap. See abacus_tiled_window_filter.py for the full mechanism.
    pos_kept, n_dropped, n_owned = filter_to_window(onp.asarray(pos), boxsize)
    print(f"  scatter_to_mesh: dropped {n_dropped}/{n_owned} "
         f"({100*n_dropped/n_owned:.4f}%) particles outside [0,{boxsize:.0f})^3 "
         f"(open outer boundary, not wrapped)", flush=True)
    pos_kept = jnp.asarray(pos_kept, dtype=jnp.float64)
    n_part = pos_kept.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos_kept, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None)), n_part


def main(suffix="", fig_name="abacus_tiled_pk_comparison.png"):
    t0 = time.time()
    print(f"=== assembling {N_CHUNKS_PER_AXIS**3} Abacus sub-chunks via Lagrangian ownership "
         f"(suffix={suffix!r}) ===", flush=True)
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

    delta_tiled, n_part_tot = scatter_to_mesh(pos_tiled)
    delta_bar = float(onp.mean(delta_tiled))
    del pos_tiled
    print(f"... tiled assembly scattered ({n_part_tot} particles kept), delta_bar={delta_bar:.3e} "
         f"(should be ~0), {time.time()-t0:.1f}s", flush=True)

    # Same per-mode CIC deconvolution + shot-noise subtraction as abacus_res768_compare.py
    P_shot_ours = BOXSIZE ** 3 / n_part_tot
    dx = BOXSIZE / RES
    shape = delta_tiled.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2
    f_delta = onp.fft.rfftn(delta_tiled)
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE ** 3 / RES ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=40)
    centers, P_deconv_binned, n_modes = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal = P_deconv_binned - P_shot_ours

    from astropy.table import Table
    results = {}
    for label in ("pack9", "AB"):
        csv_path = f"{POWER_DIR}/{label}/power_nfft2048.csv"
        t = Table.read(csv_path, format="ascii.ecsv")
        kavg = onp.asarray(t["kavg"], dtype=onp.float64)
        power = onp.asarray(t["power"], dtype=onp.float64)
        valid = ~onp.isnan(kavg) & (kavg > 0)
        kavg, power = kavg[valid], power[valid]
        interp_signal = onp.interp(kavg, centers, P_signal)
        ratio = interp_signal / power
        mask_compare = (kavg > 0.01) & (kavg < 0.3)
        mask_sci = (kavg > 0.01) & (kavg <= 0.1)
        print(f"\n--- Abacus TILED (2x2x2) vs {label} spectrum (z=0.1) ---", flush=True)
        print(f"  k in (0.01,0.3): mean={ratio[mask_compare].mean():.4f}  "
             f"median={onp.median(ratio[mask_compare]):.4f}  std={ratio[mask_compare].std():.4f}",
             flush=True)
        print(f"  k<=0.1 (science band): mean={ratio[mask_sci].mean():.4f}  "
             f"std={ratio[mask_sci].std():.4f}", flush=True)
        results[label] = dict(kavg=kavg[mask_compare].tolist(), ratio=ratio[mask_compare].tolist(),
                             mean_ratio=float(ratio[mask_compare].mean()),
                             mean_ratio_sci=float(ratio[mask_sci].mean()))

    import json
    with open(RESULTS_DIR / "abacus_tiled_compare.json", "w") as f:
        json.dump(dict(n_part_tot=n_part_tot, delta_bar=delta_bar, results=results,
                       k_centers=centers.tolist(), P_signal=P_signal.tolist()), f, indent=2)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(results["pack9"]["kavg"], results["pack9"]["ratio"], "o-", ms=3, color="#2a6f97",
           label=f"tiled 2x2x2, dx=1.953 (mean={results['pack9']['mean_ratio']:.3f})")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
    ax.set_title("Chunked/mosaic (2x2x2, dx=1.953 Mpc/h) vs Abacus\n(z_init=99, z_final=0.1, N_p=16)")
    ax.legend(fontsize=9)
    ax.set_ylim(0.4, 1.15)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / fig_name, dpi=140, bbox_inches="tight")
    print(f"\nSaved {RESULTS_DIR / fig_name}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    fig_name = sys.argv[2] if len(sys.argv) > 2 else "abacus_tiled_pk_comparison.png"
    main(suffix=suffix, fig_name=fig_name)
