"""Tiled/mosaic Abacus comparison, done properly, per user critique: z=0.2 (where field_rv_A
exists), Abacus's own real field cropped to the IDENTICAL [0,1000)^3 window as the tiled assembly
(so the window function cancels in the ratio, per `abacus_windowed_crop_reduction.py`), P(k) and a
(not-phase-matched, honestly labeled) r(k).

Assembles the 8 `_z02`-tagged tiled sub-chunks via Lagrangian ownership (unchanged from
`abacus_tiled_assemble_compare.py`), computes k-resolved P(k) against the WINDOWED Abacus
reduction instead of Abacus's own full-box precomputed spectrum.
"""
import json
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
from discodj.core.grids import get_fourier_grid
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum, _k_bins, _bin_radially

from abacus_tiled_extract import N_CHUNKS_PER_AXIS, RES_SUB_CHUNK, CACHE_DIR
from abacus_tiled_window_filter import filter_to_window

BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
ABACUS_FULL_FIELD_PATH = RESULTS_DIR / "abacus_windowed_crop_delta_full.npy"
N_BINS = RES // 2  # "every available k-bin" -- the FFT's own native radial resolution, not a
                   # coarsened 40-bin summary


def load_subchunk_owned(ix, iy, iz=0, suffix="_z02"):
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
    return pos_raw_final[owned_flat]


def scatter_to_mesh(pos, boxsize=BOXSIZE, res=RES):
    # FIXED (per user report of edge effects on the tiled volume's outer border): DISCO-DJ's own
    # scatter() unconditionally wraps positions via np.mod(pos, boxsize) -- correct for a
    # genuinely periodic box, wrong here since this is a non-periodic OPEN [0,1000)^3 window and
    # every one of the 8 chunks touches its outer boundary. Filter (drop), don't wrap -- matching
    # abacus_windowed_crop_reduction.py's own convention on the Abacus reference side exactly.
    # See abacus_tiled_window_filter.py for the full mechanism.
    pos_kept, n_dropped, n_owned = filter_to_window(onp.asarray(pos), boxsize)
    print(f"  scatter_to_mesh: dropped {n_dropped}/{n_owned} "
         f"({100*n_dropped/n_owned:.4f}%) particles outside [0,{boxsize:.0f})^3 "
         f"(open outer boundary, not wrapped)", flush=True)
    pos_kept = jnp.asarray(pos_kept, dtype=jnp.float64)
    n_part = pos_kept.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos_kept, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None)), n_part


def main(suffix="_z02", fig_name="abacus_tiled_windowed_pk_comparison.png"):
    t0 = time.time()
    print(f"=== assembling {N_CHUNKS_PER_AXIS**3} Abacus sub-chunks (z=0.2) via Lagrangian "
         f"ownership (suffix={suffix!r}) ===", flush=True)
    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                all_pos.append(load_subchunk_owned(ix, iy, iz, suffix=suffix))
    pos_tiled = onp.concatenate(all_pos, axis=0)
    del all_pos
    expected_total = (N_CHUNKS_PER_AXIS * RES_SUB_CHUNK) ** 3
    print(f"... assembled {pos_tiled.shape[0]} owned particles (expected {expected_total} before "
         f"the open-boundary window filter), {time.time()-t0:.1f}s", flush=True)
    assert pos_tiled.shape[0] == expected_total

    delta_tiled, n_part_tot = scatter_to_mesh(pos_tiled)
    delta_bar = float(onp.mean(delta_tiled))
    del pos_tiled
    print(f"... tiled assembly scattered ({n_part_tot} particles kept), delta_bar={delta_bar:.3e}, "
         f"{time.time()-t0:.1f}s", flush=True)
    onp.save(RESULTS_DIR / f"abacus_tiled_delta_full{suffix}.npy",
            onp.asarray(delta_tiled, dtype=onp.float32))
    print(f"saved FULL 3D tiled delta field (float32) to abacus_tiled_delta_full{suffix}.npy",
         flush=True)

    with open(RESULTS_DIR / "abacus_windowed_crop_reduction.json") as f:
        crop_ref = json.load(f)
    P_shot_crop = crop_ref["P_shot"]
    print(f"... loaded windowed-crop Abacus reference metadata (delta_bar={crop_ref['delta_bar']:.3e}, "
         f"n_sample_in_crop={crop_ref['n_sample_in_crop']})", flush=True)

    print(f"... loading Abacus's own FULL 3D field from {ABACUS_FULL_FIELD_PATH} for a genuine "
         f"same-mesh P(k)/r(k) comparison (every available k-bin, not a coarsened 40-bin summary "
         f"interpolated from a JSON)...", flush=True)
    delta_abacus = onp.asarray(onp.load(ABACUS_FULL_FIELD_PATH), dtype=onp.float64)
    assert delta_abacus.shape == delta_tiled.shape, (delta_abacus.shape, delta_tiled.shape)

    P_shot_ours = BOXSIZE ** 3 / n_part_tot
    dx = BOXSIZE / RES
    shape = delta_tiled.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    # FIXED: BOTH fields are raw (non-deconvolved) real-space CIC deposits -- worder=2 for ours
    # (this script's own scatter_to_mesh) AND for Abacus's own crop reduction
    # (abacus_windowed_crop_reduction.py's WORDER=2). The saved delta_abacus array is the raw
    # real-space field; deconvolution there was previously only ever applied to ITS OWN power
    # spectrum, never to the array itself -- an inconsistency in an earlier version of this script
    # (which deconvolved only `delta_tiled`'s spectrum and left delta_abacus's un-deconvolved),
    # now fixed by applying the identical worder=2 CIC deconvolution to BOTH.
    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2

    f_ours = onp.fft.rfftn(delta_tiled)
    P_ours_raw_permode = onp.abs(f_ours) ** 2 * BOXSIZE ** 3 / RES ** 6
    P_ours_deconv_permode = P_ours_raw_permode / W ** 2
    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=N_BINS)
    centers, P_ours_binned, n_ours = _bin_radially(P_ours_deconv_permode, kmag, bin_edges)
    P_ours_signal = P_ours_binned - P_shot_ours

    f_crop = onp.fft.rfftn(delta_abacus)
    P_crop_raw_permode = onp.abs(f_crop) ** 2 * BOXSIZE ** 3 / RES ** 6
    P_crop_deconv_permode = P_crop_raw_permode / W ** 2
    _, P_crop_binned, n_crop = _bin_radially(P_crop_deconv_permode, kmag, bin_edges)
    P_crop_signal = P_crop_binned - P_shot_crop

    k_r, r_k, n_modes_r = cross_correlation_coefficient(delta_tiled, delta_abacus, BOXSIZE, n_bins=N_BINS)

    valid = (n_ours > 0) & (n_crop > 0) & (centers <= 0.3)
    ratio = onp.where(P_crop_signal > 0, P_ours_signal / P_crop_signal, onp.nan)
    mask_compare = valid & (centers > 0.01)
    mask_sci = mask_compare & (centers <= 0.1)
    print(f"\n--- tiled (windowed vs windowed) vs Abacus's own real z=0.2 field, SAME [0,1000)^3 "
         f"window on both sides, {N_BINS} k-bins (every available bin) ---", flush=True)
    print(f"  P_ratio, k in (0.01,0.3): mean={ratio[mask_compare].mean():.4f}  "
         f"std={ratio[mask_compare].std():.4f}", flush=True)
    print(f"  P_ratio, k<=0.1 (science band): mean={ratio[mask_sci].mean():.4f}  "
         f"std={ratio[mask_sci].std():.4f}", flush=True)
    print(f"  r(k), k in (0.01,0.3): mean={onp.nanmean(r_k[mask_compare]):.4f}  "
         f"std={onp.nanstd(r_k[mask_compare]):.4f}  -- NOT phase-matched (independent synthetic "
         f"IC realization vs Abacus's real phases), so r(k)~0 is EXPECTED here and confirms the "
         f"two fields are uncorrelated realizations, not a bug in either.", flush=True)

    # Per user report of "edge effects on the outer border" of the density-slice render: a direct
    # column-mean check of the saved 2D slice found a REAL (not the now-fixed wraparound bug)
    # density deficit right at the tiled volume's own outer boundary (first-cell mean delta~-0.51
    # vs interior~-0.03, decaying to near-interior by ~24-30 cells) -- the same, already-well-
    # documented "missing-particle" mechanism this project has found at every open-boundary chunk
    # edge (real mass streams out with nothing beyond the analyzed window to replace it). Check
    # whether trimming this shell materially changes the reported P(k)/r(k) -- same window-
    # cancellation logic as the outer [0,1000)^3 crop itself, applied one level in.
    MARGIN_CELLS = 24  # ~46.9 Mpc/h
    lo, hi = MARGIN_CELLS, RES - MARGIN_CELLS
    boxsize_trim = (hi - lo) * dx
    delta_tiled_trim = onp.ascontiguousarray(delta_tiled[lo:hi, lo:hi, lo:hi])
    delta_abacus_trim = onp.ascontiguousarray(delta_abacus[lo:hi, lo:hi, lo:hi])
    shape_trim = delta_tiled_trim.shape
    n_part_tot_trim = int(round(n_part_tot * (shape_trim[0] / RES) ** 3))
    P_shot_ours_trim = boxsize_trim ** 3 / n_part_tot_trim
    P_shot_crop_trim = P_shot_crop * (boxsize_trim / BOXSIZE) ** 3  # shot noise ~ 1/n_bar, volume-independent per particle -- rescale consistently with the trimmed volume's own implied particle count

    grid_trim = get_fourier_grid(shape_trim, boxsize=boxsize_trim, sparse_k_vecs=False, full=False,
                                 relative=False, dtype_num=64, with_jax=False)
    kx_t, ky_t, kz_t = (onp.asarray(k) for k in grid_trim["k_vecs"])
    W_trim = (sinc(kx_t * dx / 2.0) ** 2 * sinc(ky_t * dx / 2.0) ** 2 * sinc(kz_t * dx / 2.0) ** 2)

    f_ours_t = onp.fft.rfftn(delta_tiled_trim)
    P_ours_raw_t = onp.abs(f_ours_t) ** 2 * boxsize_trim ** 3 / shape_trim[0] ** 6
    P_ours_deconv_t = P_ours_raw_t / W_trim ** 2
    kmag_t, bin_edges_t = _k_bins(shape_trim, boxsize_trim, n_bins=N_BINS)
    centers_t, P_ours_binned_t, n_ours_t = _bin_radially(P_ours_deconv_t, kmag_t, bin_edges_t)
    P_ours_signal_t = P_ours_binned_t - P_shot_ours_trim

    f_crop_t = onp.fft.rfftn(delta_abacus_trim)
    P_crop_raw_t = onp.abs(f_crop_t) ** 2 * boxsize_trim ** 3 / shape_trim[0] ** 6
    P_crop_deconv_t = P_crop_raw_t / W_trim ** 2
    _, P_crop_binned_t, n_crop_t = _bin_radially(P_crop_deconv_t, kmag_t, bin_edges_t)
    P_crop_signal_t = P_crop_binned_t - P_shot_crop_trim

    k_r_t, r_k_t, _ = cross_correlation_coefficient(delta_tiled_trim, delta_abacus_trim, boxsize_trim, n_bins=N_BINS)

    valid_t = (n_ours_t > 0) & (n_crop_t > 0) & (centers_t <= 0.3)
    ratio_t = onp.where(P_crop_signal_t > 0, P_ours_signal_t / P_crop_signal_t, onp.nan)
    mask_compare_t = valid_t & (centers_t > 0.01)
    mask_sci_t = mask_compare_t & (centers_t <= 0.1)
    print(f"\n--- SAME comparison, edge-trimmed by {MARGIN_CELLS} cells ({MARGIN_CELLS*dx:.1f} Mpc/h) "
         f"per face on BOTH sides (boxsize_trim={boxsize_trim:.1f} Mpc/h) -- isolates the effect of "
         f"the outer-boundary missing-particle shell ---", flush=True)
    print(f"  P_ratio, k in (0.01,0.3): mean={ratio_t[mask_compare_t].mean():.4f}  "
         f"std={ratio_t[mask_compare_t].std():.4f}  (untrimmed: mean={ratio[mask_compare].mean():.4f})",
         flush=True)
    print(f"  P_ratio, k<=0.1 (science band): mean={ratio_t[mask_sci_t].mean():.4f}  "
         f"std={ratio_t[mask_sci_t].std():.4f}  (untrimmed: mean={ratio[mask_sci].mean():.4f})",
         flush=True)
    print(f"  r(k), k in (0.01,0.3): mean={onp.nanmean(r_k_t[mask_compare_t]):.4f}  "
         f"std={onp.nanstd(r_k_t[mask_compare_t]):.4f}  (untrimmed: mean="
         f"{onp.nanmean(r_k[mask_compare]):.4f})", flush=True)

    result = dict(n_part_tot=n_part_tot,
                 mean_ratio=float(ratio[mask_compare].mean()), std_ratio=float(ratio[mask_compare].std()),
                 mean_ratio_sci=float(ratio[mask_sci].mean()), std_ratio_sci=float(ratio[mask_sci].std()),
                 mean_rk=float(onp.nanmean(r_k[mask_compare])), std_rk=float(onp.nanstd(r_k[mask_compare])),
                 k_centers=centers.tolist(), ratio=ratio.tolist(), n_modes=n_ours.tolist(),
                 r_k=r_k.tolist(),
                 margin_trim=dict(margin_cells=MARGIN_CELLS, boxsize_trim=boxsize_trim,
                                  mean_ratio=float(ratio_t[mask_compare_t].mean()),
                                  mean_ratio_sci=float(ratio_t[mask_sci_t].mean()),
                                  mean_rk=float(onp.nanmean(r_k_t[mask_compare_t])),
                                  k_centers=centers_t.tolist(), ratio=ratio_t.tolist(),
                                  r_k=r_k_t.tolist()))
    with open(RESULTS_DIR / "abacus_tiled_windowed_compare.json", "w") as f:
        json.dump(result, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    ax1.plot(centers[mask_compare], ratio[mask_compare], "o-", ms=2.5, lw=0.8, color="#2a6f97",
            label=f"full [0,1000)$^3$ window (mean={result['mean_ratio']:.3f})")
    ax1.plot(centers_t[mask_compare_t], ratio_t[mask_compare_t], "s--", ms=2.5, lw=0.8, color="#7fb2d9",
            label=f"edge-trimmed by {MARGIN_CELLS*dx:.0f} Mpc/h (mean={ratio_t[mask_compare_t].mean():.3f})")
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1 (science band edge)")
    ax1.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus,\ same\ window}$")
    ax1.set_title(f"Chunked/mosaic vs Abacus, SAME [0,1000)$^3$ window on both sides -- "
                 f"{N_BINS} k-bins\n(z_init=99, z_final=0.2, N_p=16, dx=1.953 Mpc/h)")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0.4, 1.3)

    ax2.plot(centers[mask_compare], r_k[mask_compare], "o-", ms=2.5, lw=0.8, color="#c1440e",
            label=f"full window, r(k) mean={result['mean_rk']:.3f} (independent phases -- expect ~0)")
    ax2.plot(centers_t[mask_compare_t], r_k_t[mask_compare_t], "s--", ms=2.5, lw=0.8, color="#e8a06b",
            label=f"edge-trimmed, r(k) mean={onp.nanmean(r_k_t[mask_compare_t]):.3f}")
    ax2.axhline(0.0, color="black", lw=0.8, ls=":")
    ax2.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax2.set_xlabel("k [h/Mpc]")
    ax2.set_ylabel(r"$r(k) = P_{\times}/\sqrt{P_1 P_2}$")
    ax2.set_ylim(-0.3, 0.3)
    ax2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / fig_name, dpi=140, bbox_inches="tight")
    print(f"\nSaved {RESULTS_DIR / fig_name}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
