"""Per user critique: the low-k deficit in the tiled Abacus comparison is a WINDOW-FUNCTION effect,
not cosmic variance -- a sub-volume cut from a larger volume has its spectrum convolved with the
cut's own window, deterministically suppressing low-k power (unlike sample variance, which only
adds scatter, not a coherent multi-bin deficit). Fix: crop Abacus's OWN real field to the IDENTICAL
[0,1000)^3 corner and measure it with our own already-validated 68-slab reduction, so the SAME
window sits on both sides of the ratio and cancels.

Reuses `abacus_density_reduction.py`'s own established methodology UNCHANGED (real Abacus
`field_rv_A`+`halo_rv_A` slabs at z=0.200 -- the redshift `field_rv_A` actually exists at, unlike
z=0.100 -- subsample upweighting via `weight=1/frac`, CIC per-mode deconvolution, shot-noise
subtraction) -- the ONLY change is an added position mask, applied per-slab before scatter, keeping
only particles in [0,1000)^3 (an arbitrary but fixed corner of Abacus's own real 2000 Mpc/h box;
which corner doesn't matter for a purely statistical, non-phase-matched comparison, since the
window depends only on the CROP SHAPE/SIZE, not on which sub-region of an approximately-homogeneous
box it comes from).

Builds its own P(k) at RES=512, dx=1.953125 -- matching the tiled assembly's own mesh exactly, so
the comparison is genuinely apples-to-apples (same window, same mesh resolution, same CIC assignment
order) on both sides of the ratio.
"""
import time
import glob
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from abacusnbody.data.read_abacus import read_asdf
from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid
from hyppm.diagnostics import power_spectrum, _k_bins, _bin_radially

WORDER = 2

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE_FULL = 2000.0
BOXSIZE_CROP = 1000.0   # matches the tiled assembly's own assembled-core size
RES_CROP = 512           # matches the tiled assembly's own RES exactly (dx=1.953125)
SUBSAMPLE_FRAC = 0.03

POWER_DIR = f"/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/power/AbacusSummit_base_c000_ph000/{Z_LABEL}"
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def iter_slab_files():
    for kind in ("field_rv_A", "halo_rv_A"):
        files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/{kind}/{kind}_*.asdf"))
        for f in files:
            yield kind, f


def main():
    t0 = time.time()
    print(f"=== Abacus WINDOWED-CROP density-field reduction, {Z_LABEL}, crop=[0,{BOXSIZE_CROP})^3, "
         f"res={RES_CROP} (dx={BOXSIZE_CROP/RES_CROP:.6f}) ===", flush=True)

    mesh = jnp.zeros((RES_CROP,) * 3, dtype=jnp.float64)
    n_sample_total = 0       # total subsample particles in the FULL box (for the true n_bar)
    n_sample_in_crop = 0     # subsample particles actually falling in the crop window
    n_by_kind = {"field_rv_A": 0, "halo_rv_A": 0}
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process", flush=True)

    for i, (kind, fn) in enumerate(files):
        t1 = time.time()
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0  # -> [0,2000)
        n = pos.shape[0]
        n_sample_total += n
        n_by_kind[kind] += n

        in_crop = onp.all((pos >= 0) & (pos < BOXSIZE_CROP), axis=-1)
        pos_crop = pos[in_crop]
        n_crop = pos_crop.shape[0]
        n_sample_in_crop += n_crop
        if n_crop > 0:
            w = jnp.full((n_crop, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), n_crop, RES_CROP, BOXSIZE_CROP,
                          dtype_num=64, worder=WORDER, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i + 1}/{len(files)}] {kind} n={n} n_in_crop={n_crop} "
                 f"({time.time() - t1:.1f}s) running_total_in_crop={n_sample_in_crop}", flush=True)

    print(f"\nAll slabs processed, {time.time() - t0:.1f}s. n_sample_total(full box)="
         f"{n_sample_total}  n_sample_in_crop={n_sample_in_crop}", flush=True)

    # rho_bar must use the FULL BOX's own true mean density (NOT the crop's own mean -- that would
    # be circular, since the crop's own mean is exactly what we're trying to measure the
    # fluctuation of). The full-box implied true density is n_sample_total/(frac*BOXSIZE_FULL^3).
    n_true_density_full = (n_sample_total / SUBSAMPLE_FRAC) / BOXSIZE_FULL ** 3
    rho_bar_true = n_true_density_full * (BOXSIZE_CROP / RES_CROP) ** 3  # true mean mass/cell
    delta = mesh / rho_bar_true - 1.0
    delta_bar = float(jnp.mean(delta))
    print(f"\nrho_bar_true (from FULL box density, not crop's own mean) = {rho_bar_true:.6f}",
         flush=True)

    # Save a 2D density-slice slab matching abacus_tiled_density_slices.py's own convention
    # EXACTLY (SLAB_CELLS=4 cells, centered at RES_CROP//2, OVERSAMPLE=1) -- lets a direct,
    # same-colorscale visual comparison be built against the tiled result's own slice.
    SLAB_CELLS = 4
    iz0 = RES_CROP // 2 - SLAB_CELLS // 2
    iz1 = iz0 + SLAB_CELLS
    delta_2d_abacus = onp.asarray(jnp.mean(delta[:, :, iz0:iz1], axis=2))
    onp.save(RESULTS_DIR / "abacus_windowed_crop_delta_slice.npy", delta_2d_abacus)
    print(f"saved density-slice slab (cells [{iz0},{iz1}) of {RES_CROP}) to "
         f"abacus_windowed_crop_delta_slice.npy", flush=True)

    # Also save the FULL 3D field (float32, halves the 1.07GiB float64 footprint) so a genuine
    # r(k) cross-correlation can be computed against the tiled assembly's own field on the SAME
    # mesh -- avoids re-running this whole 68-slab, ~450s reduction just to get r(k).
    onp.save(RESULTS_DIR / "abacus_windowed_crop_delta_full.npy",
            onp.asarray(delta, dtype=onp.float32))
    print(f"saved FULL 3D delta field (float32) to abacus_windowed_crop_delta_full.npy", flush=True)
    print(f"delta_bar (need NOT be ~0 here -- the crop's own true mean can genuinely differ from "
         f"the full box's, that IS large-scale structure, not an error): {delta_bar:.3e}", flush=True)

    P_shot = 1.0 / (SUBSAMPLE_FRAC * n_true_density_full)
    print(f"P_shot (shot noise power, (Mpc/h)^3) = {P_shot:.4e}", flush=True)

    centers, P_raw_binned, n_modes = power_spectrum(onp.asarray(delta), BOXSIZE_CROP, n_bins=40)
    P_signal_binned = P_raw_binned - P_shot

    dx = BOXSIZE_CROP / RES_CROP
    shape = delta.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE_CROP, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** WORDER * sinc(ky * dx / 2.0) ** WORDER * sinc(kz * dx / 2.0) ** WORDER
    f_delta = onp.fft.rfftn(onp.asarray(delta))
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE_CROP ** 3 / RES_CROP ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(shape, BOXSIZE_CROP, n_bins=40)
    centers_dc, P_deconv_binned, n_modes_dc = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal_deconv = P_deconv_binned - P_shot

    result = {"z": Z_LABEL, "boxsize_crop": BOXSIZE_CROP, "res_crop": RES_CROP,
             "n_sample_total": n_sample_total, "n_sample_in_crop": n_sample_in_crop,
             "delta_bar": delta_bar, "P_shot": P_shot,
             "k_centers": centers_dc.tolist(), "P_signal_deconv": P_signal_deconv.tolist(),
             "n_modes": n_modes_dc.tolist()}

    # Also cross-check the CROPPED field's own raw (non-deconvolved) spectrum against Abacus's own
    # FULL-BOX precomputed spectrum -- this is exactly the MISMATCHED comparison this whole fix
    # exists to avoid; printed for direct, quantitative confirmation that the window effect is real
    # and of the right sign/shape (not just asserted).
    from astropy.table import Table
    for label in ("pack9", "AB"):
        csv_path = f"{POWER_DIR}/{label}/power_nfft2048.csv"
        try:
            t = Table.read(csv_path, format="ascii.ecsv")
            kavg = onp.asarray(t["kavg"], dtype=onp.float64)
            power = onp.asarray(t["power"], dtype=onp.float64)
            valid = ~onp.isnan(kavg) & (kavg > 0)
            kavg, power = kavg[valid], power[valid]
            mask_compare = (kavg > 0.01) & (kavg < 0.3)
            interp_signal = onp.interp(kavg, centers_dc, P_signal_deconv)
            ratio = interp_signal / power
            print(f"\n--- CROPPED Abacus field vs Abacus's own FULL-BOX precomputed {label} "
                 f"spectrum (the mismatched comparison the fix avoids) ---", flush=True)
            print(f"  k in (0.01,0.3): mean={ratio[mask_compare].mean():.4f}  "
                 f"std={ratio[mask_compare].std():.4f}", flush=True)
            for kk, rr in zip(kavg[mask_compare][::15], ratio[mask_compare][::15]):
                print(f"    k={kk:.4f}  ratio={rr:.4f}", flush=True)
            result[f"vs_{label}_fullbox_mismatched"] = dict(
                mean_ratio=float(ratio[mask_compare].mean()), std_ratio=float(ratio[mask_compare].std()))
        except Exception as e:
            print(f"  [{label}] comparison failed: {e}", flush=True)

    with open(RESULTS_DIR / "abacus_windowed_crop_reduction.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
