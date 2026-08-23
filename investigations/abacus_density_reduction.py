"""Build and gate the density-field reduction from Abacus's own public subsampled particle
products (`field_rv_A` + `halo_rv_A`, the ONLY subsample publicly distributed -- no `_B` files
exist in this product), per the explicit ordered plan: correct subsample weighting, `delta_bar=0`
to machine precision, shot noise computed and subtracted, cross-checked against Abacus's own
precomputed `power/` spectra before trusting anything of our own.

Redshift choice: z=0.200, NOT z=0.100 (the box's own final redshift and this project's eventual
comparison target) -- z=0.100 ships ONLY `halo_rv_A`/`halo_pid_A` in this public product, no
`field_rv_A` at all (confirmed directly: `ls .../halos/z0.100/` has no `field_*` entries, unlike
z0.200/z0.500/z0.800/etc). A halo-only reconstruction at z=0.1 would be a biased (halo-overdense-
regions-only) field, not a fair matter-density estimate -- so z=0.200 (which HAS both products,
and also has its own `power/` cross-check product) is used here to build and validate the
METHODOLOGY; the actual z=0.1 comparison should use Abacus's own precomputed `power/z0.100/`
spectrum directly as ground truth, not a from-scratch reconstruction (not possible from public
data at that specific redshift).
"""
import time
import glob
import json

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from abacusnbody.data.read_abacus import read_asdf
from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid
from hyppm.diagnostics import power_spectrum, _k_bins, _bin_radially

WORDER = 2  # CIC

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE = 2000.0
RES_PM = 384  # matches this project's own fiducial dx=5.208 convention
SUBSAMPLE_FRAC = 0.03  # ParticleSubsampleA, confirmed from the header

POWER_DIR = f"/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/power/AbacusSummit_base_c000_ph000/{Z_LABEL}"


def iter_slab_files():
    for kind in ("field_rv_A", "halo_rv_A"):
        files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/{kind}/{kind}_*.asdf"))
        for f in files:
            yield kind, f


def main():
    t0 = time.time()
    print(f"=== Abacus density-field reduction, {Z_LABEL}, res_pm={RES_PM} ===", flush=True)

    mesh = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    n_by_kind = {"field_rv_A": 0, "halo_rv_A": 0}
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process", flush=True)

    for i, (kind, fn) in enumerate(files):
        t1 = time.time()
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE / 2.0  # box-centered -> [0,boxsize)
        n = pos.shape[0]
        n_sample_total += n
        n_by_kind[kind] += n
        # `scatter()` WITHOUT an explicit `weight` unconditionally returns density CONTRAST
        # (`out/(n_part_tot/res^dim) - 1`, verified directly against discodj's own source and a
        # controlled single-particle test), using THIS CALL'S OWN `n_part_tot` as the implied
        # mean density -- calling it once per slab with the slab's own particle count as
        # `n_part_tot` therefore subtracts a spurious "-1" EVERY call, not once, and the results
        # cannot be accumulated across slabs at all (confirmed: reproduces exactly zero for a
        # uniform random deposit, both single- and split-call). Passing an explicit `weight`
        # (even all-ones) takes an entirely different, unnormalized code path ("the quantity is
        # not necessarily the density, so we don't normalize") that returns RAW deposited mass,
        # verified to accumulate additively and linearly in weight to ~1e-15. Folding the
        # subsample upweight (1/SUBSAMPLE_FRAC) directly into `weight` here means `mesh` IS the
        # implied-true raw mass field after the loop, with no separate rescale step needed.
        w = jnp.full((n, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, RES_PM, BOXSIZE, dtype_num=64, worder=WORDER, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i + 1}/{len(files)}] {kind} n={n} ({time.time() - t1:.1f}s) "
                 f"running_total={n_sample_total}", flush=True)

    print(f"\nAll slabs processed, {time.time() - t0:.1f}s. n_sample_total={n_sample_total} "
         f"(field={n_by_kind['field_rv_A']}, halo={n_by_kind['halo_rv_A']})", flush=True)

    # `mesh` is now the implied-true (upweighted) raw CIC mass field.
    rho_bar = float(jnp.mean(mesh))
    delta = mesh / rho_bar - 1.0
    delta_bar = float(jnp.mean(delta))
    print(f"\nrho_bar (weighted mean CIC mass/cell) = {rho_bar:.6f}", flush=True)
    print(f"GATE 1 -- delta_bar (should be ~0 to machine precision): {delta_bar:.3e}", flush=True)

    # Implied true total particle count, cross-check against NP=6912^3 from the header.
    n_true_implied = n_sample_total / SUBSAMPLE_FRAC
    n_true_expected = 6912.0 ** 3
    print(f"implied N_true = n_sample/frac = {n_true_implied:.4e}  "
         f"(expected NP=6912^3={n_true_expected:.4e}, ratio={n_true_implied / n_true_expected:.4f})",
         flush=True)

    # Shot noise: for a uniform-weight (w=1/frac) subsample of a Poisson process, P_shot =
    # sum(w_i^2)/V = n_sample_total * (1/frac)^2 / V = n_true_implied / (frac * V)...
    # simplify: P_shot = 1/(frac * n_true), where n_true = n_true_implied/boxsize^3 (using the
    # IMPLIED true density, self-consistent with rho_bar above, not assuming NP exactly).
    n_true_density = n_true_implied / BOXSIZE ** 3
    P_shot = 1.0 / (SUBSAMPLE_FRAC * n_true_density)
    print(f"P_shot (shot noise power, (Mpc/h)^3) = {P_shot:.4e}", flush=True)

    # k-resolved power spectrum of delta, via this project's own established diagnostics utility
    # (identical normalization to the hand-rolled formula this replaced, verified directly against
    # discodj's own get_fourier_grid/rfftn conventions -- so this reuse is not itself the fix; the
    # fix was entirely upstream, in how `mesh`/`delta` were built).
    centers, P_raw_binned, n_modes = power_spectrum(onp.asarray(delta), BOXSIZE, n_bins=20)
    P_signal_binned = P_raw_binned - P_shot

    print(f"\n{'k':>10s} {'P_raw':>14s} {'P_signal':>14s} {'n_modes':>8s}", flush=True)
    for b in range(len(centers)):
        if n_modes[b] > 0:
            print(f"{centers[b]:10.5f} {P_raw_binned[b]:14.4e} {P_signal_binned[b]:14.4e} "
                 f"{n_modes[b]:8d}", flush=True)

    # CIC mass-assignment window deconvolution: order-p B-spline assignment (worder=2 == CIC)
    # multiplies delta_k by W(k)=prod_i sinc(k_i*dx/2)^worder per axis (standard result, e.g.
    # Hockney & Eastwood / Jing 2005) -- so the RAW power measured off a CIC-deposited field is
    # suppressed by W(k)^2 relative to the true field, growing with k, vanishing only as k->0.
    # Applied PER-MODE (not to the already-isotropically-binned spectrum) since W depends on each
    # axis component of k_vec, not just |k| -- an anisotropic correction within a k-shell.
    dx = BOXSIZE / RES_PM
    shape = delta.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** WORDER * sinc(ky * dx / 2.0) ** WORDER * sinc(kz * dx / 2.0) ** WORDER
    f_delta = onp.fft.rfftn(onp.asarray(delta))
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE ** 3 / RES_PM ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=20)
    centers_dc, P_deconv_binned, n_modes_dc = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal_deconv = P_deconv_binned - P_shot  # shot noise is white -- unaffected by the window

    print(f"\n{'k':>10s} {'P_deconv':>14s} {'P_signal_dc':>14s} {'n_modes':>8s}", flush=True)
    for b in range(len(centers_dc)):
        if n_modes_dc[b] > 0:
            print(f"{centers_dc[b]:10.5f} {P_deconv_binned[b]:14.4e} {P_signal_deconv[b]:14.4e} "
                 f"{n_modes_dc[b]:8d}", flush=True)

    # Cross-check against Abacus's own precomputed spectra -- both the raw (window-uncorrected)
    # and CIC-deconvolved reductions, to confirm the deconvolution is what closes the gap.
    result = {"z": Z_LABEL, "res_pm": RES_PM, "boxsize": BOXSIZE, "subsample_frac": SUBSAMPLE_FRAC,
             "n_sample_total": n_sample_total, "delta_bar": delta_bar, "P_shot": P_shot,
             "n_true_implied": n_true_implied, "k_centers": centers.tolist(),
             "P_signal_binned": P_signal_binned.tolist(), "P_raw_binned": P_raw_binned.tolist(),
             "n_modes": n_modes.tolist(), "k_centers_deconv": centers_dc.tolist(),
             "P_signal_deconv": P_signal_deconv.tolist()}

    from astropy.table import Table
    for label in ("pack9", "AB"):
        csv_path = f"{POWER_DIR}/{label}/power_nfft2048.csv"
        try:
            t = Table.read(csv_path, format="ascii.ecsv")
            kavg = onp.asarray(t["kavg"], dtype=onp.float64)
            power = onp.asarray(t["power"], dtype=onp.float64)
            valid = ~onp.isnan(kavg) & (kavg > 0)
            kavg, power = kavg[valid], power[valid]
            mask_compare = (kavg > 0.01) & (kavg < 0.5)

            interp_signal = onp.interp(kavg, centers, P_signal_binned)
            ratio = interp_signal / power
            print(f"\n--- vs Abacus's own {label} spectrum, k in (0.01,0.5), RAW (no window correction) ---",
                 flush=True)
            print(f"  mean(mine/theirs) = {ratio[mask_compare].mean():.4f}  "
                 f"median = {onp.median(ratio[mask_compare]):.4f}  "
                 f"std = {ratio[mask_compare].std():.4f}", flush=True)
            result[f"vs_{label}"] = dict(mean_ratio=float(ratio[mask_compare].mean()),
                                        median_ratio=float(onp.median(ratio[mask_compare])),
                                        std_ratio=float(ratio[mask_compare].std()))

            interp_signal_dc = onp.interp(kavg, centers_dc, P_signal_deconv)
            ratio_dc = interp_signal_dc / power
            print(f"--- vs Abacus's own {label} spectrum, k in (0.01,0.5), CIC-DECONVOLVED ---",
                 flush=True)
            print(f"  mean(mine/theirs) = {ratio_dc[mask_compare].mean():.4f}  "
                 f"median = {onp.median(ratio_dc[mask_compare]):.4f}  "
                 f"std = {ratio_dc[mask_compare].std():.4f}", flush=True)
            result[f"vs_{label}_deconv"] = dict(mean_ratio=float(ratio_dc[mask_compare].mean()),
                                              median_ratio=float(onp.median(ratio_dc[mask_compare])),
                                              std_ratio=float(ratio_dc[mask_compare].std()))
        except Exception as e:
            print(f"  [{label}] comparison failed: {e}", flush=True)

    with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/abacus_density_reduction.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
