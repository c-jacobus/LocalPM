"""Bias layer: the gap identified by the inference-readiness survey (no bias/galaxy/HOD model
exists anywhere in this project -- the existing Task B likelihood is a plain Gaussian directly on
the raw matter density field). Builds the minimal, standard leading-order EFT bias term (linear
bias, `delta_tracer = b1 * delta_matter`) against a REAL tracer: Abacus's own real halo catalog at
z=0.2 (the same redshift this session's density-reduction gate already validated a from-scratch
matter-field reconstruction against).

Design, deliberately the SMALLEST defensible next step (per this project's own incremental
culture, mirroring how the local-prior/composite-ratio corrections were each validated on their
own axis before combining): (1) build a real halo NUMBER-density contrast field from `halo_info`
(mass-thresholded, CIC-deposited); (2) fit the linear bias b1 with the field HELD AT ABACUS'S OWN
TRUE matter field (not a candidate from our own dynamics) -- this is the "bias-ceiling scan"
already named in this project's own ordered plan: sweep k_max and report where a plain linear bias
stops adequately describing the halo field, which sets the practical k_max for any joint
inference built on top of it, distinct from (and potentially tighter than) the forward model's OWN
already-documented ~k_Nyquist/2 resolution ceiling.

Shot noise: halos are a discrete, Poisson-sampled tracer -- `P_shot = 1/n_bar_halo` (same
convention already established and used throughout this session's Abacus density-reduction work),
converted to a REAL-SPACE per-grid-cell noise variance via `Var(delta) = 1/(n_bar_halo * dx^3)`
(the standard shot-noise-variance-per-cell relation for a density CONTRAST field) -- this is what
sets `noise_std` for `sampler_premise_posterior.make_log_posterior`'s own Gaussian likelihood
convention (a real-space, per-cell, spatially-constant noise_std), reused unmodified.
"""
import os
import time
import json
import glob
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from abacus_chunked_highres_compare import fourier_downsample

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE = 2000.0
RES = int(os.environ.get("ABACUS_RES", 64))  # override for higher-resolution reruns; RES=64 is
                                             # the original, everything-downstream-depends-on-it
                                             # default -- output paths below only gain a
                                             # resolution suffix when RES!=64, so the default run
                                             # is byte-identical to before this override existed.
MASS_MIN_HMSUN = 20 * 2109081520.453063  # >=20 particles per halo, ~4.2e10 Msun/h -- a
                                          # conservative, well-resolved-halo threshold
_SUFFIX = "" if RES == 64 else f"_res{RES}"


def build_halo_density_field(res, boxsize, z_label, mass_min_hmsun, force=False):
    out_path = CACHE_DIR / f"halo_delta_res{res}_{z_label}_mmin{mass_min_hmsun:.2e}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["delta_halo"], float(d["n_bar_halo"]), int(d["n_halo_total"])

    t0 = time.time()
    files = sorted(glob.glob(f"{BOX_DIR}/halos/{z_label}/halo_info/halo_info_*.asdf"))
    print(f"{len(files)} halo_info files to process", flush=True)

    mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    n_halo_total = 0
    for i, fn in enumerate(files):
        with asdf.open(fn, lazy_load=True) as af:
            data = af.tree["data"]
            header = af.tree["header"]
            particle_mass = float(header["ParticleMassHMsun"])
            N = onp.asarray(data["N"])
            mass = N.astype(onp.float64) * particle_mass
            keep = mass >= mass_min_hmsun
            # `x_L2com` is stored in UNIT-BOX coordinates ([-0.5,0.5], confirmed directly by
            # reading the raw array -- NOT physical Mpc/h like field_rv_A/halo_rv_A's own `pos`
            # field, despite superficially looking like a similar box-centered convention. Caught
            # directly: omitting the `*boxsize` scaling collapsed nearly all halos into a ~1 Mpc/h
            # sliver near the box center, giving delta_halo std=500/max=2.6e5 (nonsensical for a
            # density contrast) and r(k)~0 against the true matter field.
            pos = (onp.asarray(data["x_L2com"], dtype=onp.float64)[keep] + 0.5) * boxsize
        n = pos.shape[0]
        n_halo_total += n
        w = jnp.ones((n, 1), dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, res, boxsize, dtype_num=64, worder=2, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] n_kept={n}, running_total={n_halo_total}, "
                 f"{time.time()-t0:.1f}s", flush=True)

    n_bar_halo = n_halo_total / boxsize ** 3
    rho_bar = float(jnp.mean(mesh))
    delta_halo = onp.asarray(mesh / rho_bar - 1.0)
    print(f"n_halo_total={n_halo_total}  n_bar_halo={n_bar_halo:.4e} (Mpc/h)^-3  "
         f"delta_bar={delta_halo.mean():.3e}, {time.time()-t0:.1f}s", flush=True)

    onp.savez(out_path, delta_halo=delta_halo.astype(onp.float32), n_bar_halo=n_bar_halo,
             n_halo_total=n_halo_total)
    return delta_halo, n_bar_halo, n_halo_total


def load_true_matter_field(res):
    """Reuse the already-cached, already-validated Abacus z=0.2 matter-field reduction
    (`abacus_chunked_highres_compare.build_abacus_ground_truth`, res=512) and downsample to `res`
    via the same exact Fourier-truncation already validated this session."""
    cached = CACHE_DIR / "abacus_z0.2_res512.npz"
    d = onp.load(cached)
    delta_512 = onp.asarray(d["delta_deconv"], dtype=onp.float64)
    return fourier_downsample(delta_512, res)


def bias_ceiling_scan(delta_matter, delta_halo, boxsize, k_max_list):
    """Fit the optimal linear bias b1 = <delta_h * delta_m>_{k<=kmax} / <delta_m^2>_{k<=kmax}
    (the standard, per-mode-optimal MLE for a fixed-variance-per-mode linear model), and report
    the RESIDUAL cross-correlation r(k) at each k_max -- this is the actual "ceiling" diagnostic:
    a perfect linear bias with NO stochastic component would give r(k)=1 at every k; a
    scale-dependent or stochastic bias shows up as r(k) declining before k_max, INDEPENDENT of
    how b1 itself is fit (aggregating this project's own established "k-resolved, not a
    real-space scalar" rule directly)."""
    res = delta_matter.shape[0]
    fm = onp.fft.rfftn(delta_matter)
    fh = onp.fft.rfftn(delta_halo)
    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag = onp.asarray(grid["|k|"])

    results = []
    for k_max in k_max_list:
        mask = (kmag > 0) & (kmag <= k_max)
        Pmm = onp.mean(onp.abs(fm[mask]) ** 2)
        Pmh = onp.mean((fm[mask] * onp.conj(fh[mask])).real)
        Phh = onp.mean(onp.abs(fh[mask]) ** 2)
        b1 = Pmh / Pmm
        r = Pmh / onp.sqrt(Pmm * Phh) if Pmm > 0 and Phh > 0 else onp.nan
        results.append(dict(k_max=float(k_max), b1=float(b1), r=float(r), n_modes=int(mask.sum())))
    return results


def main():
    t0 = time.time()
    print(f"=== Bias layer: halo field (z={Z_LABEL}, M>={MASS_MIN_HMSUN:.2e} Msun/h) vs true "
         f"matter field, RES={RES}, BOXSIZE={BOXSIZE} ===", flush=True)

    delta_halo, n_bar_halo, n_halo_total = build_halo_density_field(RES, BOXSIZE, Z_LABEL,
                                                                    MASS_MIN_HMSUN)
    print(f"halo field ready, {time.time()-t0:.1f}s", flush=True)

    delta_matter_true = load_true_matter_field(RES)
    print(f"true matter field ready (downsampled from res=512), {time.time()-t0:.1f}s", flush=True)

    k_nyq = onp.pi * RES / BOXSIZE
    k_max_list = onp.linspace(0.01, k_nyq / 2, 10)
    ceiling = bias_ceiling_scan(delta_matter_true, delta_halo, BOXSIZE, k_max_list)
    print(f"\n{'k_max':>8s} {'b1':>8s} {'r(k<=kmax)':>12s} {'n_modes':>8s}", flush=True)
    for row in ceiling:
        print(f"{row['k_max']:8.4f} {row['b1']:8.4f} {row['r']:12.4f} {row['n_modes']:8d}",
             flush=True)

    # Adopted b1: fit over the FULL trusted range (k<=k_Nyq/2), matching this project's own
    # established science-band convention.
    b1_final = ceiling[-1]["b1"]
    dx = BOXSIZE / RES
    noise_std_shot = float(onp.sqrt(1.0 / (n_bar_halo * dx ** 3)))
    print(f"\nadopted b1 (k<=k_Nyq/2={k_nyq/2:.4f}) = {b1_final:.4f}", flush=True)
    print(f"n_bar_halo={n_bar_halo:.4e}  dx={dx:.3f}  noise_std_shot={noise_std_shot:.4f}",
         flush=True)

    result = dict(z_label=Z_LABEL, boxsize=BOXSIZE, res=RES, mass_min_hmsun=MASS_MIN_HMSUN,
                 n_halo_total=n_halo_total, n_bar_halo=n_bar_halo, noise_std_shot=noise_std_shot,
                 b1_final=b1_final, k_nyq=float(k_nyq), ceiling_scan=ceiling)
    with open(RESULTS_DIR / f"abacus_bias_layer{_SUFFIX}.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / f"bias_layer_products{_SUFFIX}.npz",
             delta_halo=delta_halo.astype(onp.float32),
             delta_matter_true=delta_matter_true.astype(onp.float32), b1_final=b1_final,
             noise_std_shot=noise_std_shot, n_bar_halo=n_bar_halo)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
