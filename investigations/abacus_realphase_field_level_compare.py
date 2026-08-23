"""The genuinely exact comparison point, per direct user follow-up request. Supersedes trying to
apply multiplicative window/binning corrections to the existing precomputed-spectrum-based figure
-- building this instead surfaced and fixes a THIRD, more fundamental bug first.

**Bug found before any of the requested corrections could even be applied**: `abacus_tiled_
subchunk.py`'s own dynamics run to Z_FINAL=0.2 (A_END=0.8333, confirmed directly in its own module
constant and in every cached sub-chunk's own log, e.g. "step 16/16 done, a=0.8333") -- but
`abacus_tiled_assemble_compare.py` compares against Abacus's precomputed `power/z0.100/` spectrum
(via `abacus_forward_model_compare.POWER_DIR`), a REDSHIFT MISMATCH. D(z=0.1)/D(z=0.2)=1.0547 in
this cosmology (computed directly via `forcesplit.growth_D`), i.e. `power/z0.100` has ~11.2% MORE
power than our own z=0.2 field at every k to first (linear) order -- a uniform, all-k systematic
this document's earlier "window-function vs binning-convention" investigation never isolated
because it only ever looked at k<0.03.

**The fix builds a field-level comparison that sidesteps window-function AND binning-convention
AND the redshift mismatch simultaneously, by construction, rather than retrofitting correction
factors onto a broken comparison:**
1. Reduce Abacus's OWN real z=0.2 field (`field_rv_A`+`halo_rv_A`, the SAME already-validated
   68-slab/CIC/shot-noise methodology as `abacus_density_reduction.py`, unmodified) over the WHOLE
   2000 Mpc/h box at RES_PM=384 (dx=5.208333 Mpc/h) -- matches that script's own already-gated
   resolution exactly, so the reduction methodology itself needs no re-validation.
2. CIC-deconvolve the WHOLE-box field (correct k-grid, BOXSIZE=2000), THEN crop to the [500,1500)
   Mpc/h sub-cube (index [96:288), 192^3 cells -- EXACTLY matching our own tiled core's own
   physical extent, since both our real-phase super-box's `ic_dens_N1152` source and Abacus's own
   real particle positions (`pos + BOXSIZE/2`) share the identical absolute [0,2000) coordinate
   frame).
3. Assemble our OWN real-phase tiled sub-chunks (already cached, no new dynamics), scatter to a
   512^3/BOXSIZE=1000 mesh, CIC-deconvolve, then EXACT-Fourier-truncate down to 192^3 (matching
   Abacus's own crop resolution -- avoids the earlier resolution-mismatch artifact this
   investigation already diagnosed and ruled out as a separate confound).
4. Compute r(k) and P_ratio(k) between these two 192^3/BOXSIZE=1000 fields directly -- SAME
   redshift (z=0.2, both sides), SAME real phases (both sides trace the SAME super-box realization
   by construction), SAME window (both cropped identically from within the same 2000 Mpc/h
   volume, so window leakage affects both sides symmetrically and should largely cancel in the
   RATIO/r(k), not just be "corrected for" after the fact), SAME binning code (no dependence on
   Abacus's own binning convention at all).
5. A genuine (not assumed) sample-variance uncertainty band, computed via the FKP formula
   directly from THIS comparison's own measured mode counts per bin -- not borrowed from Abacus's
   own, differently-binned, precomputed CSV.
"""
import gc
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

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import forcesplit
from hyppm.diagnostics import _k_bins, _bin_radially

from abacus_density_reduction import iter_slab_files, BOXSIZE as BOXSIZE_SUPER, RES_PM, WORDER
import abacus_tiled_assemble_compare as _atac
from abacus_tiled_extract_realphase import CACHE_DIR as REALPHASE_CACHE_DIR
from abacus_tiled_extract import N_CHUNKS_PER_AXIS

_atac.CACHE_DIR = REALPHASE_CACHE_DIR  # monkey-patch: read real-phase sub-chunks, not synthetic
load_subchunk_owned = _atac.load_subchunk_owned

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
LOCAL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_real_field_z02_compare")
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

DX = BOXSIZE_SUPER / RES_PM       # 5.208333 Mpc/h
BOXSIZE_CORE = 1000.0
RES_CORE_CROP = round(BOXSIZE_CORE / DX)   # 192
PAD_MPC = 500.0
LO = round(PAD_MPC / DX)          # 96
HI = LO + RES_CORE_CROP           # 288
assert abs(RES_CORE_CROP * DX - BOXSIZE_CORE) < 1e-6
Z_FINAL = 0.2


def sinc(x):
    return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))


def deconvolve_full(delta, boxsize, worder=2):
    res = delta.shape[0]
    dx = boxsize / res
    grid = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])
    W = sinc(kx * dx / 2.0) ** worder * sinc(ky * dx / 2.0) ** worder * sinc(kz * dx / 2.0) ** worder
    f = onp.fft.rfftn(delta)
    f_deconv = onp.fft.irfftn(f / W, s=delta.shape)
    return f_deconv


def fourier_downsample(delta, n2):
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0
    X = onp.fft.fftn(onp.asarray(delta))
    half = n2 // 2
    idx = onp.r_[0:half + 1, n1 - half + 1:n1]
    Y = X[onp.ix_(idx, idx, idx)]
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


def build_abacus_real_field_z02(force=False):
    """Whole-box real z=0.2 field, CIC-deposited+deconvolved -- same methodology as the already-
    validated abacus_density_reduction.py, cached here for reuse (that script itself caches
    nothing)."""
    out_path = LOCAL_CACHE_DIR / f"abacus_real_delta_deconv_res{RES_PM}_z02.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    mesh = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process", flush=True)
    SUBSAMPLE_FRAC = 0.03
    from abacusnbody.data.read_abacus import read_asdf
    for i, (kind, fn) in enumerate(files):
        t1 = time.time()
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_SUPER / 2.0
        n = pos.shape[0]
        n_sample_total += n
        w = jnp.full((n, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, RES_PM, BOXSIZE_SUPER, dtype_num=64,
                       worder=WORDER, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {kind} n={n} ({time.time()-t1:.1f}s) "
                 f"running_total={n_sample_total}", flush=True)
    rho_bar = float(jnp.mean(mesh))
    delta = onp.asarray(mesh / rho_bar - 1.0)
    delta_bar = float(onp.mean(delta))
    print(f"\nGATE -- delta_bar (should be ~0): {delta_bar:.3e}, n_sample_total={n_sample_total}, "
         f"{time.time()-t0:.1f}s", flush=True)
    del mesh
    gc.collect()

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=WORDER)
    print(f"... deconvolved, {time.time()-t0:.1f}s", flush=True)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... cached to {out_path}", flush=True)
    return delta_deconv


def build_our_tiled_field_deconv_192():
    """Our own real-phase tiled assembly -> 512^3/BOXSIZE=1000 deconvolved field ->
    exact-Fourier-downsampled to 192^3, matching Abacus's own crop resolution."""
    out_path = LOCAL_CACHE_DIR / "our_tiled_realphase_delta_deconv192.npy"
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                all_pos.append(load_subchunk_owned(ix, iy, iz, suffix=""))
    pos = onp.concatenate(all_pos, axis=0)
    del all_pos
    gc.collect()
    print(f"... assembled {pos.shape[0]} particles, {time.time()-t0:.1f}s", flush=True)

    res_fine = 512
    n_part = pos.shape[0]
    pos_j = jnp.asarray(pos, dtype=jnp.float64)
    mesh0 = jnp.zeros((res_fine,) * 3, dtype=jnp.float64)
    # scatter() WITHOUT an explicit weight returns density CONTRAST directly (already normalized,
    # mean~0 by construction) -- dividing by ITS OWN ~0 mean gives NaN (this project's own already-
    # documented trap, abacus_density_reduction.py). Pass weight=1 for the raw-mass path instead.
    w = jnp.ones((n_part, 1), dtype=jnp.float64)
    mass = onp.asarray(scatter(mesh0, pos_j, n_part, res_fine, BOXSIZE_CORE, dtype_num=64,
                               worder=2, weight=w))
    rho_bar = mass.mean()
    delta_fine = mass / rho_bar - 1.0
    print(f"... scattered to {res_fine}^3, delta_bar={float(delta_fine.mean()):.3e}, "
         f"{time.time()-t0:.1f}s", flush=True)

    delta_fine_deconv = deconvolve_full(delta_fine, BOXSIZE_CORE, worder=2)
    delta_192 = fourier_downsample(delta_fine_deconv, RES_CORE_CROP)
    print(f"... deconvolved + downsampled to {RES_CORE_CROP}^3, {time.time()-t0:.1f}s", flush=True)
    onp.save(out_path, delta_192.astype(onp.float32))
    return delta_192


def power_and_cross(delta_a, delta_b, boxsize, n_bins=None):
    res = delta_a.shape[0]
    if n_bins is None:
        n_bins = res // 2
    fa = onp.fft.rfftn(delta_a)
    fb = onp.fft.rfftn(delta_b)
    Paa = onp.abs(fa) ** 2 * boxsize ** 3 / res ** 6
    Pbb = onp.abs(fb) ** 2 * boxsize ** 3 / res ** 6
    Pab = (fa * onp.conj(fb)).real * boxsize ** 3 / res ** 6
    kmag, bin_edges = _k_bins(delta_a.shape, boxsize, n_bins=n_bins)
    k, Paa_b, n_modes = _bin_radially(Paa, kmag, bin_edges)
    _, Pbb_b, _ = _bin_radially(Pbb, kmag, bin_edges)
    _, Pab_b, _ = _bin_radially(Pab, kmag, bin_edges)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r = Pab_b / onp.sqrt(Paa_b * Pbb_b)
    return k, Paa_b, Pbb_b, r, n_modes


def main():
    t0 = time.time()
    print("=== building Abacus's own REAL z=0.2 whole-box field "
         "(reusing the already-validated methodology) ===", flush=True)
    delta_abacus_full = build_abacus_real_field_z02()
    delta_abacus_sub = delta_abacus_full[LO:HI, LO:HI, LO:HI].copy()
    del delta_abacus_full
    gc.collect()
    print(f"... cropped Abacus real field to [{LO}:{HI}) -> shape={delta_abacus_sub.shape}, "
         f"{time.time()-t0:.1f}s", flush=True)

    print("\n=== building OUR OWN real-phase tiled assembly's field, matched resolution ===",
         flush=True)
    delta_ours_sub = build_our_tiled_field_deconv_192()
    print(f"... shape={delta_ours_sub.shape}, {time.time()-t0:.1f}s", flush=True)

    print("\n=== computing P(k), r(k) -- SAME z=0.2, SAME real phases, SAME window, "
         "SAME resolution, SAME code ===", flush=True)
    k, P_ours, P_abacus, r, n_modes = power_and_cross(delta_ours_sub, delta_abacus_sub,
                                                       BOXSIZE_CORE, n_bins=RES_CORE_CROP // 2)
    valid = n_modes > 0
    ratio = onp.where(P_abacus > 0, P_ours / P_abacus, onp.nan)
    fkp_relerr = onp.where(n_modes > 0, onp.sqrt(2.0 / onp.maximum(n_modes, 1)), onp.nan)

    print(f"{'k':>9}  {'P_ratio':>9}  {'r(k)':>8}  {'1-r':>10}  {'n_modes':>8}  "
         f"{'FKP relerr':>10}", flush=True)
    rows = []
    for i in range(len(k)):
        if not valid[i]:
            continue
        print(f"{k[i]:9.5f}  {ratio[i]:9.4f}  {r[i]:8.4f}  {1-r[i]:10.4e}  {n_modes[i]:8.0f}  "
             f"{fkp_relerr[i]*100:9.1f}%", flush=True)
        rows.append({"k": float(k[i]), "P_ratio": float(ratio[i]), "r": float(r[i]),
                    "n_modes": int(n_modes[i]), "fkp_relerr_pct": float(fkp_relerr[i] * 100)})

    k_nyq = onp.pi * RES_CORE_CROP / BOXSIZE_CORE
    band = valid & (k <= 0.1)
    print(f"\nk<=0.1 (science band): mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
         f"std={onp.nanstd(ratio[band]):.4f}  max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)

    with open(RESULTS_DIR / "abacus_realphase_field_level_compare.json", "w") as f:
        json.dump({"rows": rows, "k_nyquist": float(k_nyq), "res_core_crop": RES_CORE_CROP,
                  "boxsize_core": BOXSIZE_CORE, "z_final": Z_FINAL,
                  "wall_time_s": time.time() - t0}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k[valid], ratio[valid], "o-", ms=4, color="tab:blue", label="P_ours/P_Abacus(real)")
    ax.fill_between(k[valid], 1 - fkp_relerr[valid], 1 + fkp_relerr[valid], alpha=0.2,
                    color="gray", label="FKP sample-variance band (this comparison's own N_modes)")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title("P(k) ratio: real-phase tiled vs Abacus's OWN real z=0.2 field\n"
                "(matched z, phases, window, resolution)")
    ax.legend(fontsize=8)
    ax.set_ylim(0.5, 1.5)

    ax = axes[1]
    ax.semilogx(k[valid], r[valid], "o-", ms=4, color="tab:green")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation r(k): real-phase tiled vs\nAbacus's OWN real z=0.2 field")
    ax.set_ylim(0, 1.05)

    outpath = RESULTS_DIR / "abacus_realphase_field_level_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
