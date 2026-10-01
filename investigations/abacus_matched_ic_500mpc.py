"""Phase-matched, single-box (no tiling) validation, per explicit user request: can our own
forward model (`hyppm.driver.run_no_split`), started from Abacus's REAL ic_dens phases (not an
independent synthetic realization), produce a genuinely correlated (r(k)>0) final field against
Abacus's own real z=0.2 output? This is the FIRST, smallest, simplest version of that test -- a
monolithic 500 Mpc/h periodic box, no buffer/ghost/tiling machinery at all -- meant to validate the
basic matched-IC pipeline before scaling up to a bigger or tiled volume.

Why 500 Mpc/h specifically: Abacus's public `ic_dens_N576` (real IC density field, the actual
`AbacusSummit_base_c000_ph000` box, BOXSIZE=2000 Mpc/h, RES=576, dx=3.4722 Mpc/h) satisfies
`576 = 4*144` and `2000 = 4*500` EXACTLY -- so a plain real-space crop of the FIRST 144 cells per
axis (`density_576[0:144,0:144,0:144]`) is an EXACT 500 Mpc/h sub-region at Abacus's own NATIVE
resolution, with NO downsampling/upsampling needed at all (unlike `abacus_chunked_highres_compare.
py`'s own 576->512 Fourier-truncation resample, needed there only because that script's target
mesh size didn't divide evenly). Every mode used here is genuinely real Abacus information, nothing
invented at higher-k than Abacus's own release actually contains.

Honest scope, stated up front: this is the SIMPLEST possible version of the test. A hard real-space
crop, then treating the crop as its own periodic 500 Mpc/h box, imposes an approximate periodicity
at the crop boundary that isn't really there in the parent 2000 Mpc/h box -- the same window-
function approximation this project has used and validated throughout (e.g.
`abacus_windowed_crop_reduction.py`'s own "crop both sides identically, window cancels in the
ratio" methodology) is relied on here again, on both the dynamics-input side (this script) and the
ground-truth side (Abacus's own real z=0.2 field, cropped to the IDENTICAL corner). If a more
accurate version is wanted later, `checkpointed_multi_chunk.run_open_buffered_subbox_general_
checkpointed` (already used for exactly this purpose in `abacus_chunked_highres_compare.py`, with a
real buffer/2LPT-ghost boundary instead of an imposed periodicity) is the natural next, more
accurate step -- not attempted here per the user's own explicit "start small, no tiling" instruction.

Zel'dovich-only ICs (psi_2_ex=0), matching `abacus_chunked_highres_compare.py`'s own established
convention: Abacus's real `ic_dens` is already time-evolved to z_init=99, and `psi_1` computed from
it via `fft_2lpt` is the correct physical Zel'dovich displacement at that epoch (verified to machine
precision against Abacus's own `ic_disp` in an earlier session) -- but `psi_2_ex` is quadratic in
phi1, so a z_init=99-scaled input gives it an unresolved growth-scaling ambiguity this project has
not fixed. G6 (this project's own dedicated ablation) already showed the missing 2nd-order term
barely matters after 6 BullFrog steps, so Zel'dovich-only sidesteps this cleanly.
"""
import time
import json
import gc
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import abacusnbody.data.asdf as abasdf  # noqa: F401  -- registers the blosc ASDF decompressor
import asdf
from abacusnbody.data.read_abacus import read_asdf

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit, hyperbolic
from hyppm.diagnostics import power_spectrum, cross_power_spectrum, _k_bins, _bin_radially

from hyppm.ic.local_2lpt import fft_2lpt

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N576.asdf"
BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"

H0 = 67.36
OMEGA_B_PHYS = 0.02237
OMEGA_CDM_PHYS = 0.12
OMEGA_NCDM_PHYS = 0.0006442
N_S = 0.9649
SIGMA8 = 0.8079
SUBSAMPLE_FRAC = 0.03
H = H0 / 100.0
COSMO_KWARGS = dict(Omega_c=(OMEGA_CDM_PHYS + OMEGA_NCDM_PHYS) / H ** 2, Omega_b=OMEGA_B_PHYS / H ** 2,
                    h=H, n_s=N_S, sigma8=SIGMA8)

RES_NATIVE_FULL = 576
BOXSIZE_FULL = 2000.0
DX = BOXSIZE_FULL / RES_NATIVE_FULL  # 3.47222 Mpc/h -- Abacus's own native ic_dens resolution
RES = RES_NATIVE_FULL // 4  # 144
BOXSIZE = RES * DX  # exactly 500.0 Mpc/h

Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)
N_P = 6
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))


def crop_ic():
    out_path = CACHE_DIR / f"ic_crop_res{RES}.npz"
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta_crop"], d["grad_phi_ini"], d["q"]

    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576, shape={density_576.shape}, {time.time()-t0:.1f}s", flush=True)

    delta_crop = density_576[0:RES, 0:RES, 0:RES].copy()
    del density_576
    gc.collect()
    print(f"cropped [0,{RES})^3 corner ([0,{BOXSIZE:.1f}) Mpc/h), mean={delta_crop.mean():.3e} "
         f"std={delta_crop.std():.4f}, {time.time()-t0:.1f}s", flush=True)

    psi_1, _ = fft_2lpt(jnp.asarray(delta_crop), BOXSIZE, aliased=True)
    psi_1 = onp.asarray(psi_1)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D(a_ini={A_INI:.4f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini = psi_1 / D_ai  # driver.initial_state multiplies by D_i itself -- undo that here
                                # so the physical (already-correct) psi_1 comes out unchanged

    dj_grid = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    q = onp.asarray(dj_grid.q).reshape(-1, 3)

    onp.savez(out_path, delta_crop=delta_crop, grad_phi_ini=grad_phi_ini.reshape(-1, 3), q=q)
    print(f"saved to {out_path}, {time.time()-t0:.1f}s", flush=True)
    return delta_crop, grad_phi_ini.reshape(-1, 3), q


def run_ours(q, grad_phi_ini, force=False):
    out_path = CACHE_DIR / f"our_method_res{RES}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"]

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    grad_inv_mu2 = jnp.zeros_like(jnp.asarray(grad_phi_ini))  # Zel'dovich-only

    t0 = time.time()
    print(f"=== running our method (driver.run_no_split), RES={RES} (matched), BOXSIZE={BOXSIZE}, "
         f"z_init={Z_INIT}->z_final={Z_FINAL}, N_p={N_P} ===", flush=True)
    result = driver.run_no_split(cosmo, jnp.asarray(q), jnp.asarray(grad_phi_ini), grad_inv_mu2,
                                 BOXSIZE, RES, A_INI, A_END, N_P, cs=CS, tau=TAU,
                                 apply_correction=True, warm_start_predictor="growth_scaled")
    pos = onp.asarray(result["pos"])
    print(f"our method done, {time.time()-t0:.1f}s", flush=True)
    onp.savez(out_path, pos=pos)
    return pos


def build_abacus_ground_truth_crop(force=False):
    out_path = CACHE_DIR / f"abacus_z0.2_crop_res{RES}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta_crop"], float(d["P_shot"]), int(d["n_sample_in_crop"])

    import glob

    def iter_slab_files():
        for kind in ("field_rv_A", "halo_rv_A"):
            files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/{kind}/{kind}_*.asdf"))
            for f in files:
                yield kind, f

    t0 = time.time()
    mesh = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    n_sample_in_crop = 0
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process (cropping to [0,{BOXSIZE:.0f})^3)", flush=True)
    for i, (kind, fn) in enumerate(files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        in_crop = onp.all((pos >= 0) & (pos < BOXSIZE), axis=-1)
        pos_crop = pos[in_crop]
        n_crop = pos_crop.shape[0]
        n_sample_in_crop += n_crop
        if n_crop > 0:
            w = jnp.full((n_crop, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), n_crop, RES, BOXSIZE, dtype_num=64,
                          worder=2, weight=w)
        if i % 20 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {kind} n={n} n_in_crop={n_crop}, "
                 f"{time.time()-t0:.1f}s", flush=True)

    n_true_density_full = (n_sample_total / SUBSAMPLE_FRAC) / BOXSIZE_FULL ** 3
    rho_bar_true = n_true_density_full * (BOXSIZE / RES) ** 3
    delta_crop = onp.asarray(mesh) / rho_bar_true - 1.0
    P_shot = 1.0 / (SUBSAMPLE_FRAC * n_true_density_full)
    print(f"rho_bar_true={rho_bar_true:.4f}  delta_bar={delta_crop.mean():.3e}  "
         f"n_sample_in_crop={n_sample_in_crop}  P_shot={P_shot:.4e}, {time.time()-t0:.1f}s",
         flush=True)

    onp.savez(out_path, delta_crop=delta_crop.astype(onp.float32), P_shot=P_shot,
             n_sample_in_crop=n_sample_in_crop)
    return delta_crop, P_shot, n_sample_in_crop


def deconvolve(delta, boxsize, res, worder=2):
    dx = boxsize / res
    shape = delta.shape
    grid = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** worder * sinc(ky * dx / 2.0) ** worder * sinc(kz * dx / 2.0) ** worder
    f = onp.fft.rfftn(onp.asarray(delta))
    return onp.fft.irfftn(f / W ** 2, s=shape)


def main():
    t0 = time.time()
    print(f"=== Phase-matched, single-box (no tiling) validation: RES={RES}, BOXSIZE={BOXSIZE} "
         f"Mpc/h, dx={DX:.5f} (Abacus's own native ic_dens resolution, no resampling), "
         f"z_init={Z_INIT}->z_final={Z_FINAL} ===", flush=True)

    delta_ic, grad_phi_ini, q = crop_ic()
    print(f"IC ready, {time.time()-t0:.1f}s", flush=True)

    pos_ours = run_ours(q, grad_phi_ini)
    print(f"our method ready, {time.time()-t0:.1f}s", flush=True)

    delta_abacus_final, P_shot_abacus, n_sample_in_crop = build_abacus_ground_truth_crop()
    print(f"abacus ground truth ready, {time.time()-t0:.1f}s", flush=True)

    n_part = RES ** 3
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_ours_final = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part, RES, BOXSIZE,
                                          dtype_num=64, worder=2))
    P_shot_ours = BOXSIZE ** 3 / n_part

    # Deconvolve BOTH sides identically (worder=2 CIC on both) before comparing -- the exact
    # asymmetric-deconvolution bug found and fixed in the tiled/mosaic comparison earlier this
    # session; not repeating it here.
    delta_ours_deconv = deconvolve(delta_ours_final, BOXSIZE, RES)
    delta_abacus_deconv = deconvolve(onp.asarray(delta_abacus_final, dtype=onp.float64), BOXSIZE, RES)

    n_bins = RES // 2
    centers_o, P_o, nm_o = power_spectrum(delta_ours_deconv, BOXSIZE, n_bins=n_bins)
    centers_a, P_a, nm_a = power_spectrum(delta_abacus_deconv, BOXSIZE, n_bins=n_bins)
    _, C_oa, _ = cross_power_spectrum(delta_ours_deconv, delta_abacus_deconv, BOXSIZE, n_bins=n_bins)

    P_o_s = P_o - P_shot_ours
    P_a_s = P_a - P_shot_abacus
    r_oa = C_oa / onp.sqrt(onp.clip(P_o_s * P_a_s, 1e-300, None))
    ratio_oa = onp.where(P_a_s > 0, P_o_s / P_a_s, onp.nan)

    valid = (nm_o > 0) & (nm_a > 0)
    k_nyq = onp.pi * RES / BOXSIZE
    mask_all = valid
    mask_sci = valid & (centers_o <= 0.1)
    print(f"\n=== Result (k_Nyq={k_nyq:.3f}) ===", flush=True)
    print(f"  P_ratio, all valid k: mean={ratio_oa[mask_all].mean():.4f}  "
         f"std={ratio_oa[mask_all].std():.4f}", flush=True)
    print(f"  P_ratio, k<=0.1: mean={ratio_oa[mask_sci].mean():.4f}  "
         f"std={ratio_oa[mask_sci].std():.4f}", flush=True)
    print(f"  r(k), all valid k: mean={onp.nanmean(r_oa[mask_all]):.4f}  "
         f"std={onp.nanstd(r_oa[mask_all]):.4f}", flush=True)
    print(f"  r(k), k<=0.1: mean={onp.nanmean(r_oa[mask_sci]):.4f}  "
         f"std={onp.nanstd(r_oa[mask_sci]):.4f}", flush=True)
    for i in onp.where(mask_all)[0][::max(1, mask_all.sum() // 20)]:
        print(f"    k={centers_o[i]:.4f}  P_ratio={ratio_oa[i]:.4f}  r={r_oa[i]:.4f}  "
             f"n_modes={nm_o[i]}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, dx=DX, z_init=Z_INIT, z_final=Z_FINAL, n_p=N_P,
                 n_sample_in_crop=n_sample_in_crop,
                 mean_ratio=float(ratio_oa[mask_all].mean()), std_ratio=float(ratio_oa[mask_all].std()),
                 mean_ratio_sci=float(ratio_oa[mask_sci].mean()), std_ratio_sci=float(ratio_oa[mask_sci].std()),
                 mean_rk=float(onp.nanmean(r_oa[mask_all])), std_rk=float(onp.nanstd(r_oa[mask_all])),
                 mean_rk_sci=float(onp.nanmean(r_oa[mask_sci])),
                 k_centers=centers_o.tolist(), ratio=ratio_oa.tolist(), r_k=r_oa.tolist(),
                 n_modes=nm_o.tolist())
    with open(RESULTS_DIR / "abacus_matched_ic_500mpc.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {RESULTS_DIR / 'abacus_matched_ic_500mpc.json'}", flush=True)

    # --- Figures ---
    SLAB_CELLS = 4
    iz0, iz1 = RES // 2 - SLAB_CELLS // 2, RES // 2 + SLAB_CELLS // 2

    def slab(d3):
        return onp.asarray(d3)[:, :, iz0:iz1].mean(axis=2)

    log_ic = onp.log10(1 + slab(delta_ic))
    log_ours_final = onp.log10(onp.clip(1 + slab(delta_ours_final), 1e-3, None))
    log_abacus_final = onp.log10(onp.clip(1 + slab(delta_abacus_final), 1e-3, None))

    # Figure 1: matched IC sanity check (both should be near-identical -- same source data)
    fig1, ax1 = plt.subplots(figsize=(6.5, 6))
    im = ax1.imshow(log_ic.T, origin="lower", cmap="inferno", extent=[0, BOXSIZE, 0, BOXSIZE])
    ax1.set_title(f"Shared initial condition (z_init={Z_INIT}), directly from Abacus's own "
                 f"ic_dens_N576\ncropped to [0,{BOXSIZE:.0f})$^3$ -- input to OUR forward model")
    ax1.set_xlabel("x [Mpc/h]"); ax1.set_ylabel("y [Mpc/h]")
    fig1.colorbar(im, ax=ax1, label=r"$\log_{10}(1+\delta_{\rm ini})$")
    fig1.tight_layout()
    fig1.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_ic_slice.png", dpi=140, bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_ic_slice.png'}", flush=True)

    # Figure 2: final-time density slice, ours vs Abacus's real z=0.2 field, matched colorscale
    combined = onp.concatenate([log_ours_final.ravel(), log_abacus_final.ravel()])
    vmin, vmax = onp.percentile(combined, [0.5, 99.5])
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    axes2[0].imshow(log_ours_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                   extent=[0, BOXSIZE, 0, BOXSIZE])
    axes2[0].set_title(f"HYP-PM (matched IC, no tiling), z={Z_FINAL}")
    axes2[1].imshow(log_abacus_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                   extent=[0, BOXSIZE, 0, BOXSIZE])
    axes2[1].set_title(f"Abacus real field, same [0,{BOXSIZE:.0f})$^3$ window, z={Z_FINAL}")
    for ax in axes2:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig2.suptitle(f"Phase-matched final density slice (r(k)={result['mean_rk_sci']:.3f} at k<=0.1, "
                 f"science band) --\nsame colorscale, dx={DX:.4f} Mpc/h", y=1.05)
    fig2.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_final_slice.png", dpi=140,
                bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_final_slice.png'}", flush=True)

    # Figure 3: P(k) ratio and r(k), all available bins
    fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    ax3a.plot(centers_o[mask_all], ratio_oa[mask_all], "o-", ms=3, lw=0.8, color="#2a6f97",
             label=f"P_ratio (mean={result['mean_ratio']:.3f})")
    ax3a.axhline(1.0, color="black", lw=0.8, ls=":")
    ax3a.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax3a.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
    ax3a.set_title(f"Phase-matched (real Abacus IC), single box, no tiling -- "
                  f"{mask_all.sum()} k-bins\nRES={RES}, BOXSIZE={BOXSIZE:.0f} Mpc/h, N_p={N_P}")
    ax3a.legend(fontsize=9); ax3a.set_ylim(0.0, 2.0)

    ax3b.plot(centers_o[mask_all], r_oa[mask_all], "o-", ms=3, lw=0.8, color="#c1440e",
             label=f"r(k) (mean={result['mean_rk']:.3f}, k<=0.1: {result['mean_rk_sci']:.3f})")
    ax3b.axhline(1.0, color="black", lw=0.8, ls=":")
    ax3b.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax3b.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax3b.set_xlabel("k [h/Mpc]"); ax3b.set_ylabel(r"$r(k)$")
    ax3b.legend(fontsize=9); ax3b.set_ylim(-0.2, 1.1)
    fig3.tight_layout()
    fig3.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_pk_rk.png", dpi=140, bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_pk_rk.png'}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
