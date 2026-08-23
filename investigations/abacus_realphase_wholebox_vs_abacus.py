"""The decisive test, per direct user follow-up to the methodological deep-dive: comparing on the
FULL, UNCROPPED 2000 Mpc/h box eliminates BOTH remaining candidate mechanisms at once --
Lagrangian-vs-Eulerian crop-selection mismatch (mechanism 3) and tophat window leakage
(mechanism 4) both exist ONLY because of the crop. With no crop, only mechanism 1 (genuine
forward-model difference) can remain, which is the thing this comparison is actually meant to
measure.

Built at RES_PM=384 (dx=5.208333 Mpc/h, k_Nyquist=0.603) -- deliberately matching `abacus_
density_reduction.py`'s own already-cached, already-gated resolution for Abacus's real z=0.2
field, so NEITHER side needs re-deriving and the two fields sit on the IDENTICAL native mesh (no
resolution-mismatch artifact -- see this session's own new CLAUDE.md standing rule, and `lowk_
deficit_highk_diagnosis.py`'s own 672%-at-k=0.7 cautionary tale). k<=0.5 is the honest target
(k/k_Nyquist=0.63, comfortably inside the trusted band) -- no need for the memory-blocked fine
full-box run.

Wrapping (DISCO-DJ's own default `scatter()` behavior, `np.mod(pos, boxsize)`), not dropping: for
a genuinely periodic whole box, a particle leaving one face genuinely re-enters the opposite one,
so wrapping is simply correct -- unlike the crop-based comparisons earlier this session, where
neither wrapping nor dropping was right. No tiling/Lagrangian-ownership assembly is involved here
at all (this is a single monolithic periodic run, not stitched from sub-chunks), so the
"union of tiles must cover the box exactly once" concern does not arise structurally -- verified
directly below anyway (explicit particle-count and mass-conservation asserts) as the requested
gate, cheap insurance regardless.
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

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import hyperbolic, forcesplit
from hyppm.diagnostics import _k_bins, _bin_radially

from local_2lpt import fft_2lpt
from lightcone_512_periodic_ablation import run_no_split_lowmem
from abacus_tiled_extract import COSMO_KWARGS
from abacus_realphase_field_level_compare import LOCAL_CACHE_DIR as ABACUS_FIELD_CACHE_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_realphase_wholebox_vs_abacus")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N1152.asdf"
RES_NATIVE = 1152

BOXSIZE_SUPER = 2000.0
RES_PM = 384                       # matches abacus_density_reduction.py's own gated resolution
DX = BOXSIZE_SUPER / RES_PM        # 5.208333
K_NYQ = onp.pi * RES_PM / BOXSIZE_SUPER   # 0.603
Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)      # 0.8333 -- matches abacus_tiled_subchunk.py's own dynamics
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))


def fourier_downsample(delta, n2):
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0
    X = onp.fft.fftn(onp.asarray(delta))
    half = n2 // 2
    idx = onp.r_[0:half + 1, n1 - half + 1:n1]
    Y = X[onp.ix_(idx, idx, idx)]
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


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
    return onp.fft.irfftn(f / W, s=delta.shape, axes=(0, 1, 2))


def build_realphase_ic_384(force=False):
    q_path = CACHE_DIR / "q_grid_384.npy"
    gp_path = CACHE_DIR / "gp_grid_384.npy"
    if q_path.exists() and gp_path.exists() and not force:
        print(f"[cache hit] {q_path}, {gp_path}", flush=True)
        return onp.load(q_path), onp.load(gp_path)

    t0 = time.time()
    import abacusnbody.data.asdf as abasdf  # noqa: F401
    import asdf
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_native = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"... loaded real Abacus ic_dens_N{RES_NATIVE}, {time.time()-t0:.1f}s", flush=True)

    delta_384 = fourier_downsample(density_native, RES_PM)
    print(f"... downsampled {RES_NATIVE}->{RES_PM}: mean={delta_384.mean():.3e} "
         f"std={delta_384.std():.4f}, {time.time()-t0:.1f}s", flush=True)
    del density_native
    gc.collect()

    with jax.default_device(jax.devices("cpu")[0]):
        psi_1, _ = fft_2lpt(jnp.asarray(delta_384), BOXSIZE_SUPER, aliased=True)
        psi_1 = onp.asarray(psi_1)
    del delta_384
    gc.collect()

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"... D(a_ini={A_INI:.6f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini_grid = (psi_1 / D_ai).reshape(RES_PM, RES_PM, RES_PM, 3)

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q).reshape(RES_PM, RES_PM, RES_PM, 3)
    print(f"... built real-phase IC at RES_PM={RES_PM} in {time.time()-t0:.1f}s", flush=True)

    onp.save(q_path, q_grid)
    onp.save(gp_path, grad_phi_ini_grid)
    return q_grid, grad_phi_ini_grid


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
    print(f"=== building real-phase whole-box IC at RES_PM={RES_PM} (matching Abacus's own "
         f"reduction resolution exactly) ===", flush=True)
    q_grid, gp_grid = build_realphase_ic_384()
    n_part = RES_PM ** 3
    q_flat = q_grid.reshape(-1, 3)
    gp_flat = gp_grid.reshape(-1, 3)
    gm_flat = onp.zeros_like(gp_flat)   # Zel'dovich-only, matching established precedent
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== running whole-box dynamics: z_init={Z_INIT}->z_final={Z_FINAL}, N_P={N_P}, "
         f"CS={CS}, TAU={TAU:.6e} ===", flush=True)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    q_j = jnp.asarray(q_flat, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_flat, dtype=jnp.float32)
    gm_j = jnp.asarray(gm_flat, dtype=jnp.float32)
    del q_grid, gp_grid, q_flat, gp_flat, gm_flat
    gc.collect()

    t1 = time.time()
    out = run_no_split_lowmem(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM, A_INI, A_END, N_P,
                              cs=CS, tau=TAU, dtype_num=32, chunk_size=n_part // 32,
                              check_momentum=False)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}, final a={out['a']:.4f}",
         flush=True)

    print("\n=== MASS AUDIT GATE ===", flush=True)
    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    print(f"particle count preserved exactly: {pos.shape[0]} == {n_part}^(1/3)^3", flush=True)

    delta_ours = onp.asarray(scatter(jnp.zeros((RES_PM,) * 3, dtype=jnp.float64),
                                     jnp.asarray(pos, dtype=jnp.float64), n_part, RES_PM,
                                     BOXSIZE_SUPER, dtype_num=64, worder=2, chunk_size=None))
    mass_total = float((delta_ours + 1.0).sum())
    print(f"sum(1+delta) = {mass_total:.6f}  (expect exactly {n_part} = {float(n_part):.6f}), "
         f"rel_err={abs(mass_total-n_part)/n_part:.3e}", flush=True)
    assert abs(mass_total - n_part) / n_part < 1e-10, "mass audit FAILED"
    print("MASS AUDIT PASSED", flush=True)

    delta_ours_deconv = deconvolve_full(delta_ours, BOXSIZE_SUPER, worder=2)
    del delta_ours
    gc.collect()
    onp.save(CACHE_DIR / "our_wholebox_realphase_delta_deconv384.npy",
             delta_ours_deconv.astype(onp.float32))
    print(f"... deconvolved and cached, {time.time()-t0:.1f}s", flush=True)

    print("\n=== loading Abacus's OWN real z=0.2 whole-box field "
         "(already cached, SAME RES_PM=384 -- no resolution mismatch) ===", flush=True)
    delta_abacus = onp.load(ABACUS_FIELD_CACHE_DIR / f"abacus_real_delta_deconv_res{RES_PM}_z02.npy")
    print(f"... shape={delta_abacus.shape}", flush=True)

    print("\n=== computing P(k), r(k) -- WHOLE BOX, no crop, matched phases, matched z, "
         "matched resolution, matched code ===", flush=True)
    k, P_ours, P_abacus, r, n_modes = power_and_cross(delta_ours_deconv.astype(onp.float64),
                                                       delta_abacus.astype(onp.float64),
                                                       BOXSIZE_SUPER, n_bins=RES_PM // 2)
    valid = (n_modes > 0) & (k <= 0.5)
    ratio = onp.where(P_abacus > 0, P_ours / P_abacus, onp.nan)

    print(f"{'k':>9}  {'P_ratio':>9}  {'r(k)':>8}  {'1-r':>10}  {'n_modes':>8}", flush=True)
    rows = []
    for i in range(len(k)):
        if not valid[i]:
            continue
        print(f"{k[i]:9.5f}  {ratio[i]:9.4f}  {r[i]:8.4f}  {1-r[i]:10.4e}  {n_modes[i]:8.0f}",
             flush=True)
        rows.append({"k": float(k[i]), "P_ratio": float(ratio[i]), "r": float(r[i]),
                    "n_modes": int(n_modes[i])})

    band = valid & (k <= 0.1)
    print(f"\nk<=0.1 (science band): mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
         f"std={onp.nanstd(ratio[band]):.4f}  max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)
    band5 = valid & (k <= 0.5)
    print(f"k<=0.5 (requested target): mean(P_ratio)={onp.nanmean(ratio[band5]):.4f}  "
         f"std={onp.nanstd(ratio[band5]):.4f}  max(1-r)={onp.nanmax(1-r[band5]):.4e}", flush=True)

    with open(RESULTS_DIR / "abacus_realphase_wholebox_vs_abacus.json", "w") as f:
        json.dump({"rows": rows, "k_nyquist": float(K_NYQ), "res_pm": RES_PM,
                  "boxsize": BOXSIZE_SUPER, "z_final": Z_FINAL, "n_p": N_P,
                  "wall_time_s": time.time() - t0}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k[valid], ratio[valid], "o-", ms=4, color="tab:blue")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title("P(k) ratio: whole-box real-phase vs Abacus's OWN real z=0.2 field\n"
                "NO crop, matched z/phase/resolution -- the definitive measurement")
    ax.legend(fontsize=8)
    ax.set_ylim(0.5, 1.5)

    ax = axes[1]
    ax.semilogx(k[valid], r[valid], "o-", ms=4, color="tab:green")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation r(k): whole-box real-phase vs\nAbacus's OWN real z=0.2 field")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "abacus_realphase_wholebox_vs_abacus.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
