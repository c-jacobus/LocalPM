"""Low-k spectral deficit check, at the LITERAL production configuration this time -- follow-up to
RESULTS.md's "Low-k spectral deficit in the aperiodic-buffer production run" section, which found
the previously-reported ~0.66-3.14% deficit was substantially a measurement-reference artifact (an
isolated periodic/spectral sub-box missing the true super-box tidal environment), not a live
architecture defect -- but only verified this at "close to production" resolutions
(RES_SUPER=256/384, dx=5.208-7.8125), never at the ACTUAL production dx=1.953125 (RES_SUPER=1024)
the real `lightcone_512_tiled_subchunk.py` track used to report those numbers in the first place.

This script closes that gap without re-running the expensive chunk dynamics: the 8 sub-chunks at
the true production config (dx=1.953125, buffer=150 Mpc/h [BUF_CELLS=77], shell_width=10, N_P=16)
are ALREADY cached on $PSCRATCH from a prior session
(`lightcone_cache_res512_tiled/subchunk_{ix}_{iy}_{iz}_sw10.npz`) -- reused unmodified via
`lightcone_512_tiled_assemble_compare.load_subchunk_owned`/`scatter_to_mesh`.

What's NEW here is the REFERENCE: instead of `lightcone_512_tiled_periodic_and_spectral.py`'s own
`_crop_core()` (an isolated 1000 Mpc/h periodic sub-box with no access to the super-box's tidal
field -- exactly the diagnosed flaw), this builds a genuinely COMPLETE reference: a periodic
evolution of the ENTIRE 2000 Mpc/h super-box, then a Lagrangian-index core extraction from WITHIN
that whole-box result. Evolving the whole box at the full fine dx=1.953125 (RES_SUPER=1024,
~1.07B particles) is not tractable on one GPU; instead this uses the GHOST-MESH-DECOUPLING
companion IC `lightcone_512_tiled_extract.build_and_cache_ghost_super_box_ic()` (RES_SUPER_GHOST=
512, dx=3.90625, an EXACT block-average decimation of the SAME fine-resolution IC realization the
production sub-chunks were built from -- guaranteed phase-consistent, not an independently-drawn
coarser realization like the earlier "close to production" tests used). Since the science band
(k<0.1) sits deep below either mesh's own Nyquist, comparing the fine (dx=1.953125) tiled assembly
against this coarser (dx=3.90625) but COMPLETE reference is a legitimate, apples-to-apples test of
the low-k band specifically -- this project's own established "u*cot(u)" discretization systematic
is negligible this far below Nyquist.

Large intermediate outputs (whole-box reference positions, core-only positions/mesh) are saved to
a NEW scratch folder, not $HOME: /pscratch/sd/c/cjacobus/hyppm_runs/lowk_deficit_production_config/
Only the final figure (.png) and summary stats (.json) go to results/p_suite/.
"""
import gc
import json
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

from discodj import DiscoDJ
from hyppm import hyperbolic

from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast
from lightcone_512_periodic_ablation import run_no_split_lowmem
from lightcone_512_tiled_extract import (
    build_and_cache_ghost_super_box_ic, RES_SUPER, RES_SUPER_GHOST, _GHOST_DECIMATION_FACTOR,
    BOXSIZE_SUPER, OFFSET, RES_CORE_TOTAL, DX, DX_GHOST, A_INI, COSMO_KWARGS,
)
from lightcone_512_tiled_assemble_compare import load_subchunk_owned, scatter_to_mesh
from lightcone_512_tiled_extract import CACHE_DIR as SOURCE_CACHE_DIR

CS = 1.0
N_P = 16
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))

BOXSIZE_CORE = 1000.0
RES_CORE_ANALYSIS = 512          # matches lightcone_512_tiled_assemble_compare's own analysis mesh
K_NYQ = onp.pi * RES_CORE_ANALYSIS / BOXSIZE_CORE
K_HALF_NYQ = K_NYQ / 2

# Lagrangian core window in the COARSE ghost grid's own index space (factor-2 decimation of the
# fine grid's OFFSET/RES_CORE_TOTAL -- exact, since both are even by construction).
assert OFFSET % _GHOST_DECIMATION_FACTOR == 0
assert RES_CORE_TOTAL % _GHOST_DECIMATION_FACTOR == 0
LO_GHOST = OFFSET // _GHOST_DECIMATION_FACTOR
RES_CORE_GHOST = RES_CORE_TOTAL // _GHOST_DECIMATION_FACTOR
HI_GHOST = LO_GHOST + RES_CORE_GHOST
assert abs(RES_CORE_GHOST * DX_GHOST - BOXSIZE_CORE) < 1e-6

NEW_CACHE_DIR = Path(os.environ.get("PSCRATCH", "/tmp")) / "hyppm_runs" / "lowk_deficit_production_config"
NEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
COMPLETE_REF_PATH = NEW_CACHE_DIR / "complete_reference_wholebox_ghost512.npz"

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_complete_reference(force=False):
    """Periodic evolution of the WHOLE 2000 Mpc/h super-box at the coarse (dx=3.90625) ghost
    resolution -- the reference that DOES have access to the true super-box-scale environment,
    unlike `_crop_core()`'s isolated 1000 Mpc/h sub-box."""
    if COMPLETE_REF_PATH.exists() and not force:
        print(f"complete reference already cached at {COMPLETE_REF_PATH}", flush=True)
        with onp.load(COMPLETE_REF_PATH) as d:
            return d["pos"]

    t0 = time.time()
    print(f"CS={CS}, N_P={N_P}, TAU={TAU:.6e}, A_INI={A_INI}, RES_SUPER_GHOST={RES_SUPER_GHOST}, "
         f"BOXSIZE_SUPER={BOXSIZE_SUPER}", flush=True)

    q_grid, gp_grid, gm_grid = build_and_cache_ghost_super_box_ic()
    q = onp.asarray(q_grid).reshape(-1, 3)
    gp = onp.asarray(gp_grid).reshape(-1, 3)
    gm = onp.asarray(gm_grid).reshape(-1, 3)
    del q_grid, gp_grid, gm_grid
    gc.collect()
    n_part = q.shape[0]
    print(f"... whole-box ghost kernels ready, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables().cosmo

    q_j = jnp.asarray(q, dtype=jnp.float32)
    gp_j = jnp.asarray(gp, dtype=jnp.float32)
    gm_j = jnp.asarray(gm, dtype=jnp.float32)
    del q, gp, gm
    gc.collect()
    chunk_size = n_part // 32

    t1 = time.time()
    out = run_no_split_lowmem(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_SUPER_GHOST, A_INI, 1.0,
                              N_P, cs=CS, tau=TAU, dtype_num=32, chunk_size=chunk_size,
                              check_momentum=False)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... complete-reference dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)

    onp.savez(COMPLETE_REF_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
             boxsize=BOXSIZE_SUPER, res_pm=RES_SUPER_GHOST, n_p=N_P, cs=CS, tau=TAU,
             a_ini=A_INI, t_dyn=t_dyn)
    print(f"... saved to {COMPLETE_REF_PATH}", flush=True)
    return pos


def extract_lagrangian_core(pos_wholebox):
    """Mask final positions by their INITIAL (Lagrangian) grid index in the coarse ghost grid --
    mirrors `_crop_core()`'s convention exactly, just applied post-hoc instead of pre-evolution."""
    idx = onp.arange(RES_SUPER_GHOST)
    owned_1d = (idx >= LO_GHOST) & (idx < HI_GHOST)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    owned_flat = owned_3d.reshape(-1)
    assert owned_flat.sum() == RES_CORE_GHOST ** 3

    pos_core = onp.asarray(pos_wholebox)[owned_flat].copy()
    pos_core[:, 0] -= LO_GHOST * DX_GHOST
    pos_core[:, 1] -= LO_GHOST * DX_GHOST
    pos_core[:, 2] -= LO_GHOST * DX_GHOST
    return pos_core


def report(label, delta_a, delta_b, name_a, name_b):
    k, r, n = cross_correlation_coefficient_fast(delta_a, delta_b, BOXSIZE_CORE)
    _, p_a, _ = power_spectrum_fast(delta_a, BOXSIZE_CORE)
    _, p_b, _ = power_spectrum_fast(delta_b, BOXSIZE_CORE)
    ratio = onp.where(p_a > 0, p_b / p_a, onp.nan)
    valid = (n > 0) & (k <= K_HALF_NYQ)
    band = valid & (k < 0.1)
    result = {
        "k_half_nyq_max_1mr": float(onp.nanmax(1 - r[valid])),
        "k_half_nyq_max_Pratio_dev": float(onp.nanmax(onp.abs(ratio[valid] - 1))),
        "k_band_max_1mr": float(onp.nanmax(1 - r[band])),
        "k_band_max_Pratio_dev": float(onp.nanmax(onp.abs(ratio[band] - 1))),
    }
    print(f"\n{label} ({name_a} vs {name_b}):", flush=True)
    print(f"  k<=k_Nyq/2={K_HALF_NYQ:.3f}: max(1-r)={result['k_half_nyq_max_1mr']:.4e}, "
         f"max|P_ratio-1|={result['k_half_nyq_max_Pratio_dev']:.4e}", flush=True)
    print(f"  k<0.1 (science band):        max(1-r)={result['k_band_max_1mr']:.4e}, "
         f"max|P_ratio-1|={result['k_band_max_Pratio_dev']:.4e}", flush=True)
    return k, r, ratio, n, result


def main(force_reference=False):
    t0 = time.time()

    print("=== step 1: build/load the COMPLETE reference (whole-box periodic, coarse ghost mesh) ===",
         flush=True)
    pos_wholebox = build_complete_reference(force=force_reference)
    pos_complete_core = extract_lagrangian_core(pos_wholebox)
    del pos_wholebox
    gc.collect()
    print(f"... complete-reference core: {pos_complete_core.shape[0]} particles "
         f"(expected {RES_CORE_GHOST**3}), {time.time()-t0:.1f}s", flush=True)
    assert pos_complete_core.shape[0] == RES_CORE_GHOST ** 3

    onp.save(NEW_CACHE_DIR / "complete_reference_core_pos.npy", pos_complete_core.astype(onp.float32))
    delta_complete = scatter_to_mesh(pos_complete_core, boxsize=BOXSIZE_CORE, res=RES_CORE_ANALYSIS)
    del pos_complete_core
    gc.collect()
    print(f"... complete-reference core scattered to {RES_CORE_ANALYSIS}^3 mesh, {time.time()-t0:.1f}s",
         flush=True)

    print("\n=== step 2: assemble the 8 TRUE-PRODUCTION-RESOLUTION sub-chunks "
         "(dx=1.953125, buf=150 Mpc/h, shell_width=10, N_P=16) ===", flush=True)
    all_pos = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                all_pos.append(load_subchunk_owned(ix, iy, iz, suffix="_sw10"))
    pos_tiled = onp.concatenate(all_pos, axis=0)
    del all_pos
    expected_total = RES_CORE_TOTAL ** 3
    print(f"... assembled {pos_tiled.shape[0]} particles (expected {expected_total}), "
         f"{time.time()-t0:.1f}s", flush=True)
    assert pos_tiled.shape[0] == expected_total

    onp.save(NEW_CACHE_DIR / "tiled_production_sw10_assembled_pos.npy", pos_tiled.astype(onp.float32))
    delta_tiled = scatter_to_mesh(pos_tiled, boxsize=BOXSIZE_CORE, res=RES_CORE_ANALYSIS)
    del pos_tiled
    gc.collect()
    print(f"... tiled assembly scattered, {time.time()-t0:.1f}s", flush=True)

    print("\n=== step 3: (context only) load the OLD, flawed isolated-crop references, "
         "already cached ===", flush=True)
    with onp.load(SOURCE_CACHE_DIR / "periodic_ablation_tiled_core.npz") as d:
        pos_periodic_isolated = d["pos"]
    delta_periodic_isolated = scatter_to_mesh(pos_periodic_isolated, boxsize=BOXSIZE_CORE,
                                              res=RES_CORE_ANALYSIS)
    del pos_periodic_isolated
    gc.collect()

    print("\n=== step 4: compare, k-resolved, aggregate-then-ratio ===", flush=True)
    k_main, r_main, ratio_main, n_main, res_main = report(
        "TILED (production dx=1.953125, sw10) vs COMPLETE reference (whole-box, coarse ghost mesh)",
        delta_complete, delta_tiled, "complete_reference", "tiled_production")
    k_ctx, r_ctx, ratio_ctx, n_ctx, res_ctx = report(
        "TILED (production dx=1.953125, sw10) vs OLD isolated-periodic-crop reference (for context)",
        delta_periodic_isolated, delta_tiled, "isolated_periodic_crop", "tiled_production")
    k_diag, r_diag, ratio_diag, n_diag, res_diag = report(
        "COMPLETE reference vs OLD isolated-periodic-crop reference "
        "(pure effect of reference completeness)",
        delta_periodic_isolated, delta_complete, "isolated_periodic_crop", "complete_reference")

    summary = {
        "config": {
            "dx_production": DX, "res_super_production": RES_SUPER,
            "dx_ghost_reference": DX_GHOST, "res_super_ghost": RES_SUPER_GHOST,
            "boxsize_super": BOXSIZE_SUPER, "boxsize_core": BOXSIZE_CORE,
            "buffer_mpc": 150.0, "shell_width": 10, "n_p": N_P, "n_chunks_per_axis": 2,
        },
        "tiled_vs_complete_reference": res_main,
        "tiled_vs_isolated_crop_reference_context": res_ctx,
        "complete_vs_isolated_crop_reference_diagnostic": res_diag,
        "wall_time_s": time.time() - t0,
    }
    with open(RESULTS_DIR / "lowk_deficit_production_config.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved summary JSON to {RESULTS_DIR / 'lowk_deficit_production_config.json'}", flush=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    for name, delta, ls in [("tiled (production dx=1.953)", delta_tiled, "-"),
                            ("complete reference (whole-box)", delta_complete, "--"),
                            ("isolated periodic crop (old ref)", delta_periodic_isolated, ":")]:
        k, p, n = power_spectrum_fast(delta, BOXSIZE_CORE)
        v = (n > 0) & (k <= K_NYQ)
        ax.loglog(k[v], p[v], ls, label=name)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_HALF_NYQ, color="gray", ls="--", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k) [(Mpc/h)^3]")
    ax.set_title("P(k): production-resolution tiled assembly vs references\n"
                "core=1000 Mpc/h, analysis mesh RES=512")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for k_arr, r_arr, n_arr, label in [(k_main, r_main, n_main, "tiled vs COMPLETE ref"),
                                       (k_ctx, r_ctx, n_ctx, "tiled vs isolated-crop ref"),
                                       (k_diag, r_diag, n_diag, "complete vs isolated-crop ref")]:
        v = (n_arr > 0) & (k_arr <= K_HALF_NYQ)
        ax.semilogx(k_arr[v], 1 - r_arr[v], label=label)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1 - r(k)")
    ax.set_yscale("log")
    ax.set_title("Phase accuracy (lower = better)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for k_arr, ratio_arr, n_arr, label in [(k_main, ratio_main, n_main, "tiled/COMPLETE ref"),
                                           (k_ctx, ratio_ctx, n_ctx, "tiled/isolated-crop ref"),
                                           (k_diag, ratio_diag, n_diag, "complete/isolated-crop ref")]:
        v = (n_arr > 0) & (k_arr <= K_HALF_NYQ)
        ax.semilogx(k_arr[v], ratio_arr[v], label=label)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio(k)")
    ax.set_title("Amplitude ratio")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    valid = (n_main > 0) & (k_main <= 0.1)
    ax.semilogx(k_main[valid], 1 - r_main[valid], "o-", ms=3, label="1-r (tiled vs complete ref)")
    ax2 = ax.twinx()
    ax2.semilogx(k_main[valid], onp.abs(ratio_main[valid] - 1), "s-", ms=3, color="tab:orange",
                label="|P_ratio-1|")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1-r(k)", color="tab:blue")
    ax2.set_ylabel("|P_ratio(k)-1|", color="tab:orange")
    ax.set_title("Science band (k<0.1) detail: tiled vs COMPLETE reference\n"
                "(the actual production-config answer)")

    outpath = RESULTS_DIR / "lowk_deficit_production_config_pk_rk.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    force_reference = "--force" in sys.argv
    main(force_reference=force_reference)
