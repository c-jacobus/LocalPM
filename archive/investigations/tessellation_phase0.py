"""TESSELLATION_AND_FUSION.md T.5 -- Phase 0, from CACHED data only, no dynamics. G1 (inverted-tet
fraction vs Lagrangian coarsening) and G2 (the decisive one: does tessellation density at
`res_pm=512` match or beat CIC density at `res_pm=1024`, per real Quijote ground truth?).

Operates on the SAME cached `disp_z0.0.npy` (real N-body ground truth, Lagrangian-indexed) this
project's whole Quijote track already uses -- reusing `power_and_cross`, the whole-box/no-crop
discipline, and the "match analysis mesh to particle count" standing rule unchanged.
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    power_and_cross, deconvolve_full, fourier_downsample,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_META, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from tessellation_deposit import tessellation_deposit, tet_vertices, signed_volume, N_TETS_PER_CUBE

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DX_PART = BOXSIZE_SUPER / RES_PARTICLE   # 1.953125


def load_final_positions():
    """q_grid + real N-body disp_z0.0.npy -- the SAME real ground truth used throughout this
    project's Quijote track, Lagrangian-indexed (q_grid[i,j,k]=(i,j,k)*dx_part)."""
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    disp_z0 = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_grid = (q_grid.astype(onp.float64) + disp_z0.astype(onp.float64))
    return x_grid


def g1_inverted_tet_fraction():
    print("=== G1: inverted-tet fraction vs Lagrangian coarsening ===", flush=True)
    x_grid_full = load_final_positions()
    results = []
    for n in (1, 2, 3, 4, 6):
        x_coarse = onp.ascontiguousarray(x_grid_full[::n, ::n, ::n, :])
        x_j = jnp.asarray(x_coarse)
        dx_macro = DX_PART * n
        boxsize_eff = BOXSIZE_SUPER   # true box; coarsening only changes the STEP, not the box
        n_inverted = 0
        n_total = 0
        v_all = []
        for tet_idx in range(N_TETS_PER_CUBE):
            x0, x1, x2, x3 = tet_vertices(x_j, tet_idx)
            V = signed_volume(x0, x1, x2, x3, boxsize_eff)
            V_np = onp.asarray(V)
            n_inverted += int(onp.sum(V_np < 0))
            n_total += V_np.size
            v_all.append(onp.abs(V_np).reshape(-1))
        v_all = onp.concatenate(v_all)
        frac_inverted = n_inverted / n_total
        # mass fraction in inverted elements: recompute signed V once more, weight by |V| where V<0
        v_signed_all = []
        for tet_idx in range(N_TETS_PER_CUBE):
            x0, x1, x2, x3 = tet_vertices(x_j, tet_idx)
            V = signed_volume(x0, x1, x2, x3, boxsize_eff)
            v_signed_all.append(onp.asarray(V).reshape(-1))
        v_signed_all = onp.concatenate(v_signed_all)
        mass_frac_inverted = onp.sum(onp.abs(v_signed_all[v_signed_all < 0])) / onp.sum(onp.abs(v_signed_all))
        print(f"  n={n} (dx_macro={dx_macro:.3f} Mpc/h): frac_inverted={frac_inverted:.4f}, "
             f"mass_frac_inverted={mass_frac_inverted:.4f}, "
             f"|V|/dx_macro^3 [mean/median/max]="
             f"[{onp.mean(v_all)/dx_macro**3:.3f}/{onp.median(v_all)/dx_macro**3:.3f}/"
             f"{onp.max(v_all)/dx_macro**3:.3f}]", flush=True)
        results.append({"n": n, "dx_macro": dx_macro, "frac_inverted": frac_inverted,
                        "mass_frac_inverted": mass_frac_inverted,
                        "abs_v_over_dxmacro3_mean": float(onp.mean(v_all) / dx_macro ** 3),
                        "abs_v_over_dxmacro3_max": float(onp.max(v_all) / dx_macro ** 3)})
    with open(RESULTS_DIR / "tessellation_g1.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def build_quijote_true_field(res_analysis, force=False):
    """Reuses `quijote_realphase_wholebox_compare.build_quijote_true_field`'s own already-
    validated CIC reduction of the real N-body ground truth -- identical convention, cached
    separately under this investigation's own dir to avoid touching the shared cache."""
    out_path = CACHE_DIR / f"quijote_true_delta_deconv_res{res_analysis}.npy"
    if out_path.exists() and not force:
        return onp.load(out_path)
    from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched
    x_grid = load_final_positions()
    n_part = RES_PARTICLE ** 3
    pos = x_grid.reshape(-1, 3)
    delta = onp.asarray(scatter_batched(pos, n_part, res_analysis, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    return delta_deconv


def g2_run_level(res_pm, n_q, force=False):
    out_path = CACHE_DIR / f"tess_delta_respm{res_pm}_nq{n_q}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path), None

    t0 = time.time()
    x_grid_np = load_final_positions()
    x_grid = jnp.asarray(x_grid_np, dtype=jnp.float32)
    n_part = RES_PARTICLE ** 3
    # Matches `quijote_meshres_sweep_run.py`'s own convention EXACTLY (`<=`, not `>=`) -- batching
    # exists only to bound memory when the MESH is bigger than the particle grid; at res_pm<=
    # RES_PARTICLE, CIC itself runs unbatched, and forcing batching here anyway was a real,
    # found-and-fixed bug (TESSELATION_RESULTS.md has the full account -- it was silently adding
    # ~8x the scatter dispatch calls, and hence real overhead, at exactly res_pm=512, this
    # investigation's own decisive resolution).
    batch_size = max(1, n_part // 8) if res_pm > RES_PARTICLE else None

    delta, absv = tessellation_deposit(x_grid, BOXSIZE_SUPER, res_pm, n_q=n_q, dtype_num=32,
                                       batch_size=batch_size)
    delta_np = onp.asarray(delta)
    mass_total = float((delta_np.astype(onp.float64) + 1.0).sum())
    n_total_cells = res_pm ** 3
    print(f"  res_pm={res_pm}, n_q={n_q}: sum(1+delta)={mass_total:.3f} (expect {n_total_cells}), "
         f"rel_err={abs(mass_total-n_total_cells)/n_total_cells:.3e}, {time.time()-t0:.1f}s",
         flush=True)

    absv_np = onp.asarray(absv)
    stretched_frac = float(onp.mean(absv_np > 1.0))   # |V| > 1 mesh_part cell^3 in dx_part^3 units
    print(f"  mass fraction in tets with |V| > dx_part^3: {stretched_frac:.4e} "
         f"(mean|V|/dxpart^3={onp.mean(absv_np):.3f}, max={onp.max(absv_np):.3f})", flush=True)

    delta_deconv = deconvolve_full(delta_np.astype(onp.float64), BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    stats = {"stretched_frac": stretched_frac, "mean_absv": float(onp.mean(absv_np)),
            "max_absv": float(onp.max(absv_np)), "wall_time_s": time.time() - t0}
    with open(CACHE_DIR / f"tess_stats_respm{res_pm}_nq{n_q}.json", "w") as f:
        json.dump(stats, f, indent=2)
    return delta_deconv, stats


def g2_decisive_sweep(res_pm_levels=(256, 512, 768, 1024), n_q_levels=(1, 4, 8)):
    print("\n=== G2: tessellation density accuracy sweep (the decisive measurement) ===",
         flush=True)
    delta_truth_native = build_quijote_true_field(RES_PARTICLE)
    K_NYQ = onp.pi * RES_PARTICLE / BOXSIZE_SUPER
    summary = []
    for res_pm in res_pm_levels:
        for n_q in n_q_levels:
            delta, stats = g2_run_level(res_pm, n_q)
            # This project's own standing rule: never compare P(k) between fields of different
            # particle/mesh resolution on a shared analysis mesh. `fourier_downsample` only goes
            # coarser -- so when the tessellation deposit's own res_pm is FINER than the native
            # RES_PARTICLE=512 analysis grid (e.g. 1024, 768), downsample IT down to 512; when
            # res_pm is COARSER (e.g. 256), downsample the GROUND TRUTH down to res_pm instead and
            # compare there (there is no lossless way to "upsample" a coarser field's missing
            # high-k content). Either way, both sides of the comparison always share one
            # resolution -- exactly `quijote_meshres_sweep_run.py`'s own "match analysis mesh to
            # actual resolution" discipline, generalized to whichever side is finer.
            res_cmp = min(res_pm, RES_PARTICLE)
            n_bins = res_cmp // 2
            if res_pm > res_cmp:
                delta_cmp = fourier_downsample(delta.astype(onp.float64), res_cmp)
            else:
                delta_cmp = delta.astype(onp.float64)
            if RES_PARTICLE > res_cmp:
                delta_truth = fourier_downsample(delta_truth_native.astype(onp.float64), res_cmp)
            else:
                delta_truth = delta_truth_native.astype(onp.float64)
            k, Pa, Pb, r, n_modes = power_and_cross(delta_cmp,
                                                    delta_truth,
                                                    BOXSIZE_SUPER, n_bins=n_bins)
            ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
            row = {"res_pm": res_pm, "n_q": n_q}
            print(f"res_pm={res_pm}, n_q={n_q}:", flush=True)
            for kmax in (0.1, 0.3, 0.5, 1.0, K_NYQ):
                band = (n_modes > 0) & (k <= kmax)
                dev = onp.abs(ratio[band] - 1)
                i_worst = onp.nanargmax(dev)
                print(f"   k<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
                     f"max|P_ratio-1|={dev[i_worst]:.4f} at k={k[band][i_worst]:.4f}  "
                     f"max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)
                row[f"mean_P_ratio_k_le_{kmax}"] = float(onp.nanmean(ratio[band]))
                row[f"max_abs_P_ratio_minus1_k_le_{kmax}"] = float(dev[i_worst])
                row[f"max_1_minus_r_k_le_{kmax}"] = float(onp.nanmax(1 - r[band]))
            if stats is not None:
                row.update(stats)
            summary.append(row)

    with open(RESULTS_DIR / "tessellation_g2.json", "w") as f:
        json.dump({"summary": summary, "res_particle": RES_PARTICLE, "boxsize": BOXSIZE_SUPER,
                  "k_nyquist": float(K_NYQ)}, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "g1":
        g1_inverted_tet_fraction()
    elif len(sys.argv) > 1 and sys.argv[1] == "g2":
        res_pm = int(sys.argv[2])
        n_q = int(sys.argv[3])
        g2_run_level(res_pm, n_q, force="--force" in sys.argv[4:])
    else:
        print("usage: tessellation_phase0.py {g1 | g2 <res_pm> <n_q>}")
    print("DONE", flush=True)
