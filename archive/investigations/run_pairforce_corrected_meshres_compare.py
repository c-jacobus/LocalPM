"""Applies the pair-force-retargeted composite-ratio correction (`pm_pair_force_fit_composite_
ratio.py`'s own fit) at production resolutions (res_pm=768, 1024), real Quijote whole-box
dynamics, and compares k-resolved P(k) ratio / r(k) against real ground truth -- both WITH the
correction and against the already-cached UNCORRECTED baseline (`quijote_meshres_sweep`'s own
`delta_meshres{res_pm}.npy`, reused directly rather than rerun) for a direct before/after read.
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

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched,
)
from run_no_split_pairforce_corrected import run_no_split_lowmem_fp32safe_corrected
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, build_quijote_true_field,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MESHRES_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
PAIRFORCE_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")
OUT_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pairforce_corrected_meshres")
OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_fit(res_pm):
    with open(PAIRFORCE_CACHE_DIR / f"pm_pair_force_fit_composite_ratio_respm{res_pm}.json") as f:
        d = json.load(f)
    return d["c1"], d["c2"]


def run_corrected(res_pm, c1, c2, force=False):
    out_path = OUT_CACHE_DIR / f"delta_pairforce_corrected_respm{res_pm}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm <= RES_PARTICLE else max(1, n_part // 8)

    print(f"\n=== pair-force-corrected dynamics: res_pm={res_pm}, c1={c1:.6e}, c2={c2:.6e} ===",
         flush=True)
    out = run_no_split_lowmem_fp32safe_corrected(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm,
                                                 A_INI, A_END, N_P, c1, c2, cs=CS, tau=tau,
                                                 dtype_num=32, check_momentum=True,
                                                 batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s", flush=True)

    delta = onp.asarray(scatter_batched(pos, n_part, RES_PARTICLE, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_dc = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_dc.astype(onp.float32))
    print(f"Saved {out_path}, total {time.time()-t0:.1f}s", flush=True)
    return delta_dc


def compare_vs_truth(delta, delta_truth, label):
    k, Pa, Pb, r, nm = power_and_cross(delta.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    valid = nm > 0
    for kmax in (0.1, 0.5, 1.0):
        band = valid & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.4f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)
    return k[valid], ratio[valid], r[valid]


def main():
    t0 = time.time()
    delta_truth = build_quijote_true_field()

    results = {}
    for res_pm in (768, 1024):
        c1, c2 = load_fit(res_pm)
        delta_uncorrected = onp.load(MESHRES_CACHE_DIR / f"delta_meshres{res_pm}.npy")
        delta_corrected = run_corrected(res_pm, c1, c2)

        print(f"\n--- res_pm={res_pm} ---", flush=True)
        k_u, ratio_u, r_u = compare_vs_truth(delta_uncorrected, delta_truth,
                                             f"res_pm={res_pm} UNCORRECTED")
        k_c, ratio_c, r_c = compare_vs_truth(delta_corrected, delta_truth,
                                             f"res_pm={res_pm} pair-force CORRECTED")
        results[res_pm] = {"k_u": k_u, "ratio_u": ratio_u, "r_u": r_u,
                          "k_c": k_c, "ratio_c": ratio_c, "r_c": r_c, "c1": c1, "c2": c2}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for col, res_pm in enumerate((768, 1024)):
        res = results[res_pm]
        ax = axes[0, col]
        ax.semilogx(res["k_u"], res["ratio_u"], "-", lw=1.5, color="tab:red",
                   label="uncorrected")
        ax.semilogx(res["k_c"], res["ratio_c"], "-", lw=1.5, color="tab:blue",
                   label="pair-force corrected")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio (ours / real Quijote truth)")
        ax.set_title(f"res_pm={res_pm}: P(k) ratio vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.5, 1.5)

        ax = axes[1, col]
        ax.semilogx(res["k_u"], res["r_u"], "-", lw=1.5, color="tab:red", label="uncorrected")
        ax.semilogx(res["k_c"], res["r_c"], "-", lw=1.5, color="tab:blue",
                   label="pair-force corrected")
        ax.axhline(1.0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="gray", ls=":", lw=1)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
        ax.set_title(f"res_pm={res_pm}: phase correlation vs real ground truth")
        ax.legend(fontsize=8)
        ax.set_ylim(0.9, 1.02)

    outpath = RESULTS_DIR / "pairforce_corrected_meshres_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)

    summary = {res_pm: {"c1": results[res_pm]["c1"], "c2": results[res_pm]["c2"]}
              for res_pm in results}
    with open(RESULTS_DIR / "pairforce_corrected_meshres_compare.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
