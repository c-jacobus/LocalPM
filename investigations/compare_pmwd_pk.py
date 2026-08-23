"""Accuracy cross-check: pmwd's own P(k) vs our DISCO-DJ monolithic reference's P(k), same box
(1 Gpc/h), same particle count (512^3), same z=0, DIFFERENT seeds/ICs (pmwd: seed=42, Planck18;
ours: SEED=0/1, buffer_width_test.COSMO_KWARGS) -- so this is a P(k) SHAPE/AMPLITUDE comparison,
NOT a phase-matched r(k) comparison (which would need matched initial conditions between two
independently-developed codes, not attempted here). Still a real, standard cosmological check:
two different realizations of the same statistics should have closely matching P(k) shapes, with
differences at the sample-variance level (largest at low k, converging at high k).
"""
import os
from pathlib import Path

import numpy as onp
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyppm import diagnostics
from discodj.core.scatter_and_gather import scatter

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "multichunk_ic_cache"
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 512
BOXSIZE = 1000.0
PMWD_POS_PATH = os.environ.get("PMWD_POS_PATH",
                               "/pscratch/sd/c/cjacobus/pmwd/pmwd_1gpc_512_z0_00_56366163.npy")


def main():
    delta_mono = onp.load(CACHE_DIR / "mono_512_seed1.npy")
    k_ours, p_ours, n_ours = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE)

    pos_pmwd = onp.load(PMWD_POS_PATH).reshape(-1, 3).astype(onp.float64)
    n_part = pos_pmwd.shape[0]
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_pmwd = onp.asarray(scatter(mesh0, jnp.asarray(pos_pmwd), n_part, RES, BOXSIZE,
                                     dtype_num=64, worder=2, chunk_size=RES**3 // 32))
    k_pmwd, p_pmwd, n_pmwd = diagnostics.power_spectrum(jnp.asarray(delta_pmwd), BOXSIZE)

    k_ours, p_ours, n_ours = onp.asarray(k_ours), onp.asarray(p_ours), onp.asarray(n_ours)
    k_pmwd, p_pmwd, n_pmwd = onp.asarray(k_pmwd), onp.asarray(p_pmwd), onp.asarray(n_pmwd)

    print(f"{'k':>10} {'P_ours':>14} {'P_pmwd':>14} {'ratio':>8} {'n_ours':>8} {'n_pmwd':>8}")
    valid = (n_ours > 0) & (n_pmwd > 0)
    for i in range(len(k_ours)):
        if not valid[i] or k_ours[i] > 0.5:
            continue
        ratio = p_pmwd[i] / p_ours[i] if p_ours[i] > 0 else float("nan")
        print(f"{k_ours[i]:>10.4f} {p_ours[i]:>14.4e} {p_pmwd[i]:>14.4e} {ratio:>8.3f} "
             f"{n_ours[i]:>8} {n_pmwd[i]:>8}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    ax[0].loglog(k_ours[valid], p_ours[valid], label="ours (HYP-PM run_no_split vs DISCO-DJ mono ref)")
    ax[0].loglog(k_pmwd[valid], p_pmwd[valid], label="pmwd", ls="--")
    ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("P(k) [(Mpc/h)^3]")
    ax[0].set_title("P(k) shape comparison, z=0, 1 Gpc/h, 512^3\n(different seeds -- shape/amplitude check, not r(k))")
    ax[0].legend(fontsize=8)

    ratio_arr = onp.where(p_ours > 0, p_pmwd / p_ours, onp.nan)
    ax[1].semilogx(k_ours[valid], ratio_arr[valid])
    ax[1].axhline(1.0, color="gray", ls="--", lw=1)
    ax[1].axvline(0.1, color="gray", ls=":", lw=1, label="k=0.1 science band")
    ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel("P_pmwd / P_ours")
    ax[1].set_title("Ratio (expect ~1 +/- sample variance, worse at low k)")
    ax[1].legend(fontsize=8)

    outpath = RESULTS_DIR / os.environ.get("PMWD_PLOT_NAME", "pmwd_vs_ours_pk_comparison.png")
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}")


if __name__ == "__main__":
    main()
