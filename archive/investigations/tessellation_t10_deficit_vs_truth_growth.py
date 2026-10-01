"""Domain-expert critique, discriminator test: does T10's own science-band deficit against real
ground truth grow SMOOTHLY (tracking ln D, the growth-compounding signature), stay near zero then
turn up sharply (chaos), or sit at nearly full amplitude from the first checkpoint (aliasing/
structural)?

Quijote's own public snapshot set includes REAL N-body ground truth at z=3.0, 2.0, 1.0, 0.5, 0.0
(not just z=0) -- this lets the deficit-vs-epoch trend be measured against ACTUAL ground truth at
each checkpoint, not a linear-theory-rescaled proxy. The N_P=16 BullFrog schedule (uniform in D,
not in z) does not land exactly on these 5 redshifts; the nearest schedule step to each is used,
and the residual z-mismatch is reported explicitly (not hidden) at each checkpoint:

  target z=3.0 -> nearest schedule step  5 (a=0.253601, z=2.9432)
  target z=2.0 -> nearest schedule step  7 (a=0.355676, z=1.8115)
  target z=1.0 -> nearest schedule step 10 (a=0.521632, z=0.9171)
  target z=0.5 -> nearest schedule step 12 (a=0.648954, z=0.5409)
  target z=0.0 -> nearest schedule step 16 (a=1.000000, z=0.0000)   [T10's own already-known value]

Runs the ORIGINAL, uncorrected n_q=1 tessellation dynamics (the one that shows the deficit worth
explaining) ONCE, saving particle positions at each of the 5 checkpoint steps, then compares each
saved state against the REAL Quijote snapshot at that redshift (k-resolved P_ratio/r(k), same
methodology as every other comparison in this project).
"""
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from discodj import DiscoDJ

from hyppm import driver as hyppm_driver
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    kick_drift_batched, scatter_batched, deconvolve_full, power_and_cross,
)
from tessellation_deposit import tessellation_deposit
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, QUIJOTE_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")
RES_PM = RES_PARTICLE
N_Q = 1
DTYPE_NUM = 32

# (driver loop index n, 0-indexed -- state is saved AFTER completing iteration n, i.e. at
# all_a[n+1]) -> nominal target redshift, real Quijote snapshot file
CHECKPOINTS = [
    (4, 3.0, "disp_z3.0.npy"),
    (6, 2.0, "disp_z2.0.npy"),
    (9, 1.0, "disp_z1.0.npy"),
    (11, 0.5, "disp_z0.5.npy"),
    (15, 0.0, "disp_z0.0.npy"),
]


def build_quijote_true_field_at(disp_filename):
    z_tag = disp_filename.replace("disp_z", "").replace(".npy", "")
    out_path = WHOLEBOX_CACHE_DIR / f"quijote_true_delta_deconv_res{RES_PM}_z{z_tag}.npy"
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    disp = onp.load(QUIJOTE_DIR / disp_filename)
    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q)
    n_part = RES_PM ** 3
    pos_true = (q_grid.astype(onp.float64) + disp.astype(onp.float64)).reshape(-1, 3)
    del disp, q_grid
    delta = onp.asarray(scatter_batched(pos_true, n_part, RES_PM, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    del pos_true
    print(f"  GATE -- delta_bar (should be ~0) for {disp_filename}: {onp.mean(delta):.3e}",
         flush=True)
    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    return delta_deconv


def run_t10_with_checkpoints(cosmo, q, grad_phi_ini, tau):
    checkpoint_steps_all = [n for n, _, _ in CHECKPOINTS]
    cached_paths = [CACHE_DIR / f"t10_checkpoint_pos_n{n}.npy" for n in checkpoint_steps_all]
    if all(p.exists() for p in cached_paths):
        print("  [cache hit] all checkpoint positions already on disk, skipping dynamics",
             flush=True)
        schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
        saved = {n: onp.load(p) for n, p in zip(checkpoint_steps_all, cached_paths)}
        return saved, schedule

    dtype = jnp.float32
    dx = BOXSIZE_SUPER / RES_PM
    n_part_tot = q.shape[0]
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini
    gc.collect()

    x_grid0 = x.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
    delta0, _ = tessellation_deposit(x_grid0, BOXSIZE_SUPER, RES_PM, n_q=N_Q,
                                     dtype_num=DTYPE_NUM, batch_size=n_part_tot)
    phi = hyppm_driver.fft_poisson_solve(delta0, BOXSIZE_SUPER).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    checkpoint_steps = {n for n, _, _ in CHECKPOINTS}
    saved = {}
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x

        x_grid = x_mid.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
        delta_tess, _ = tessellation_deposit(x_grid, BOXSIZE_SUPER, RES_PM, n_q=N_Q,
                                             dtype_num=DTYPE_NUM, batch_size=n_part_tot)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_tess, dx, deta_n[n],
                                                    CS, tau, m_n[n])
        del delta_tess

        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        n_part_tot, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()

        if n in checkpoint_steps:
            saved[n] = onp.asarray(x)
            onp.save(CACHE_DIR / f"t10_checkpoint_pos_n{n}.npy", saved[n])
            print(f"  [checkpoint] saved state at driver step n={n} (a={float(schedule['all_a'][n+1]):.6f}, "
                 f"z={1.0/float(schedule['all_a'][n+1])-1:.4f})", flush=True)
        print(f"        [diag] step {n+1}/{N_P} done, m_n={m_n[n]}", flush=True)

    return saved, schedule


def analyze_vs_truth(pos, delta_truth, label):
    n_part = RES_PARTICLE ** 3
    delta = onp.asarray(scatter_batched(jnp.asarray(pos, dtype=jnp.float64), n_part, RES_PARTICLE,
                                        BOXSIZE_SUPER, 64, 2, n_part // 4))
    delta_dc = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    k, Pa, Pb, r, nm = power_and_cross(delta_dc.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    valid = nm > 0
    band = valid & (k <= 0.1)
    dev = onp.abs(ratio[band] - 1)
    mean_ratio = float(onp.nanmean(ratio[band]))
    max_dev = float(onp.nanmax(dev))
    max_1mr = float(onp.nanmax(1 - r[band]))
    print(f"  [{label}] k<=0.1: mean(P_ratio)={mean_ratio:.4f}, max|P_ratio-1|={max_dev:.4f}, "
         f"max(1-r)={max_1mr:.3e}", flush=True)
    return {"mean_Pratio": mean_ratio, "max|P_ratio-1|": max_dev, "max(1-r)": max_1mr,
           "k_full": k[valid], "P_ratio_full": ratio[valid], "r_full": r[valid]}


def main():
    t0 = time.time()
    print("=== T10 deficit vs schedule step, against REAL Quijote ground truth at 5 epochs ===\n",
         flush=True)

    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    grad_phi_ini = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    saved, schedule = run_t10_with_checkpoints(cosmo, q, grad_phi_ini, tau)

    D_ai = float(forcesplit.growth_D(cosmo, A_INI))

    print("\n--- Comparing each checkpoint against the REAL Quijote snapshot at that epoch ---",
         flush=True)
    results = []
    full_curves = []   # kept separate from the JSON-serializable summary rows
    for n, z_target, fname in CHECKPOINTS:
        a_actual = float(schedule["all_a"][n + 1])
        z_actual = 1.0 / a_actual - 1.0
        D_actual = float(forcesplit.growth_D(cosmo, a_actual))
        ln_D_ratio = float(onp.log(D_actual / D_ai))
        delta_truth = build_quijote_true_field_at(fname)
        cmp = analyze_vs_truth(saved[n], delta_truth,
                               f"n={n} (z_actual={z_actual:.4f}) vs truth z={z_target}")
        k_full, P_ratio_full, r_full = cmp.pop("k_full"), cmp.pop("P_ratio_full"), cmp.pop("r_full")
        full_curves.append({"z_target": z_target, "z_actual": z_actual, "k": k_full,
                           "P_ratio": P_ratio_full, "r": r_full})
        results.append({"driver_n": n, "z_target": z_target, "z_actual": z_actual,
                        "D_over_Dini": D_actual / D_ai, "ln_D_ratio": ln_D_ratio, **cmp})
        del delta_truth
        gc.collect()

    print("\n--- Summary: deficit vs schedule step ---", flush=True)
    for r in results:
        print(f"  n={r['driver_n']:2d}  z_actual={r['z_actual']:.4f}  z_target={r['z_target']:.1f}  "
             f"D/D_ini={r['D_over_Dini']:.3e}  ln(D/D_ini)={r['ln_D_ratio']:.3f}  "
             f"mean(P_ratio)={r['mean_Pratio']:.4f}  max|P_ratio-1|={r['max|P_ratio-1|']:.4f}  "
             f"max(1-r)={r['max(1-r)']:.3e}", flush=True)

    with open(RESULTS_DIR / "tessellation_t10_deficit_vs_truth_growth.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n--- Building the stacked-redshift spectral-ratio plot ---", flush=True)
    colors = cm.viridis(onp.linspace(0.0, 0.85, len(full_curves)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    ax = axes[0]
    for c, colr in zip(full_curves, colors):
        band = c["k"] <= 0.3
        ax.semilogx(c["k"][band], c["P_ratio"][band], "-", lw=1.8, color=colr,
                   label=f"z={c['z_target']:.1f} (actual z={c['z_actual']:.2f})")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio (tessellation n_q=1 / real Quijote truth)")
    ax.set_title("T10's own P(k) ratio vs real ground truth, stacked by epoch")
    ax.legend(fontsize=8, loc="best")
    ax.set_ylim(0.5, 1.5)

    ax = axes[1]
    for c, colr in zip(full_curves, colors):
        band = c["k"] <= 0.3
        ax.semilogx(c["k"][band], c["r"][band], "-", lw=1.8, color=colr,
                   label=f"z={c['z_target']:.1f}")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation r(k) vs real ground truth, stacked by epoch")
    ax.legend(fontsize=8, loc="best")
    ax.set_ylim(0.95, 1.005)

    outpath = RESULTS_DIR / "tessellation_t10_deficit_vs_truth_growth.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
