"""TESSELATION_RESULTS.md T10 follow-up -- the concrete window-function-correction fix the T10
section names as the natural next step, actually run end-to-end.

Mirrors `quijote_realphase_wholebox_compare.main()` exactly (same real-phase IC, same cosmology,
same N_P=16/CS/TAU schedule, same Quijote real-N-body ground truth, same whole-box/no-crop
discipline) -- the ONLY change is swapping `run_no_split_lowmem_fp32safe` for
`tessellation_dynamics.run_no_split_lowmem_fp32safe_tessellation` with
`window_correction=load_correction_profile()` applied to EVERY per-step density source (and the
one-time initial density), at the G2-recommended config (`res_pm=512`, `n_q=1`).

The window-ratio profile itself (`window_ratio_kprofile.json`) was measured once, dynamics-free,
from a clean early-time (a_ini) CIC-vs-tessellation deposit comparison -- see
`tessellation_window_correction.py`'s own docstring for the exact mechanism and why the ratio
cancels the shared CIC-formula deconvolution factor.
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS, TAU,
    Z_INIT, Z_FINAL, K_NYQ, build_realphase_ic, build_quijote_true_field,
)
from tessellation_dynamics import run_no_split_lowmem_fp32safe_tessellation
from tessellation_window_correction import load_correction_profile

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM_TESS = 512
N_Q = 1


def main():
    t0 = time.time()
    print(f"=== T10 window-correction test: res_pm={RES_PM_TESS}, n_q={N_Q}, "
         f"window_correction=ON ===", flush=True)

    q_grid, gp_grid = build_realphase_ic()
    n_part = RES_PARTICLE ** 3
    q_flat = q_grid.reshape(-1, 3)
    gp_flat = gp_grid.reshape(-1, 3)
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    q_j = jnp.asarray(q_flat, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_flat, dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid, q_flat, gp_flat

    k_arr, ratio_arr = load_correction_profile()
    print(f"... loaded window-correction profile: {len(k_arr)} k-points, "
         f"ratio range [{ratio_arr.min():.4f}, {ratio_arr.max():.4f}]", flush=True)

    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_tessellation(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_TESS, RES_PARTICLE, A_INI, A_END, N_P,
        n_q=N_Q, cs=CS, tau=TAU, dtype_num=32, check_momentum=True,
        batch_size=None,
        window_correction=(k_arr, ratio_arr))
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done (tessellation+window-correction) in {t_dyn:.1f}s, "
         f"pos.shape={pos.shape}, final a={out['a']:.4f}", flush=True)

    print("\n=== MASS AUDIT GATE ===", flush=True)
    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    delta_ours = onp.asarray(scatter_batched(pos, n_part, RES_PARTICLE, BOXSIZE_SUPER, 64, 2,
                                             batch_size=n_part // 4))
    mass_total = float((delta_ours + 1.0).sum())
    print(f"sum(1+delta) = {mass_total:.6f}  (expect exactly {n_part}), "
         f"rel_err={abs(mass_total-n_part)/n_part:.3e}", flush=True)

    delta_ours_deconv = deconvolve_full(delta_ours, BOXSIZE_SUPER, worder=2)
    del delta_ours, pos
    onp.save(CACHE_DIR / f"delta_dynamics_tess_windowcorr_respm{RES_PM_TESS}_nq{N_Q}.npy",
             delta_ours_deconv.astype(onp.float32))

    print(f"\n=== loading Quijote's OWN real N-body z=0 whole-box field ===", flush=True)
    delta_quijote = build_quijote_true_field()

    print("\n=== computing P(k), r(k) -- WHOLE BOX, no crop, matched phases, matched z, "
         "matched resolution, real N-body ground truth ===", flush=True)
    k, P_ours, P_quijote, r, n_modes = power_and_cross(delta_ours_deconv.astype(onp.float64),
                                                        delta_quijote.astype(onp.float64),
                                                        BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    valid = (n_modes > 0) & (k <= K_NYQ)
    ratio = onp.where(P_quijote > 0, P_ours / P_quijote, onp.nan)

    rows = []
    for i in range(len(k)):
        if not valid[i]:
            continue
        rows.append({"k": float(k[i]), "P_ratio": float(ratio[i]), "r": float(r[i]),
                    "n_modes": int(n_modes[i])})

    print(f"\n{'band':>10}  {'mean(P_ratio)':>14}  {'max|P_ratio-1|':>15}  {'max(1-r)':>10}",
         flush=True)
    summary = {}
    for kmax in (0.1, 0.3, 0.5, 1.0, K_NYQ):
        band = valid & (k <= kmax)
        if not onp.any(band):
            continue
        dev = onp.abs(ratio[band] - 1)
        i_worst = onp.nanargmax(dev)
        k_band = k[band]
        print(f"k<={kmax:8.4f}  {onp.nanmean(ratio[band]):14.4f}  {dev[i_worst]:15.4f}  "
             f"{onp.nanmax(1-r[band]):10.4e}", flush=True)
        summary[f"k_le_{kmax:.4f}"] = {
            "mean_P_ratio": float(onp.nanmean(ratio[band])),
            "max_abs_P_ratio_minus1": float(dev[i_worst]),
            "k_at_worst": float(k_band[i_worst]),
            "max_1_minus_r": float(onp.nanmax(1 - r[band])),
        }

    # Reference numbers, already established in TESSELATION_RESULTS.md T10:
    cic_baseline = {"k_le_0.1000": 0.0108, "k_le_0.3000": 0.0173, "k_le_0.5000": 0.0411,
                    "k_le_1.0000": 0.1324, "k_le_Nyq": 0.2973}
    tess_no_corr = {"k_le_0.1000": 0.0246, "k_le_0.3000": 0.1627, "k_le_0.5000": 0.2992,
                    "k_le_1.0000": 0.5206, "k_le_Nyq": 0.7066}
    print("\n=== comparison to prior results (max|P_ratio-1|) ===", flush=True)
    print(f"{'band':>12}  {'CIC-1024':>10}  {'TESS-noCorr':>12}  {'TESS+WinCorr':>13}",
         flush=True)
    keys = ["k_le_0.1000", "k_le_0.3000", "k_le_0.5000", "k_le_1.0000", "k_le_Nyq"]
    kmaxes = (0.1, 0.3, 0.5, 1.0, K_NYQ)
    for key, kmax in zip(keys, kmaxes):
        new_val = summary.get(f"k_le_{kmax:.4f}", {}).get("max_abs_P_ratio_minus1", float("nan"))
        print(f"{key:>12}  {cic_baseline[key]:10.4f}  {tess_no_corr[key]:12.4f}  {new_val:13.4f}",
             flush=True)

    with open(RESULTS_DIR / "tessellation_t10_windowcorr.json", "w") as f:
        json.dump({"rows": rows, "summary": summary, "res_pm_tess": RES_PM_TESS, "n_q": N_Q,
                  "res_particle": RES_PARTICLE, "boxsize": BOXSIZE_SUPER,
                  "k_nyquist": float(K_NYQ), "n_p": N_P, "wall_time_s": time.time() - t0,
                  "dynamics_time_s": t_dyn, "cic_baseline": cic_baseline,
                  "tess_no_corr": tess_no_corr}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k[valid], ratio[valid], "o-", ms=4, color="tab:purple",
               label="tessellation + window-correction")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title(f"P(k) ratio vs Quijote real N-body ground truth\n"
                f"tessellation res_pm={RES_PM_TESS}, n_q={N_Q}, window-corrected")
    ax.legend(fontsize=8)
    ax.set_ylim(0.0, 1.5)

    ax = axes[1]
    ax.semilogx(k[valid], r[valid], "o-", ms=4, color="tab:orange")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation r(k), tessellation+window-correction vs Quijote real N-body")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "tessellation_t10_windowcorr.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
