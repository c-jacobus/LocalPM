"""Generalized version of `run_gpc_volume_v4.py` for an arbitrary (res, res_pm) config, used to
generate the multi-resolution P(k)/r(k) comparison the user asked for: for each resolution that
fits on a single 40GB A100 at BOXSIZE=1000 (1 Gpc/h) -- per `max_box_size_test.py`'s own findings
(mesh-only ceiling res_pm=512 at res=256; matched ceiling res=384) -- run `run_no_split_production`
against DISCO-DJ's own true spectral reference, save k-resolved r(k)/P_ratio(k), and measure a
clean cold/warm timing split (warm = pure execution, excludes the one-time jax.jit compile cost,
matching this session's own established convention). `driver.field_subcycle`'s own 1.83x speedup
(hoisted zero-mode projection + unroll=8, RESULTS.md "field_subcycle is now the pipeline's own
bottleneck") is now PROMOTED into `hyppm/driver.py` itself, so `run_no_split_production` (which
calls `driver.field_subcycle` directly, unmodified) picks it up automatically -- no code change
needed here to get the new, faster timing.

Per the user's own explicit follow-up request ("use identical initial conditions up to Nyquist"):
ICs now use `white_noise_space="fourier"`, `k_order_fourier="stable"`, `enforce_mode_stability=
True` -- DISCO-DJ's own built-in mechanism for cross-resolution-consistent Gaussian random fields
(verified directly before trusting it: `investigations/verify_mode_stable_ics.py`, Pearson
correlation 0.998 between the same low-k modes at two different resolutions, with every
individual mode's amplitude ratio landing on the SAME constant value, not noise -- confirms the
underlying phases/relative amplitudes genuinely match, not just the ordering). This REPLACES the
previous `white_noise_space="real", seed=SEED` convention (which gives INDEPENDENT realizations
at different resolutions, sharing only the seed value, not the actual field) -- a deliberate,
scoped change to ICs only, for this multiscale comparison specifically; every other gpc_volume_v*.
py script's own historical numbers are unaffected (not touched here).

Also saves a 2D log-density slice of our own final result on its own res_viz mesh (for the
resolution-comparison figure the user asked for) alongside the existing P(k)/r(k) diagnostics.

Usage: python3 run_gpc_volume_multiscale.py <res> <res_pm> <tag>
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, hyperbolic, diagnostics
from run_no_split_production import run_no_split_production

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RES = int(sys.argv[1])
RES_PM = int(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else f"res{RES}_respm{RES_PM}"

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CHUNK_DIVISOR = 128


def main():
    t0 = time.time()
    print(f"=== multiscale: res={RES}, res_pm={RES_PM} (tag={TAG}) ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="fourier", k_order_fourier="stable",
                     enforce_mode_stability=True, seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_np = onp.asarray(grad_phi_ini_mesh, dtype=onp.float64).reshape(-1, 3)
    grad_inv_mu2_np = onp.asarray(grad_inv_mu2_mesh, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    chunk_size = max(1, n_part_tot // CHUNK_DIVISOR)
    print(f"    ... {time.time()-t0:.1f}s, n_part_tot={n_part_tot}, chunk_size={chunk_size}")

    print("=== DISCO-DJ reference ===")
    t2 = time.time()
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False,
        chunk_size=chunk_size, adjoint_method=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"    ... {time.time()-t2:.1f}s")
    del X_final, P_final, dj
    gc.collect()
    jax.clear_caches()

    q = jnp.asarray(q_np, dtype=jnp.float64)
    grad_phi_ini = jnp.asarray(grad_phi_ini_np, dtype=jnp.float64)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_np, dtype=jnp.float64)

    print("=== run_no_split_production: COLD (compile+execute) ===")
    t1 = time.time()
    out_cold = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                       A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                       check_momentum=True, chunk_size=chunk_size)
    jax.block_until_ready(out_cold["pos"])
    t_cold = time.time() - t1
    print(f"    ... {t_cold:.2f}s")

    print("=== run_no_split_production: WARM (execute only, excludes compile) ===")
    t1 = time.time()
    out_warm = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                       A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True,
                                       check_momentum=False, chunk_size=chunk_size)
    jax.block_until_ready(out_warm["pos"])
    t_warm = time.time() - t1
    print(f"    ... {t_warm:.2f}s")

    pos_ours = onp.asarray(jnp.asarray(out_warm["pos"]).reshape(-1, 3))

    print("=== Depositing both onto an analysis mesh and computing k-resolved diagnostics ===")
    res_viz = min(RES, RES_PM)  # avoid over/under-resolving the comparison mesh
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part_tot, res_viz, BOXSIZE,
                                     dtype_num=64, worder=2, chunk_size=chunk_size))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, res_viz, BOXSIZE,
                                    dtype_num=64, worder=2, chunk_size=chunk_size))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    # 2D slice at the box's own physical mid-plane (boxsize/2 -- the SAME physical location for
    # every config, since boxsize=1000 throughout, even though res_viz/mid_index differ) for the
    # resolution-comparison figure. A thin slab (4 cells, same convention as every prior
    # gpc_volume_v*.py script), same thickness in CELLS (not physical units) at every resolution,
    # per the user's own "as a 2D field slice" request (comparing at each resolution's own native
    # slice granularity, not resampled to a common one).
    SLICE_THICKNESS_CELLS = 4
    mid = res_viz // 2
    lo, hi = mid - SLICE_THICKNESS_CELLS // 2, mid + SLICE_THICKNESS_CELLS // 2
    slice_ours = delta_ours[:, :, lo:hi].mean(axis=2)
    log_ours = onp.log10(1.0 + onp.maximum(slice_ours, -0.99))

    k_nyq_res_pm = float(onp.pi * RES_PM / BOXSIZE)
    onp.savez_compressed(
        OUT_DIR / f"multiscale_{TAG}.npz",
        k_r=k_r, r_k=r_k, n_modes_r=n_modes_r, k_t=k_t, t_k=t_k, n_modes_t=n_modes_t,
        res=RES, res_pm=RES_PM, res_viz=res_viz, boxsize=BOXSIZE,
        t_cold=t_cold, t_warm=t_warm, chunk_size=chunk_size, n_part_tot=n_part_tot,
        k_nyq_res_pm=k_nyq_res_pm, slice_ours=slice_ours, log_ours=log_ours,
        slice_mid_index=mid, slice_thickness_cells=SLICE_THICKNESS_CELLS,
    )

    summary = {"res": RES, "res_pm": RES_PM, "res_viz": res_viz, "boxsize": BOXSIZE,
              "n_part_tot": n_part_tot, "chunk_size": chunk_size,
              "t_cold_s": t_cold, "t_warm_s": t_warm, "k_nyq_res_pm": k_nyq_res_pm,
              "total_wall_s": time.time() - t0}
    for kt_label, kt in [("0.1", 0.1), ("k_Nyq/2", k_nyq_res_pm / 2)]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        summary[f"max_1-r_k<{kt_label}"] = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        summary[f"max_|Pratio-1|_k<{kt_label}"] = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
    with open(OUT_DIR / f"multiscale_{TAG}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
