"""Bisection test for the v2 memory regression (Turn 3 item 4, "bisect by removing code, not by
setting parameters to zero"). `run_no_split_production_scan_v3.py` is an EXACT copy of v2 except
for the masking-mechanism convention (swapped from a traced-scalar-m + jnp.arange(max_m) + index
compare, to a precomputed 2D boolean `active_mask` array scanned directly -- the convention already
proven to work at res_pm=768/512-matched scale via `run_no_split_scan_coarseinit.py`).

Two checks:
1. Correctness at small scale (RES_PM=192, mirrors `verify_v2_driver.py`'s own Check 1/2): does v3
   with every extra lever off/at its exact-reduction default reproduce the base driver's own output?
2. THE bisection itself: does v3, with grouped_scan=True + coarse_init_factor=2 (v2's own exact
   config that OOM'd at scale even with apply_correction=False, warm_start_predictor=None), now
   run successfully at the SAME failing scale (res_pm=768, RES_PARTICLE=256 mesh-only, matching
   `abacus_res768_compare.py`'s own config exactly)? If yes, the masking-mechanism convention was
   the root cause, not grouping or apply_correction/predictor. Run with
   XLA_PYTHON_CLIENT_ALLOCATOR=platform for a genuine runtime-failure signal, not just compile-time
   memory_analysis() (which the user's critique flagged as having already missed a real allocation
   before, in the cuFFT scratch-buffer case).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from run_no_split_production_scan import run_no_split_production_scan
from run_no_split_production_scan_v3 import run_no_split_production_scan_v3

BOXSIZE = 1000.0
RES_PM_SMALL = 192
N_P = 6
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE


def build_ic_small(res=256, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(res) * (BOXSIZE / res)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    return dj_cosmo.cosmo, q, gpi, ginv


def check1_correctness():
    print("=== Check 1: v3 with ALL new levers off == base driver exactly ===", flush=True)
    cosmo, q, gpi, ginv = build_ic_small()
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)

    out_a = run_no_split_production_scan(cosmo, q, gpi, ginv, BOXSIZE, RES_PM_SMALL, a_ini, 1.0, N_P,
                                        cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                        apply_correction=True)
    out_v3 = run_no_split_production_scan_v3(cosmo, q, gpi, ginv, BOXSIZE, RES_PM_SMALL, a_ini, 1.0, N_P,
                                            cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                            apply_correction=True, use_grouped_scan=False,
                                            coarse_init_factor=None, warm_start_predictor=None)
    diff = float(jnp.max(jnp.abs(out_a["pos"] - out_v3["pos"])))
    rel = diff / float(jnp.max(jnp.abs(out_a["pos"])))
    print(f"  max abs diff = {diff:.3e}  relative = {rel:.3e}", flush=True)
    assert rel < 1e-12, "v3 driver with all levers off does not match the base driver!"
    print("  PASS", flush=True)

    print("\n=== Check 2: v3 with grouped_scan=True, coarse_init=2 -- still matches base driver "
         "(exact-reduction levers) ===", flush=True)
    out_c = run_no_split_production_scan_v3(cosmo, q, gpi, ginv, BOXSIZE, RES_PM_SMALL, a_ini, 1.0, N_P,
                                           cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                           apply_correction=True, use_grouped_scan=True,
                                           coarse_init_factor=2, warm_start_predictor=None)
    diff2 = float(jnp.max(jnp.abs(out_a["pos"] - out_c["pos"])))
    rel2 = diff2 / float(jnp.max(jnp.abs(out_a["pos"])))
    print(f"  max abs diff = {diff2:.3e}  relative = {rel2:.3e}", flush=True)
    assert rel2 < 1e-6, "grouped_scan+coarse_init changed the result beyond expected precision!"
    print("  PASS", flush=True)


def check2_scale_bisection():
    print("\n=== Check 2 (the bisection): v3 at the EXACT config/scale that OOM'd for v2 "
         "(res_pm=768, RES_PARTICLE=256 mesh-only, grouped_scan=True, coarse_init_factor=2, "
         "apply_correction=False, warm_start_predictor=None) ===", flush=True)
    from abacus_forward_model_compare import COSMO_KWARGS, ZD_SEED, Z_FINAL, A_END, build_delta_ini
    from abacus_forward_model_compare import BOXSIZE as BOXSIZE_ABACUS
    from hyppm import hyperbolic

    RES_PARTICLE = 256
    RES_PM = 768
    Z_INIT = 99.0
    CS = 1.0
    A_INI = 1.0 / (1.0 + Z_INIT)

    t0 = time.time()
    dj, delta_ini = build_delta_ini(RES_PARTICLE, BOXSIZE_ABACUS, ZD_SEED)
    print(f"delta_ini built, {time.time() - t0:.1f}s", flush=True)
    try:
        psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE_ABACUS, aliased=False)
        psi_1.block_until_ready()
    except Exception as e:
        print(f"  dealiased failed ({type(e).__name__}), falling back to aliased=True", flush=True)
        psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE_ABACUS, aliased=True)

    q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
    grad_phi_ini = psi_1.reshape(-1, 3)
    grad_inv_mu2 = psi_2_ex.reshape(-1, 3)
    k_f = 2 * onp.pi / BOXSIZE_ABACUS
    tau = float(hyperbolic.critical_damping(CS, k_f))

    print(f"running run_no_split_production_scan_v3 at res_pm={RES_PM}, "
         f"n_part_tot={q.shape[0]}, use_grouped_scan=True...", flush=True)
    try:
        result = run_no_split_production_scan_v3(
            dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE_ABACUS, RES_PM, A_INI, A_END, N_P,
            cs=CS, tau=tau, check_momentum=False, apply_correction=False,
            use_grouped_scan=True, coarse_init_factor=2, warm_start_predictor=None)
        result["pos"].block_until_ready()
        print(f"SUCCESS (grouped) -- v3 ran to completion at res_pm={RES_PM}, "
             f"{time.time() - t0:.1f}s total", flush=True)
        print("This confirms the masking-mechanism convention was the root cause of v2's memory "
             "regression, not grouping or apply_correction/predictor.", flush=True)
        return
    except Exception as e:
        print(f"FAILED (grouped): {type(e).__name__}", flush=True)

    print(f"\nrunning run_no_split_production_scan_v3 at res_pm={RES_PM}, "
         f"n_part_tot={q.shape[0]}, use_grouped_scan=False (bisecting the grouping structure "
         f"itself, matching run_no_split_scan_coarseinit's own single-scan structure exactly)...",
         flush=True)
    t1 = time.time()
    result = run_no_split_production_scan_v3(
        dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE_ABACUS, RES_PM, A_INI, A_END, N_P,
        cs=CS, tau=tau, check_momentum=False, apply_correction=False,
        use_grouped_scan=False, coarse_init_factor=2, warm_start_predictor=None)
    result["pos"].block_until_ready()
    print(f"SUCCESS (single-scan, use_grouped_scan=False) -- v3 ran to completion at "
         f"res_pm={RES_PM}, {time.time() - t1:.1f}s (this stage), {time.time() - t0:.1f}s total",
         flush=True)
    print("This confirms use_grouped_scan's own two-scan structure (not the masking convention) "
         "was the root cause of v2's memory regression.", flush=True)


if __name__ == "__main__":
    check1_correctness()
    check2_scale_bisection()
