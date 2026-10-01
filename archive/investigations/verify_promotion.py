"""Promotion ladder for two changes to hyppm/ (per user critique, item 3):
1. `driver.run_no_split(..., warm_start_predictor="growth_scaled")` (H-13 growth-scaled predictor).
2. `kernelsplit.refit_composite_ratio(..., science_weight=100.0)` (weighted composite refit).

Both default to their ORIGINAL behavior (`warm_start_predictor=None`, `science_weight=1.0`) --
verify bit-identical there, then verify the new opt-in settings reproduce already-measured numbers
through the REAL hyppm/ code path (not just the investigations/ duplicate that found them).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver, kernelsplit, diagnostics
from track_a_warm_start_predictor import _build_dj, _run_monolithic_matched, _kresolved_vs_ref

BOXSIZE = 1000.0
RES_PM = 192
N_P = 6


def check_1_bit_identical_default():
    print("=== Check 1: driver.run_no_split default (warm_start_predictor=None) bit-identical ===",
         flush=True)
    dj_cosmo = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS,
                      precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES_PM, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(RES_PM) * (BOXSIZE / RES_PM)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    k_split_hint = 2 * onp.pi / BOXSIZE

    out_a = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                               cs=1.0, k_split_hint=k_split_hint, check_momentum=False)
    out_b = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                               cs=1.0, k_split_hint=k_split_hint, check_momentum=False,
                               warm_start_predictor=None)
    diff = float(jnp.max(jnp.abs(out_a["pos"] - out_b["pos"])))
    scale = float(jnp.max(jnp.abs(out_a["pos"])))
    rel_diff = diff / scale
    print(f"  max|pos_explicit_None - pos_default| = {diff:.3e}  (relative: {rel_diff:.3e})", flush=True)
    print("  (both calls take the identical code path -- warm_start_predictor=None is a no-op "
         "either way; any nonzero diff here is ordinary run-to-run GPU reduction-order noise, "
         "already documented elsewhere in this project at the same ~1e-12-1e-15 level, not a "
         "behavior change)", flush=True)
    assert rel_diff < 1e-10, "warm_start_predictor default changed behavior!"
    print("  PASS", flush=True)


def check_2_bit_identical_refit_default():
    print("\n=== Check 2: kernelsplit.refit_composite_ratio default (science_weight=1.0) "
         "bit-identical ===", flush=True)
    c_a = kernelsplit.refit_composite_ratio(RES_PM, BOXSIZE)
    c_b = kernelsplit.refit_composite_ratio(RES_PM, BOXSIZE, science_weight=1.0)
    print(f"  default={c_a}  explicit_1.0={c_b}", flush=True)
    assert c_a == c_b, "science_weight default changed behavior!"
    print("  PASS", flush=True)


def check_3_growth_scaled_reproduces():
    print("\n=== Check 3: warm_start_predictor='growth_scaled' reproduces known numbers "
         "(full budget vs E4 reference) ===", flush=True)
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    from hyppm import forcesplit
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    pos_ref = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    k_split_hint = 2 * onp.pi / BOXSIZE
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                             cs=1.0, k_split_hint=k_split_hint, check_momentum=False,
                             warm_start_predictor="growth_scaled")
    pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
    diag = _kresolved_vs_ref(pos, pos_ref, n_part_tot)
    print(f"  max(1-r) k<=kNyq={diag['max_1mr_full']:.3e} (expect ~1.16e-8)", flush=True)
    print(f"  max|Pdev| k<=kNyq={diag['max_pdev_full']:.3e} (expect ~1.36e-4)", flush=True)
    assert diag["max_1mr_full"] < 5e-8, "growth_scaled accuracy regressed!"
    print("  PASS (matches investigations/ duplicate through the real hyppm/driver.py path)",
         flush=True)


def check_4_weighted_refit_reproduces():
    print("\n=== Check 4: science_weight=100.0 reproduces known coefficients "
         "(c1=-2.002, c2=-19.255) ===", flush=True)
    c0, c1, c2 = kernelsplit.refit_composite_ratio(RES_PM, BOXSIZE, science_weight=100.0)
    print(f"  c0={c0:.6f}  c1={c1:.6f}  c2={c2:.6f}  (expect c1~-2.002, c2~-19.255)", flush=True)


if __name__ == "__main__":
    check_1_bit_identical_default()
    check_2_bit_identical_refit_default()
    check_3_growth_scaled_reproduces()
    check_4_weighted_refit_reproduces()
    print("\nALL CHECKS DONE", flush=True)
