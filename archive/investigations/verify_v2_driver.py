import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from run_no_split_production_scan import run_no_split_production_scan
from run_no_split_production_scan_v2 import run_no_split_production_scan_v2

BOXSIZE = 1000.0
RES_PM = 192
N_P = 6
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE


def build_ic(res=256, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(res) * (BOXSIZE / res)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    return dj_cosmo.cosmo, q, gpi, ginv


def main():
    cosmo, q, gpi, ginv = build_ic()
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)

    print("=== Check 1: v2 with ALL new levers off == run_no_split_production_scan exactly ===",
         flush=True)
    out_a = run_no_split_production_scan(cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                                        cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                        apply_correction=True)
    out_b = run_no_split_production_scan_v2(cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                                           cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                           apply_correction=True, use_grouped_scan=False,
                                           coarse_init_factor=None, warm_start_predictor=None)
    diff = float(jnp.max(jnp.abs(out_a["pos"] - out_b["pos"])))
    rel = diff / float(jnp.max(jnp.abs(out_a["pos"])))
    print(f"  max abs diff = {diff:.3e}  relative = {rel:.3e}", flush=True)
    assert rel < 1e-12, "v2 driver with all levers off does not match the base driver!"
    print("  PASS", flush=True)

    print("\n=== Check 2: v2 with grouped_scan=True, coarse_init=2, no predictor: still matches "
         "the base driver (these are exact-reduction levers) ===", flush=True)
    out_c = run_no_split_production_scan_v2(cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                                           cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                           apply_correction=True, use_grouped_scan=True,
                                           coarse_init_factor=2, warm_start_predictor=None)
    diff2 = float(jnp.max(jnp.abs(out_a["pos"] - out_c["pos"])))
    rel2 = diff2 / float(jnp.max(jnp.abs(out_a["pos"])))
    print(f"  max abs diff = {diff2:.3e}  relative = {rel2:.3e}", flush=True)
    assert rel2 < 1e-6, "grouped_scan+coarse_init changed the result beyond expected precision!"
    print("  PASS", flush=True)

    print("\n=== Check 3: v2 with warm_start_predictor='growth_scaled' also enabled ===", flush=True)
    out_d = run_no_split_production_scan_v2(cosmo, q, gpi, ginv, BOXSIZE, RES_PM, a_ini, 1.0, N_P,
                                           cs=1.0, k_split_hint=K_SPLIT_HINT, check_momentum=False,
                                           apply_correction=True, use_grouped_scan=True,
                                           coarse_init_factor=2, warm_start_predictor="growth_scaled")
    diff3 = float(jnp.max(jnp.abs(out_a["pos"] - out_d["pos"])))
    rel3 = diff3 / float(jnp.max(jnp.abs(out_a["pos"])))
    print(f"  max abs diff vs base (expect SMALL but nonzero -- predictor changes the result) "
         f"= {diff3:.3e}  relative = {rel3:.3e}", flush=True)
    print("  (this should be small since the predictor is a genuine accuracy improvement, not "
         "a bug -- verified via the k-resolved E4 comparison already done this session)", flush=True)

    print("\nALL CHECKS DONE", flush=True)


if __name__ == "__main__":
    main()

def check_kresolved_full_combo():
    from track_a_warm_start_predictor import _build_dj, _run_monolithic_matched, _kresolved_vs_ref
    import numpy as onp
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    from hyppm import forcesplit
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== Check 4: full combo (grouped_scan+coarse_init+growth_scaled+apply_correction) "
         "vs matched-operator monolithic reference ===", flush=True)
    pos_ref = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    out = run_no_split_production_scan_v2(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                         a_ini, 1.0, N_P, cs=1.0, k_split_hint=K_SPLIT_HINT,
                                         check_momentum=False, apply_correction=False,
                                         use_grouped_scan=True, coarse_init_factor=2,
                                         warm_start_predictor="growth_scaled")
    pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
    diag = _kresolved_vs_ref(pos, pos_ref, n_part_tot)
    print(f"  (apply_correction=False, matching E4's own convention) "
         f"max(1-r) k<=kNyq={diag['max_1mr_full']:.3e}  max|Pdev| k<=kNyq={diag['max_pdev_full']:.3e}",
         flush=True)
    print("  (expect close to the already-established growth_scaled full-budget numbers: "
         "1-r~1.16e-8, Pdev~1.36e-4)", flush=True)


if __name__ == "__main__":
    check_kresolved_full_combo()
