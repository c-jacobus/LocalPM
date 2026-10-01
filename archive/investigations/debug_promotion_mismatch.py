import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver, forcesplit
from track_a_warm_start_predictor import (
    _build_dj, A_INI, A_END, N_P, BOXSIZE, RES_PM, CS, K_F, _run_truncated,
)


def main():
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)

    k_split_hint = 2 * onp.pi / BOXSIZE

    print("=== base case (no predictor), _run_truncated vs driver.run_no_split ===", flush=True)
    pos_a, _, _ = _run_truncated(cosmo, q, grad_phi_ini, grad_inv_mu2, 1.0, False)
    out_b = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                               N_P, cs=CS, k_split_hint=k_split_hint, check_momentum=False,
                               warm_start_predictor=None)
    pos_b = onp.asarray(jnp.asarray(out_b["pos"]).reshape(-1, 3))
    diff = onp.max(onp.abs(pos_a - pos_b))
    print(f"  max abs diff = {diff:.3e}  (relative: {diff/onp.max(onp.abs(pos_a)):.3e})", flush=True)

    print("\n=== growth-scaled, _run_truncated vs driver.run_no_split ===", flush=True)
    pos_c, _, _ = _run_truncated(cosmo, q, grad_phi_ini, grad_inv_mu2, 1.0, True)
    out_d = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                               N_P, cs=CS, k_split_hint=k_split_hint, check_momentum=False,
                               warm_start_predictor="growth_scaled")
    pos_d = onp.asarray(jnp.asarray(out_d["pos"]).reshape(-1, 3))
    diff2 = onp.max(onp.abs(pos_c - pos_d))
    print(f"  max abs diff = {diff2:.3e}  (relative: {diff2/onp.max(onp.abs(pos_c)):.3e})", flush=True)


if __name__ == "__main__":
    main()
