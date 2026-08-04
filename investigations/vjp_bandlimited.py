"""VJP exterior-gradient test with a BAND-LIMITED observable (RESULTS.md, twenty-first session),
per the user's critique: 0.5*sum(delta_core**2) weights every scale equally, including chaotic
small scales that no real field-level-inference likelihood includes (BORG-class analyses use
smoothed/band-limited likelihoods precisely because the small-scale field isn't deterministically
predictable). This is the actual quantity real HMC would backpropagate: L = 0.5 * sum_{k<0.1}
|delta_k|^2. Removes the chaos from the observable side rather than post-hoc from the gradient.
Same validated checkpointed harness as the rest of task 4/5 -- only the loss function changes.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_monolithic import run_no_split_checkpointed
from checkpointed_buffered_subbox import run_open_buffered_subbox_checkpointed
from kband_gradient_diagnostics import kbinned_vector_diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0
K_SCIENCE_MAX = 0.1


def make_k_mask(boxsize, res, k_max):
    kfreq = onp.fft.fftfreq(res, d=boxsize / res) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    return jnp.asarray((k_mag < k_max).astype(onp.float64))


def scalar_mono_bandlimited(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_full, k_mask):
    out = run_no_split_checkpointed(cosmo, q_full, grad_phi_ini_full, grad_inv_mu2_full,
                                    bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P,
                                    cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE]
    fcore = jnp.fft.fftn(core)
    return 0.5 * jnp.sum(jnp.abs(fcore * k_mask) ** 2)


def scalar_tiled_bandlimited(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, lo_cb, hi_cb, buf_cells, k_mask):
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_checkpointed(
        cosmo, q_grid, grad_phi_ini_full, grad_inv_mu2_full, lo_cb, hi_cb, use_checkpoint=True)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
    fcore = jnp.fft.fftn(core)
    return 0.5 * jnp.sum(jnp.abs(fcore * k_mask) ** 2)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    k_mask = make_k_mask(bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX)
    print(f"k_mask: {int(onp.asarray(k_mask).sum())} modes < k={K_SCIENCE_MAX} "
          f"(of {bwt.RES_SUB_CORE**3} total)")

    ext_mask = onp.ones((bwt.RES_SUPER,) * 3, dtype=bool)
    ext_mask[lo_cb:hi_cb, lo_cb:hi_cb, lo_cb:hi_cb] = False
    int_mask = ~ext_mask

    q_full = q_grid.reshape(-1, 3)
    print("=== tiled grad, band-limited observable (checkpointed) ===")
    grad_tiled_phi, _ = jax.grad(scalar_tiled_bandlimited, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_cb, hi_cb, buf_cells, k_mask)
    grad_tiled_phi = onp.asarray(grad_tiled_phi)

    print("=== monolithic grad, band-limited observable (checkpointed) ===")
    grad_mono_phi, _ = jax.grad(scalar_mono_bandlimited, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full, k_mask)
    grad_mono_phi = onp.asarray(grad_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

    ext_mono = grad_mono_phi[ext_mask]; ext_tiled = grad_tiled_phi[ext_mask]
    corr_ext = float(onp.corrcoef(ext_mono.ravel(), ext_tiled.ravel())[0, 1])
    std_ratio_ext = float(ext_tiled.std() / (ext_mono.std() + 1e-300))
    rel_rms_ext = float(onp.linalg.norm(ext_tiled - ext_mono) / (onp.linalg.norm(ext_mono) + 1e-300))

    int_mono = grad_mono_phi[int_mask]; int_tiled = grad_tiled_phi[int_mask]
    corr_int = float(onp.corrcoef(int_mono.ravel(), int_tiled.ravel())[0, 1])

    norm_mono_ext = float(onp.linalg.norm(grad_mono_phi[ext_mask]))
    norm_mono_int = float(onp.linalg.norm(grad_mono_phi[int_mask]))

    print(f"\nEXTERIOR (band-limited observable): corr={corr_ext:.4f}  rel_rms={rel_rms_ext:.4f}  "
          f"std_ratio={std_ratio_ext:.4f}")
    print(f"INTERIOR (sanity check): corr={corr_int:.4f}")
    print(f"||grad_mono_ext||/||grad_mono_int|| = {norm_mono_ext/norm_mono_int:.4f}")
    print(f"\n(comparison: real-space-observable result was exterior corr=0.7958, std_ratio=1.23)")

    rows_full = kbinned_vector_diagnostics(grad_tiled_phi, grad_mono_phi, bwt.BOXSIZE_SUPER,
                                           bwt.RES_SUPER, K_SCIENCE_MAX)
    print(f"\nk-resolved r(k), FULL (unmasked) gradient field, band-limited observable, k<{K_SCIENCE_MAX}:")
    for r in rows_full:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:4d})  r={r['r']:.4f}  amp_ratio={r['amp_ratio']:.4f}")

    with open(RESULTS_DIR / "vjp_bandlimited.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "k_science_max": K_SCIENCE_MAX,
                              "observable": "0.5*sum_{k<0.1}|delta_k|^2"},
                  "exterior": {"corr": corr_ext, "rel_rms": rel_rms_ext, "std_ratio": std_ratio_ext},
                  "interior": {"corr": corr_int},
                  "norm_ratio_mono_ext_over_int": norm_mono_ext / norm_mono_int,
                  "rows_full_unmasked": rows_full}, f, indent=2)


if __name__ == "__main__":
    main()
