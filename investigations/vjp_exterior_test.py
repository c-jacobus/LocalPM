"""VJP version of the exterior-sensitivity/FLI test (RESULTS.md, twenty-first session, task 4).
jax.jvp turned out to be unavailable: DISCO-DJ's `scatter` (CIC deposit) is implemented with
`custom_vjp`, which explicitly supports only reverse-mode AD ("TypeError: can't apply forward-mode
autodiff (jvp) to a custom_vjp function"). This is arguably the MORE relevant tool anyway: real
field-level inference (HMC/NUTS on the initial density field) computes exactly a VJP each step --
the gradient of a likelihood built from the core observable, backpropagated through the forward
model to every IC pixel, including exterior ones. This test asks precisely that question: does
d(observable(delta_core))/d(grad_phi_ini(x)) for x OUTSIDE core+buffer match between the tiled
(2LPT-ghost) scheme and the true monolithic reference? If not, an FLI sampler using the tiled
forward model would receive systematically wrong gradient steps for the exterior IC parameters,
regardless of how well the tiled scheme's FORWARD field matches (already shown to ~0.1% in the
science band at b=100).

Observable: scalar_functional(delta_core) = 0.5 * sum(delta_core**2) (a chi^2-like functional,
non-degenerate, no special structure to exploit -- a stand-in for "some likelihood built from the
core density"). Compares the resulting exterior-region gradient field via real-space Pearson
correlation (not k-binned -- the gradient field is a well-defined derivative, not the chaotic raw
forward field that motivated k-band diagnostics elsewhere in this investigation; masking a region
before an FFT introduces spectral leakage that would complicate a k-space read, so a direct
real-space correlation over the (large) exterior region is the simpler, defensible choice here).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0


def scalar_mono(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_full):
    out = bwt.driver.run_no_split(cosmo, q_full, grad_phi_ini_full, grad_inv_mu2_full,
                                  bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P,
                                  cs=bwt.CS, tau=bwt.TAU, check_momentum=False)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE]
    return 0.5 * jnp.sum(core ** 2)


def scalar_tiled(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, lo_cb, hi_cb, buf_cells):
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_full, grad_inv_mu2_full, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
    return 0.5 * jnp.sum(core ** 2)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    ext_mask = onp.ones((bwt.RES_SUPER,) * 3, dtype=bool)
    ext_mask[lo_cb:hi_cb, lo_cb:hi_cb, lo_cb:hi_cb] = False
    n_ext = int(ext_mask.sum())
    print(f"exterior region: {n_ext} cells ({n_ext/bwt.RES_SUPER**3*100:.1f}% of volume)")

    print("=== tiled grad ===")
    t0 = time.time()
    q_full = q_grid.reshape(-1, 3)
    grad_tiled_phi, grad_tiled_mu2 = jax.grad(scalar_tiled, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_cb, hi_cb, buf_cells)
    grad_tiled_phi = onp.asarray(grad_tiled_phi)
    print(f"tiled grad done in {time.time()-t0:.1f}s: std={grad_tiled_phi.std():.6e} "
          f"max|.|={onp.max(onp.abs(grad_tiled_phi)):.6e}")

    print("=== monolithic grad ===")
    t0 = time.time()
    grad_mono_phi, grad_mono_mu2 = jax.grad(scalar_mono, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full)
    grad_mono_phi = onp.asarray(grad_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    print(f"mono grad done in {time.time()-t0:.1f}s: std={grad_mono_phi.std():.6e} "
          f"max|.|={onp.max(onp.abs(grad_mono_phi)):.6e}")

    # exterior-only comparison (the untested-until-now region)
    ext_mono = grad_mono_phi[ext_mask]
    ext_tiled = grad_tiled_phi[ext_mask]
    corr_ext = float(onp.corrcoef(ext_mono.ravel(), ext_tiled.ravel())[0, 1])
    rel_rms_ext = float(onp.linalg.norm(ext_tiled - ext_mono) / (onp.linalg.norm(ext_mono) + 1e-300))
    ratio_std_ext = float(ext_tiled.std() / (ext_mono.std() + 1e-300))

    # interior (core+buffer) comparison, as a sanity check -- both schemes evolve real particles
    # there, so this SHOULD match reasonably well if the gradient machinery is working at all
    int_mask = ~ext_mask
    int_mono = grad_mono_phi[int_mask]
    int_tiled = grad_tiled_phi[int_mask]
    corr_int = float(onp.corrcoef(int_mono.ravel(), int_tiled.ravel())[0, 1])
    rel_rms_int = float(onp.linalg.norm(int_tiled - int_mono) / (onp.linalg.norm(int_mono) + 1e-300))

    print(f"\nEXTERIOR region (untested territory): corr={corr_ext:.4f}  rel_rms={rel_rms_ext:.4f}  "
          f"std_ratio(tiled/mono)={ratio_std_ext:.4f}")
    print(f"INTERIOR region (core+buffer, sanity check): corr={corr_int:.4f}  rel_rms={rel_rms_int:.4f}")

    with open(RESULTS_DIR / "vjp_exterior_test.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "observable": "0.5*sum(delta_core**2)"},
                  "n_ext_cells": n_ext,
                  "exterior": {"corr": corr_ext, "rel_rms": rel_rms_ext, "std_ratio": ratio_std_ext,
                              "grad_mono_std": float(ext_mono.std()), "grad_tiled_std": float(ext_tiled.std())},
                  "interior": {"corr": corr_int, "rel_rms": rel_rms_int,
                              "grad_mono_std": float(int_mono.std()), "grad_tiled_std": float(int_tiled.std())}},
                 f, indent=2)


if __name__ == "__main__":
    main()
