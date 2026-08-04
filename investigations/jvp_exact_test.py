"""Exact jax.jvp version of the exterior-sensitivity test (jvp_exterior_test.py's finite-difference
approach turned out to be confounded: the MONOLITHIC reference's response to a small exterior
perturbation does NOT scale predictably with eps (std 9.5e-4 / 5.6e-4 / 2.0e-6 at eps=0.05/0.01/
0.002 -- not a clean power law), while the tiled (2LPT-ghost) scheme's response scales cleanly
linear in eps throughout (~4.6-4.7x per 5x eps step) -- consistent with the monolithic N-body
reference being genuinely CHAOTIC at the field level (the same single-realization small-scale
phase-chaos phenomenon behind this whole investigation's rel_rms findings), while the analytic
2LPT ghost mechanism is smooth. Comparing a chaotic finite difference against a smooth analytic
proxy cannot cleanly answer whether the ghost scheme's LINEAR Jacobian is correct.

jax.jvp sidesteps this: it computes the EXACT tangent-linear response at eps->0 in one pass, no
finite-difference truncation, no eps choice. Audited driver.py/buffer_width_test.py first: every
float()/int() call touches only schedule/cosmology scalars (never grad_phi_ini/grad_inv_mu2/x/pi/
phi), so schedule can be treated as a closed-over non-differentiated constant and the existing
eager pipeline should be jvp-compatible without modification.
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
from buffer_kband_convergence import kbinned_diagnostics, K_SCIENCE_MAX

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0
BUMP_X = slice(206, 222)
BUMP_Y = slice(120, 136)
BUMP_Z = slice(120, 136)


def bump_mask(shape):
    m = jnp.zeros(shape[:3])
    m = m.at[BUMP_X, BUMP_Y, BUMP_Z].set(1.0)
    return m[..., None]


def f_mono(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_full):
    out = bwt.driver.run_no_split(cosmo, q_full, grad_phi_ini_full, grad_inv_mu2_full,
                                  bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P,
                                  cs=bwt.CS, tau=bwt.TAU, check_momentum=False)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    return delta[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE]


def f_tiled(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
           lo_cb, hi_cb, buf_cells):
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_full.reshape(q_grid.shape), grad_inv_mu2_full.reshape(q_grid.shape),
        lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    return delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE]


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    assert BUMP_X.start >= hi_cb

    mask = bump_mask(grad_phi_ini_grid.shape)
    v_phi = grad_phi_ini_grid * mask     # tangent direction: d/deps[(1+eps*mask)*grad_phi_ini] at eps=0
    v_mu2 = grad_inv_mu2_grid * mask

    print("=== tiled jvp (cheap; sanity-check autodiff compatibility first) ===")
    t0 = time.time()
    def f_tiled_wrapped(gp, gm):
        return f_tiled(gp, gm, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, buf_cells)
    val_tiled, jvp_tiled = jax.jvp(f_tiled_wrapped, (grad_phi_ini_grid, grad_inv_mu2_grid), (v_phi, v_mu2))
    jvp_tiled = onp.asarray(jvp_tiled)
    print(f"tiled jvp done in {time.time()-t0:.1f}s: std={jvp_tiled.std():.6e} max|.|={onp.max(onp.abs(jvp_tiled)):.6e}")

    print("=== monolithic jvp ===")
    t0 = time.time()
    q_full = q_grid.reshape(-1, 3)
    def f_mono_wrapped(gp, gm):
        return f_mono(gp.reshape(-1, 3), gm.reshape(-1, 3), cosmo, q_full)
    val_mono, jvp_mono = jax.jvp(f_mono_wrapped, (grad_phi_ini_grid, grad_inv_mu2_grid), (v_phi, v_mu2))
    jvp_mono = onp.asarray(jvp_mono)
    print(f"mono jvp done in {time.time()-t0:.1f}s: std={jvp_mono.std():.6e} max|.|={onp.max(onp.abs(jvp_mono)):.6e}")

    rel_rms = float(onp.linalg.norm(jvp_tiled - jvp_mono) / (onp.linalg.norm(jvp_mono) + 1e-300))
    print(f"\nrel_rms(jvp_tiled vs jvp_mono) = {rel_rms:.4f}")

    rows = kbinned_diagnostics(jvp_tiled, jvp_mono, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX, B_MPC)
    print("k-binned exact-JVP comparison, science band:")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"--> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")

    with open(RESULTS_DIR / "jvp_exact_test.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "bump_region": [206, 222, 120, 136, 120, 136],
                              "k_science_max": K_SCIENCE_MAX},
                  "jvp_mono_std": float(jvp_mono.std()), "jvp_tiled_std": float(jvp_tiled.std()),
                  "rel_rms": rel_rms, "rows": rows, "max_1mr_science_band": max_1mr,
                  "max_ampdev_science_band": max_ampdev}, f, indent=2)


if __name__ == "__main__":
    main()
