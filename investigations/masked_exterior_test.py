"""Masked-exterior external force (RESULTS.md, "nineteenth session", task 2): the user's correction
to the "squeeze" argument -- the low-pass-filtered external force (previous attempt) only supplies
modes longer than L_core+2b (genuinely unrepresentable), but the actual b^-1 residual likely comes
from a SEPARATE error source: wrong exterior mass, spanning ALL wavelengths, not just the longest
ones. The standard zoom-simulation fix: decompose phi = phi_int (local solve, homogeneous BC) +
phi_ext (analytic, from exterior mass only). Compute phi_ext by solving Poisson on the super-box
with the 2LPT density ZEROED INSIDE core+buffer (a real-space mask, not a Fourier-space low-pass --
avoids the Gibbs-ringing risk a sharp k-space cutoff carries), gather -grad(phi_ext) at actual
particle positions each BullFrog step. Paired with HOMOGENEOUS (zero) Dirichlet ghosts, since all
exterior influence now enters through the explicit term, not the boundary.

Masking makes double-counting structurally impossible: interior mass sources the local open-
boundary solve, exterior mass sources phi_ext, nothing is in both, by construction (no low-pass
cutoff choice to get wrong).

Also fixes the previous test's real bug (not just its buffer-width choice): b=100/200 is where the
baseline is actually valid (session seventeen's money plot config), and the estimator is
|delta_k^C|/|delta_k^A| + phase, not P_ratio.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, kernelsplit
from hyppm.operators import gradient

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_LIST = [100.0]  # time-constrained final check: which combination actually wins


def masked_exterior_force_grids(delta_2lpt_full, boxsize, res, dx_super, lo, hi):
    """grad(phi_ext), phi_ext solved from delta_2lpt_full with the core+buffer region [lo:hi)^3
    ZEROED (masked out) first -- a real-space decomposition, no Fourier-space cutoff."""
    delta_ext = delta_2lpt_full.at[lo:hi, lo:hi, lo:hi].set(0.0)
    k_vecs_sparse = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=True,
                                     relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = k_vecs_sparse
    lam = kernelsplit.lambda_disc([kx, ky, kz], dx_super)
    G_hat = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    fdelta = jnp.fft.fftn(delta_ext)
    fphi = G_hat * fdelta
    grids = []
    for kk in [kx, ky, kz]:
        symbol = kernelsplit.D1_symbol(kk, dx_super)
        grids.append(-jnp.fft.ifftn(symbol * fphi).real)
    return grids


def run_open_buffered_subbox_maskedext(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, use_ext,
                                       ghost_mode="homogeneous"):
    q_local, grad_phi_ini_local, grad_inv_mu2_local = bwt.extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * bwt.DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]
    offset = jnp.asarray([lo * bwt.DX, lo * bwt.DX, lo * bwt.DX])

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    # HOMOGENEOUS (zero) Dirichlet ghosts -- all exterior influence enters via phi_ext instead
    zero_face = jnp.zeros((res_local, res_local), dtype=dtype)
    ghosts_zero = {"x_lo": zero_face, "x_hi": zero_face, "y_lo": zero_face,
                  "y_hi": zero_face, "z_lo": zero_face, "z_hi": zero_face}

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        need_delta_2lpt = use_ext or ghost_mode == "dynamic_2lpt"
        if need_delta_2lpt:
            x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
            delta_2lpt_full = scatter(jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype), x_2lpt_full, n_part_full,
                                      bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
        if use_ext:
            ext_grids = masked_exterior_force_grids(delta_2lpt_full, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                                                    bwt.DX, lo, hi)

        if ghost_mode == "dynamic_2lpt":
            phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
                "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
                "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
                "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
                "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
                "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
            }
        else:
            ghosts = ghosts_zero

        deta_val, m_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = 2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_val) * phi_prev + bwt.CS ** 2 * deta_val ** 2 * (lphi - delta_res)
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local, boxsize=boxsize_local,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        if use_ext:
            x_mid_global = x_mid + offset
            a_ext = jnp.stack([gather(ext_grids[ax], x_mid_global, n_part_tot=n_part_local, res=bwt.RES_SUPER,
                                      boxsize=bwt.BOXSIZE_SUPER, dtype_num=64, worder=2) for ax in range(3)], axis=-1)
            A_mid = A_mid + a_ext

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    CONFIGS = [
        ("homogeneous_no_ext", "homogeneous", False),
        ("homogeneous_plus_masked_ext", "homogeneous", True),
        ("dynamic_2lpt_no_ext (original best)", "dynamic_2lpt", False),
        ("dynamic_2lpt_plus_masked_ext", "dynamic_2lpt", True),
    ]

    results = {}
    for b in B_LIST:
        buf_cells = int(round(b / bwt.DX))
        lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
        print(f"\n=== b={b}: core+buffer [{lo_cb}:{hi_cb})^3 ===")
        row = {}
        for label, ghost_mode, use_ext in CONFIGS:
            pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_maskedext(
                cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, use_ext,
                ghost_mode=ghost_mode)
            mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
            delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
            delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
            rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
            print(f"b={b}, {label}: rel_rms = {rel_rms:.4f}")
            row[label] = rel_rms

            fdelta_test = onp.fft.fftn(delta_c_core)
            fdelta_ref = onp.fft.fftn(delta_ref_core)
            k_vecs_local = [onp.fft.fftfreq(bwt.RES_SUB_CORE, d=bwt.DX) * 2 * onp.pi] * 3
            printed = 0
            for i in range(bwt.RES_SUB_CORE):
                for j in range(bwt.RES_SUB_CORE):
                    for kk in range(bwt.RES_SUB_CORE):
                        kx_, ky_, kz_ = k_vecs_local[0][i], k_vecs_local[1][j], k_vecs_local[2][kk]
                        kmag = onp.sqrt(kx_ ** 2 + ky_ ** 2 + kz_ ** 2)
                        if 1e-8 < kmag < 0.02:
                            ft, fr = fdelta_test[i, j, kk], fdelta_ref[i, j, kk]
                            amp_ratio = abs(ft) / (abs(fr) + 1e-300)
                            phase_diff = onp.angle(ft) - onp.angle(fr)
                            phase_diff = (phase_diff + onp.pi) % (2 * onp.pi) - onp.pi
                            print(f"    mode k={kmag:.5f}  |dC|/|dA|={amp_ratio:.4f}  "
                                  f"phase_diff={onp.degrees(phase_diff):.2f} deg")
                            printed += 1
                            if printed >= 8:
                                break
                    if printed >= 8:
                        break
                if printed >= 8:
                    break
        results[str(b)] = row

    with open(RESULTS_DIR / "masked_exterior_test.json", "w") as f:
        json.dump({"config": {"b_list": B_LIST}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
