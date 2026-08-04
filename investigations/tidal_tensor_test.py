"""T_ij separate-universe correction test (RESULTS.md, "seventeenth session", task 5): the buffer
scan showed power-law (not exponential) convergence -- rel_rms ratio ~0.5 per buffer doubling,
consistent with modes longer than the buffer never decaying at all (exponential decay applies
per-mode; summed over a continuum of wavelengths, the residual at buffer b is dominated by modes
with lambda >~ b, undecayed). The missing piece is the LINEAR TIDAL TENSOR T_ij = d^2 phi/dx_i dx_j
at the core's center, sourced by the super-box's own long-wavelength modes -- these modes act on
the core as a uniform (at the core's scale), time-varying anisotropic stretching force, which no
finite buffer can supply via local ghost injection alone (a buffer's ghost values only communicate
information LOCAL to the boundary; a truly long-wavelength tidal field is close to spatially
uniform across the whole core+buffer region and needs to be applied as an explicit background
term, not inferred from boundary values).

T_ij extracted via the standard Fourier kernel k_i k_j / k^2 applied to the 2LPT-predicted density
(analytic, dynamically updated each BullFrog step at the current D -- same convention as the main
buffer test's ghosts), evaluated at the core's own center. Applied as an EXPLICIT additional
acceleration a_tidal(x) = -T_ij (x-x_center)_j to every particle in the core+buffer's own dynamics,
on top of the existing local (buffer-fed, open-boundary) force.

Tests whether this closes the power-law tail at SMALL buffer widths specifically (b=25, 50, where
the tail should matter most), comparing WITH vs WITHOUT the T_ij correction.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, diagnostics
from hyppm.operators import gradient

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_LIST = [25.0]


def compute_tidal_tensor(delta_2lpt_full, boxsize, res, k_cut):
    """T_ij(x) = d^2 phi/dx_i dx_j, via the Fourier kernel k_i k_j / k^2 applied to delta, LOW-PASS
    FILTERED to k < k_cut first. This filter is essential, not optional: without it, T_ij includes
    the SAME intermediate-to-short-wavelength power the local (buffer-fed, open-boundary) dynamics
    already handles correctly on its own -- applying that as an additional spatially-UNIFORM
    (linear-in-displacement-from-center) correction double-counts it, and badly, since a uniform
    linear extrapolation of short-wavelength structure sampled at one point is wrong almost
    everywhere else in the region. Only include modes with k < k_cut (genuinely longer than the
    core box, where a linear tidal approximation is legitimate) in the correction."""
    k_vecs_sparse = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=True,
                                     relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = k_vecs_sparse
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k_mag = jnp.sqrt(k2)
    inv_k2 = jnp.where(k2 > 1e-300, 1.0 / k2, 0.0)
    low_pass = jnp.where(k_mag < k_cut, 1.0, 0.0)
    fdelta = jnp.fft.fftn(delta_2lpt_full) * low_pass
    T = {}
    axes = [("xx", kx, kx), ("yy", ky, ky), ("zz", kz, kz), ("xy", kx, ky), ("xz", kx, kz), ("yz", ky, kz)]
    for label, ka, kb in axes:
        Tij_hat = ka * kb * inv_k2 * fdelta
        Tij = jnp.fft.ifftn(Tij_hat).real
        T[label] = Tij
    return T


def sample_at_point(field, boxsize, res, point_phys):
    """Nearest-grid-point sample (adequate for a slowly-varying large-scale tensor field)."""
    idx = tuple(int(round((p / boxsize) * res)) % res for p in point_phys)
    return float(field[idx])


def run_open_buffered_subbox_tidal(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, use_tidal):
    q_local, grad_phi_ini_local, grad_inv_mu2_local = bwt.extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * bwt.DX
    center_local = boxsize_local / 2.0

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    # core center in SUPER-box physical coordinates (for sampling T_ij there)
    core_center_super = ((bwt.LO_CORE + bwt.HI_CORE) / 2.0) * bwt.DX

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        delta_2lpt_full = scatter(jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype), x_2lpt_full, n_part_full,
                                  bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
        }

        if use_tidal:
            # k_cut = the core+buffer box's OWN fundamental: T_ij should supply EXACTLY the modes
            # that box structurally cannot represent (k < k_F(core+buffer)), with no overlap with
            # what the local open-boundary dynamics already resolve on their own.
            k_cut_tidal = 2 * onp.pi / boxsize_local
            T = compute_tidal_tensor(delta_2lpt_full, bwt.BOXSIZE_SUPER, bwt.RES_SUPER, k_cut_tidal)
            center_pt = (core_center_super, core_center_super, core_center_super)
            Txx = sample_at_point(T["xx"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Tyy = sample_at_point(T["yy"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Tzz = sample_at_point(T["zz"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Txy = sample_at_point(T["xy"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Txz = sample_at_point(T["xz"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Tyz = sample_at_point(T["yz"], bwt.BOXSIZE_SUPER, bwt.RES_SUPER, center_pt)
            Tmat = jnp.array([[Txx, Txy, Txz], [Txy, Tyy, Tyz], [Txz, Tyz, Tzz]])
            # The user's own framing: delta-bar (background/trace) and T_ij (traceless shear) are
            # SEPARATE mechanisms -- the trace part corresponds to a local background density
            # offset (a modified expansion rate), not a spatially-varying force; applying it as a
            # linear force double-counts/conflates it with whatever delta-bar handling exists
            # (currently none in this test -- see mean_density_ablation.py). Remove the trace.
            Tmat = Tmat - jnp.eye(3) * (jnp.trace(Tmat) / 3.0)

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

        if use_tidal:
            disp = x_mid - center_local
            a_tidal = -jnp.einsum('ij,pj->pi', Tmat, disp)
            A_mid = A_mid + a_tidal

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

    results = {}
    for b in B_LIST:
        buf_cells = int(round(b / bwt.DX))
        lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
        row = {}
        for use_tidal in [False, True]:
            pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_tidal(
                cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, use_tidal)
            mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
            delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
            delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
            rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
            label = "with_tidal" if use_tidal else "without_tidal"
            print(f"b={b}, {label}: rel_rms = {rel_rms:.4f}")
            row[label] = rel_rms

            # k-binned diagnostics -- per task 2's own lesson, rel_rms hides the actual claim,
            # which lives at low k. Check whether T_ij helps THERE even if rel_rms looks worse.
            k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE)
            k_t, p_test, nm_t = diagnostics.power_spectrum(delta_c_core, bwt.BOXSIZE_SUB_CORE)
            _, p_ref, _ = diagnostics.power_spectrum(delta_ref_core, bwt.BOXSIZE_SUB_CORE)
            print(f"  k-binned ({label}):")
            for i in range(min(6, len(k_r))):
                if nm_r[i] == 0:
                    continue
                pr = float(p_test[i] / p_ref[i]) if p_ref[i] > 0 else float("nan")
                print(f"    k={k_r[i]:.5f}  1-r={1-r_k[i]:.5f}  P_ratio={pr:.4f}")
        results[str(b)] = row

    with open(RESULTS_DIR / "tidal_tensor_test.json", "w") as f:
        json.dump({"config": {"b_list": B_LIST}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
