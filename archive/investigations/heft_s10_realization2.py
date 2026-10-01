"""HEFT_FORWARD_MODEL.md Session 10, item 4: realization-1 stability of Delta_ln_sigma8. Reuses
Session 7's own `fiducial_seed2` forward run (pos_final/pi_final/FoF catalog) for Delta_M, and
Session 6's own s8_p/s8_m realization-1 H5-pilot artifacts for S -- both fully cached, no new
advection setup, only a fresh op_fields/advection pass (delta_L differs by realization).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_halo_target, N_MIN
from heft_s8_sigma8_bias import project_orthogonal, FIDUCIAL_B, NAMES, K_FIT, LAM_FRAC
from heft_s6_h5_pilot import H5_DIR, build_delta_L_from_gp
from heft_s6_sigma8_precheck import SIGMA8

RES = hc.RES_PARTICLE
REAL1_DIR = "/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/1"
TAG = "fiducial_seed2"


def build_fiducial_real1_d_i_k():
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_{TAG}_res512_blink0.2.npy")
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_{TAG}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(f"{REAL1_DIR}/disp_z0.0.npy").astype(onp.float64)

    disp_IC = onp.load(f"{REAL1_DIR}/disp_IC.npy")
    D_ai = float(cosmo.Dplus(hc.A_INI))
    gp_grid = (disp_IC / D_ai).astype(onp.float64)

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, RES, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    d_floor_k = {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}
    d_model_k = {n: onp.fft.rfftn(to_cm(op_model[n])) for n in NAMES}

    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                             mass_weighted=False)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
    return d_floor_k, d_model_k, d_t_floor_k, n_bar


def build_s8_real1_d_floor_k(cosmo_name):
    tag = f"{cosmo_name}_1"
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    psi_floor = onp.load(hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, RES, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}


def main():
    print("=== building fiducial(realization 1) + s8_p/s8_m (realization 1) d_i_k ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_real1_d_i_k()
    d_floor_p = build_s8_real1_d_floor_k("s8_p")
    d_floor_m = build_s8_real1_d_floor_k("s8_m")

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(FIDUCIAL_B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)
    delta_M = (dg_model_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    delta_M_perp, _ = project_orthogonal(delta_M, basis_floor, sel)
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    numerator = 0.0
    denom = 0.0
    for b in range(len(edges) - 1):
        bsel = (idx == b) & sel
        n_modes = int(bsel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        Pn_k = Pn_by_bin.get(k_mid, ht.nearest_row(crows, k_mid)["P_n"])
        W_k = 1.0 / (Pn_k + one_over_nbar)
        dM = delta_M_perp[bsel]
        Sv = S_perp[bsel]
        cross_shell = onp.sum((dM * onp.conj(Sv)).real) * norm
        auto_S_shell = onp.sum(onp.abs(Sv) ** 2) * norm
        numerator += W_k * cross_shell
        denom += W_k * auto_S_shell

    ratio = -numerator / onp.sqrt(denom) if denom > 0 else onp.nan
    dln = -numerator / denom if denom > 0 else onp.nan
    r_unweighted = onp.sum((delta_M_perp[sel] * onp.conj(S_perp[sel])).real) / onp.sqrt(
        onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * onp.sum(onp.abs(S_perp[sel]) ** 2))

    print(f"\nrealization 1: r(Delta_M_perp,S_perp)={r_unweighted:.4f}  ratio={ratio:.3f}  "
         f"Delta_ln_sigma8={dln*100:.4f}%", flush=True)
    print(f"realization 0 (Session 8/9): r=-0.452  ratio=32.46  Delta_ln_sigma8=1.201%", flush=True)

    out = dict(r=float(r_unweighted), ratio=float(ratio), delta_lnsigma8=float(dln))
    with open(hc.RESULTS_DIR / "s10_realization1.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's10_realization1.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
