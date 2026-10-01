"""HEFT_FORWARD_MODEL.md Session 12, item 4: the falsifiable prediction of the effective-growth-
deficit mechanism (Session 11). If the sigma_8 deficit accumulates over the dynamical integration,
|Delta_ln_sigma8| should SHRINK monotonically at higher z (less elapsed dynamical time between
z_ic=127 and the target epoch). If flat in z, the mechanism is wrong (though the offset could
still be used empirically). Reuses the IDENTICAL Fisher-weighted projection pipeline as the z=0
headline (heft_s8_sigma8_bias.py), b_i refit FRESH at each z (the established convention), at
Quijote's own real snapnum 3 (z=0.5) / snapnum 2 (z=1.0), via `heft_s12_zdep_forward_run.py`
(NEW BullFrog dynamics, fiducial cosmology only, stopped at a=1/(1+z) instead of a=1) and
`heft_s12_zdep_prep.py` (real floor + FoF catalogs at the same z, for fiducial and s8_p/s8_m).

Usage: python3 heft_s12_zdep_analysis.py <z>   (z in {0.5, 1.0})
"""
import json
import sys

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_delta_L, build_halo_target, fit_bi_pinned, N_MIN
from heft_s6_h5_pilot import build_delta_L_from_gp
from heft_s6_sigma8_precheck import SIGMA8
from heft_s8_sigma8_bias import project_orthogonal, NAMES, K_FIT, LAM_FRAC
from heft_s12_zdep_prep import ZDEP_DIR

RES = hc.RES_PARTICLE


def build_fiducial_d_i_k_at_z(z):
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}_z{z:.1f}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / f"disp_z{z}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_quijote_true_z{z}_res512_blink0.2.npy")

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L()  # bare (D=1-normalized) 1LPT field -- z-independent by construction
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


def build_cosmo_d_floor_k_at_z(cosmo_name, realization, z):
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(hc.CACHE_DIR / "h5_pilot" / f"gp_grid_{tag}.npy").astype(onp.float64)
    psi_floor = onp.load(ZDEP_DIR / f"disp_z{z}_{cosmo_name}_{realization}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_z{z}_res512_blink0.2.npy")
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, res, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}


def main(z):
    print(f"=== Session 12, item 4: Delta_ln_sigma8 at z={z} ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k_at_z(z)
    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    B = fit_bi_pinned(d_floor_fid, d_t_floor_fid, kmag, K_FIT)
    one_plus_b_delta = 1.0 + B["O_delta"]
    print(f"n_bar={n_bar:.4e}  fitted b_i={ {k: round(v,4) for k,v in B.items()} }  "
         f"1+b_delta={one_plus_b_delta:.4f}", flush=True)

    d_floor_p = build_cosmo_d_floor_k_at_z("s8_p", 0, z)
    d_floor_m = build_cosmo_d_floor_k_at_z("s8_m", 0, z)

    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(B[n] * d_floor_m[n] for n in NAMES)
    delta_M = (dg_model_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    delta_M_perp, _ = project_orthogonal(delta_M, basis_floor, sel)
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, B, kmag, RES, hc.BOXSIZE, NAMES)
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

    dln = -numerator / denom if denom > 0 else onp.nan
    ratio = -numerator / onp.sqrt(denom) if denom > 0 else onp.nan
    r_unweighted = onp.sum((delta_M_perp[sel] * onp.conj(S_perp[sel])).real) / onp.sqrt(
        onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * onp.sum(onp.abs(S_perp[sel]) ** 2))

    print(f"\nz={z}: r={r_unweighted:.4f}  ratio(=/sigma_stat)={ratio:.3f}  "
         f"Delta_ln_sigma8={dln*100:.4f}%", flush=True)
    print(f"z=0 headline (Session 8/9): r=-0.452 ratio=32.46 Delta_ln_sigma8=1.2006%", flush=True)

    out = dict(z=z, r=float(r_unweighted), ratio=float(ratio), delta_lnsigma8=float(dln),
              n_bar=float(n_bar), fitted_b=B, one_plus_b_delta=float(one_plus_b_delta))
    with open(hc.RESULTS_DIR / f"s12_zdep_z{z}.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / f's12_zdep_z{z}.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]))
