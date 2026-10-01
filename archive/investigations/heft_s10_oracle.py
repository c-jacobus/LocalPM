"""HEFT_FORWARD_MODEL.md Session 10, item 2: the oracle sigma_8 bias. If field-particle error
(H1.3: near-orthogonal to the operator basis, hence a natural driver of Delta_M_perp specifically)
is what produces the sigma_8 bias, replacing field particles with Quijote's TRUE Psi (H7.3's own
oracle construction, halo members unchanged) should collapse Delta_ln_sigma8 sharply. If it
doesn't, the halo-member residual is the source instead. One number decides where the next
month of compute goes.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from heft_s8_sigma8_bias import (build_fiducial_d_i_k, build_cosmo_d_floor_k,
                                 project_orthogonal, FIDUCIAL_B, NAMES, K_FIT, LAM_FRAC)
from heft_s6_sigma8_precheck import SIGMA8

RES = hc.RES_PARTICLE


def build_oracle_d_i_k():
    """H7.3's own oracle construction: field (non-halo-member) particles get Quijote's TRUE Psi;
    halo members keep Hyppm's own CHEFT-collapsed Psi, unchanged."""
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    group_id = build_fof_catalog()
    is_member = (onp.bincount(group_id) >= N_MIN)[group_id].reshape(RES, RES, RES)

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_oracle = onp.where(is_member[..., None], psi_model_c, psi_floor_c)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_oracle = ops.advect_operators(op_fields, psi_oracle, q_grid, hc.BOXSIZE, RES,
                                     worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_oracle[n])) for n in NAMES}


def main():
    print("=== building fiducial floor/model + oracle d_i_k ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    d_oracle_fid = build_oracle_d_i_k()
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(FIDUCIAL_B[n] * d_model_fid[n] for n in NAMES)
    dg_oracle_fid = sum(FIDUCIAL_B[n] * d_oracle_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)

    delta_M_regular = (dg_model_fid - dg_floor_fid).ravel()
    delta_M_oracle = (dg_oracle_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    def delta_lnsigma8_for(delta_M, label):
        delta_M_perp, _ = project_orthogonal(delta_M, basis_floor, sel)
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
        P_M_perp = onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * norm
        print(f"{label}: Delta_ln_sigma8 = {dln*100:.4f}%   ratio={ratio:.3f}   "
             f"P(Delta_M_perp)={P_M_perp:.3e}", flush=True)
        return dln, ratio, P_M_perp

    print("\n=== ITEM 2: oracle sigma_8 bias ===", flush=True)
    dln_regular, ratio_regular, P_regular = delta_lnsigma8_for(delta_M_regular, "REGULAR (all Hyppm)")
    dln_oracle, ratio_oracle, P_oracle = delta_lnsigma8_for(delta_M_oracle, "ORACLE (field=Quijote true)")

    frac_remaining = dln_oracle / dln_regular if dln_regular != 0 else onp.nan
    print(f"\nfraction of Delta_ln_sigma8 remaining with field-particle error removed: "
         f"{frac_remaining:.3f}  ({100*(1-frac_remaining):.1f}% recovered by the oracle)", flush=True)

    out = dict(dln_regular=float(dln_regular), dln_oracle=float(dln_oracle),
              ratio_regular=float(ratio_regular), ratio_oracle=float(ratio_oracle),
              P_deltaM_perp_regular=float(P_regular), P_deltaM_perp_oracle=float(P_oracle),
              frac_remaining=float(frac_remaining))
    with open(hc.RESULTS_DIR / "s10_oracle.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's10_oracle.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
