"""HEFT_FORWARD_MODEL.md Session 11: (a) precise band decomposition of Delta_ln_sigma8 -- is the
apparent "peak at k~0.25" real signal or the low-k modes' own large sigma_stat wandering before
the high-k modes dominate the Fisher-weighted mean? (b) the halo-member oracle (complement of
Session 10 item 2): give HALO MEMBERS Quijote's true COM Psi, leave FIELD particles as Hyppm's
own model Psi -- should recover ~71% if the two oracles are complementary and consistent.
(c) cosmology-independence: Delta_ln_sigma8 computed separately at s8_p and s8_m (same S, same
projection basis) -- is the offset itself constant, or does it drift with sigma_8?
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
from heft_s6_h5_pilot import H5_DIR, build_delta_L_from_gp
from heft_s6_sigma8_precheck import SIGMA8

RES = hc.RES_PARTICLE


def build_cosmo_d_model_k(cosmo_name, realization):
    """Model-side operator fields at a s8_p/s8_m cosmology (companion to build_cosmo_d_floor_k)."""
    tag = f"{cosmo_name}_{realization}"
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_h5_{tag}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, RES, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_model[n])) for n in NAMES}


def build_halo_member_oracle_d_i_k():
    """Complement of the H7.3/Session-10 oracle: HALO MEMBERS get Quijote's true (collapsed) COM
    Psi; FIELD particles get Hyppm's own model Psi (uncollapsed, since field particles are never
    collapsed by construction)."""
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    group_id = build_fof_catalog()
    is_member = (onp.bincount(group_id) >= N_MIN)[group_id].reshape(RES, RES, RES)

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    # halo members: TRUE (floor) COM value; field particles: MODEL value -- opposite selection
    # from build_oracle_d_i_k (heft_s10_oracle.py), which gave members the MODEL value.
    psi_oracle2 = onp.where(is_member[..., None], psi_floor_c, psi_model_c)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_oracle2 = ops.advect_operators(op_fields, psi_oracle2, q_grid, hc.BOXSIZE, RES,
                                      worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_oracle2[n])) for n in NAMES}


def compute_dln_and_sigma(delta_M, S_perp, basis_floor, sel, kmag, edges, idx, Pn_by_bin, crows,
                          norm, one_over_nbar):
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
    sigma_stat = 1.0 / onp.sqrt(denom) if denom > 0 else onp.nan
    return dln, sigma_stat, numerator, denom


def main():
    print("=== building fiducial + s8_p/s8_m (floor AND model, realization 0) d_i_k ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)
    d_model_p = build_cosmo_d_model_k("s8_p", 0)
    d_model_m = build_cosmo_d_model_k("s8_m", 0)
    d_oracle2_fid = build_halo_member_oracle_d_i_k()

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(FIDUCIAL_B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)
    dg_model_p = sum(FIDUCIAL_B[n] * d_model_p[n] for n in NAMES)
    dg_model_m = sum(FIDUCIAL_B[n] * d_model_m[n] for n in NAMES)
    dg_oracle2_fid = sum(FIDUCIAL_B[n] * d_oracle2_fid[n] for n in NAMES)

    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()
    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    def dln_sigma(delta_M):
        return compute_dln_and_sigma(delta_M, S_perp, basis_floor, sel, kmag, edges, idx,
                                     Pn_by_bin, crows, norm, one_over_nbar)

    # === (a) precise band decomposition ===
    print("\n=== (a) band decomposition: low (k<0.25) vs high (0.25<k<0.6) ===", flush=True)
    delta_M_regular = (dg_model_fid - dg_floor_fid).ravel()
    delta_M_perp, _ = project_orthogonal(delta_M_regular, basis_floor, sel)
    sel_low = sel & (kmag.ravel() < 0.25)
    sel_high = sel & (kmag.ravel() >= 0.25)

    def band_sum(selm):
        num, den = 0.0, 0.0
        for b in range(len(edges) - 1):
            bsel = (idx == b) & selm
            n_modes = int(bsel.sum())
            if n_modes < 1:
                continue
            k_mid = 0.5 * (edges[b] + edges[b + 1])
            Pn_k = Pn_by_bin.get(k_mid, ht.nearest_row(crows, k_mid)["P_n"])
            W_k = 1.0 / (Pn_k + one_over_nbar)
            dM = delta_M_perp[bsel]
            Sv = S_perp[bsel]
            num += W_k * onp.sum((dM * onp.conj(Sv)).real) * norm
            den += W_k * onp.sum(onp.abs(Sv) ** 2) * norm
        return num, den

    num_low, den_low = band_sum(sel_low)
    num_high, den_high = band_sum(sel_high)
    dln_low, sig_low = -num_low / den_low, 1 / onp.sqrt(den_low)
    dln_high, sig_high = -num_high / den_high, 1 / onp.sqrt(den_high)
    diff = dln_low - dln_high
    sig_diff = onp.sqrt(sig_low ** 2 + sig_high ** 2)
    print(f"low  (k<0.25):    Delta_lnsigma8 = {dln_low*100:.4f}% +/- {sig_low*100:.4f}%", flush=True)
    print(f"high (0.25<k<0.6): Delta_lnsigma8 = {dln_high*100:.4f}% +/- {sig_high*100:.4f}%", flush=True)
    print(f"difference = {diff*100:.4f}%  +/- {sig_diff*100:.4f}%  "
         f"significance = {abs(diff)/sig_diff:.2f} sigma", flush=True)

    # === (b) halo-member oracle ===
    print("\n=== (b) halo-member oracle (complement of Session 10 item 2) ===", flush=True)
    delta_M_oracle2 = (dg_oracle2_fid - dg_floor_fid).ravel()
    dln_reg, sig_reg, _, _ = dln_sigma(delta_M_regular)
    dln_oracle2, sig_oracle2, _, _ = dln_sigma(delta_M_oracle2)
    frac_remaining2 = dln_oracle2 / dln_reg
    print(f"regular:            Delta_lnsigma8 = {dln_reg*100:.4f}%", flush=True)
    print(f"halo-member oracle: Delta_lnsigma8 = {dln_oracle2*100:.4f}%", flush=True)
    print(f"fraction remaining with halo-member error corrected: {frac_remaining2:.3f}  "
         f"({100*(1-frac_remaining2):.1f}% recovered)", flush=True)
    print(f"(Session 10's field-particle oracle recovered 29.3%; if these sum to ~100%, "
         f"the two-oracle decomposition is consistent)", flush=True)

    # === (c) cosmology independence ===
    print("\n=== (c) is the offset itself constant across cosmology? ===", flush=True)
    delta_M_p = (dg_model_p - dg_floor_p).ravel()
    delta_M_m = (dg_model_m - dg_floor_m).ravel()
    dln_p, sig_p, _, _ = dln_sigma(delta_M_p)
    dln_m, sig_m, _, _ = dln_sigma(delta_M_m)
    print(f"fiducial: Delta_lnsigma8 = {dln_reg*100:.4f}%  (sigma8={SIGMA8['fiducial']})", flush=True)
    print(f"s8_p:     Delta_lnsigma8 = {dln_p*100:.4f}%  (sigma8={SIGMA8['s8_p']})", flush=True)
    print(f"s8_m:     Delta_lnsigma8 = {dln_m*100:.4f}%  (sigma8={SIGMA8['s8_m']})", flush=True)

    out = dict(band_low=dict(dln=float(dln_low), sigma=float(sig_low)),
              band_high=dict(dln=float(dln_high), sigma=float(sig_high)),
              band_diff_sigma=float(abs(diff) / sig_diff),
              halo_member_oracle=dict(dln=float(dln_oracle2), frac_remaining=float(frac_remaining2)),
              cosmology_check=dict(fiducial=float(dln_reg), s8_p=float(dln_p), s8_m=float(dln_m)))
    with open(hc.RESULTS_DIR / "s11_band_oracle_cosmo.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's11_band_oracle_cosmo.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
