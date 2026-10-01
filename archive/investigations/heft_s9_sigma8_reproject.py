"""HEFT_FORWARD_MODEL.md Session 9: diagnose the 32.5 Delta_sigma8/sigma_stat result from Session
8. Order: (1) P_S_perp/P_S by k-shell -- is S nearly inside span{d_i^floor}, making the estimator
divide by a near-null denominator? (2) re-project onto span{d_i^model} instead -- the correct
Fisher marginalization direction, since a real fit adjusts b_i against the MODEL's own operators.
(3) reconcile against Session 5's T_refit=0.9999. (4) report absolute Delta_ln_sigma8, not just
the ratio.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_s8_sigma8_bias import (build_fiducial_d_i_k, build_cosmo_d_floor_k,
                                 project_orthogonal, FIDUCIAL_B, NAMES, K_FIT)
from heft_s6_sigma8_precheck import SIGMA8

RES = hc.RES_PARTICLE


def compute_delta_sigma8(d_floor_fid, d_model_fid, d_floor_p, d_floor_m, kmag, basis_flats,
                         basis_label, dlnsigma8, n_bar, crows_for_Pn):
    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(FIDUCIAL_B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)

    delta_M = (dg_model_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    delta_M_perp, _ = project_orthogonal(delta_M, basis_flats, sel)
    S_perp, _ = project_orthogonal(S, basis_flats, sel)

    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows_for_Pn}

    numerator = 0.0
    denom = 0.0
    print(f"\n--- basis={basis_label} ---", flush=True)
    print(f"{'k':>8s} {'n_modes':>8s} {'P_S':>10s} {'P_S_perp':>10s} {'P_S_perp/P_S':>12s}",
         flush=True)
    for b in range(len(edges) - 1):
        bsel = (idx == b) & sel
        n_modes = int(bsel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        Sv_full = S[bsel]
        Sv_perp = S_perp[bsel]
        dMv_perp = delta_M_perp[bsel]
        P_S_full = onp.mean(onp.abs(Sv_full) ** 2) * norm
        P_S_perp_shell = onp.mean(onp.abs(Sv_perp) ** 2) * norm
        if b % 6 == 0:
            frac = P_S_perp_shell / P_S_full if P_S_full > 0 else onp.nan
            print(f"{k_mid:8.4f} {n_modes:8d} {P_S_full:10.3e} {P_S_perp_shell:10.3e} {frac:12.4f}",
                 flush=True)

        Pn_k = Pn_by_bin.get(k_mid, ht.nearest_row(crows_for_Pn, k_mid)["P_n"])
        W_k = 1.0 / (Pn_k + one_over_nbar)
        cross_shell = onp.sum((dMv_perp * onp.conj(Sv_perp)).real) * norm
        auto_S_shell = onp.sum(onp.abs(Sv_perp) ** 2) * norm
        numerator += W_k * cross_shell
        denom += W_k * auto_S_shell

    ratio = -numerator / onp.sqrt(denom) if denom > 0 else onp.nan
    sigma_stat = 1.0 / onp.sqrt(denom) if denom > 0 else onp.nan
    delta_lnsigma8 = -numerator / denom if denom > 0 else onp.nan
    overall_frac = onp.sum(onp.abs(S_perp[sel]) ** 2) / onp.sum(onp.abs(S[sel]) ** 2)
    print(f"OVERALL P_S_perp/P_S (k<{K_FIT}) = {overall_frac:.4f}", flush=True)
    print(f"Delta_ln_sigma8/sigma_stat = {ratio:.4f}   sigma_stat = {sigma_stat:.4e}   "
         f"Delta_ln_sigma8 = {delta_lnsigma8:.5f} ({100*delta_lnsigma8:.3f}%)", flush=True)
    return dict(ratio=float(ratio), sigma_stat=float(sigma_stat),
               delta_lnsigma8=float(delta_lnsigma8), overall_frac_S_perp=float(overall_frac))


def main():
    print("=== building fiducial + s8_p/s8_m (realization 0) d_i_k ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, RES, hc.BOXSIZE, NAMES)

    out = {}
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    out["floor_basis"] = compute_delta_sigma8(d_floor_fid, d_model_fid, d_floor_p, d_floor_m,
                                              kmag, basis_floor, "d_i^floor (Session 8)",
                                              dlnsigma8, n_bar, crows)

    basis_model = [d_model_fid[n].ravel() for n in NAMES]
    out["model_basis"] = compute_delta_sigma8(d_floor_fid, d_model_fid, d_floor_p, d_floor_m,
                                              kmag, basis_model, "d_i^model (correct Fisher dir)",
                                              dlnsigma8, n_bar, crows)

    print(f"\n=== reconciliation ===", flush=True)
    print(f"floor-basis: ratio={out['floor_basis']['ratio']:.3f}  "
         f"Delta_lnsigma8={out['floor_basis']['delta_lnsigma8']*100:.3f}%", flush=True)
    print(f"model-basis: ratio={out['model_basis']['ratio']:.3f}  "
         f"Delta_lnsigma8={out['model_basis']['delta_lnsigma8']*100:.3f}%", flush=True)
    print(f"(Session 5's own T_refit=0.9999 at this exact config, k_fit=0.6, Lambda=0.75)",
         flush=True)

    with open(hc.RESULTS_DIR / "s9_sigma8_reproject.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's9_sigma8_reproject.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
