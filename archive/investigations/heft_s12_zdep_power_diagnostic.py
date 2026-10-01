"""HEFT_FORWARD_MODEL.md Session 12 follow-up (per explicit user instruction "continue analysis",
picking up the natural next diagnostic flagged after the abundance-matched z-dependence rerun):
does the growing-with-z Delta_ln_sigma8 trend come from the ABSOLUTE model error |Delta_M_perp|
growing with z, or from the SIGNAL |S_perp| shrinking with z faster than the error does (a pure
ratio effect)? `Delta_ln_sigma8 = -<Delta_M_perp,S_perp>_W / <S_perp,S_perp>_W` conflates both; this
script reports the two absolute (Fisher-weighted) powers separately at each z, using the SAME
already-cached fields as the abundance-matched z-dependence rerun (no new advection).

Reuses `heft_s8_sigma8_bias.py`'s z=0 helpers directly (different path convention than z=0.5/1.0)
and `heft_s12_zdep_analysis{,_abundance}.py`'s helpers for z=0.5/1.0, both raw (N_MIN=50) and
abundance-matched (N_min=36 at z=0.5, N_min=24 at z=1.0) thresholds.

Usage: python3 heft_s12_zdep_power_diagnostic.py <z> <n_min>   (z=0.0 with n_min=50 is the
reference point, computed via the z=0 headline path)
"""
import json
import sys

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import fit_bi_pinned
from heft_s6_sigma8_precheck import SIGMA8
from heft_s8_sigma8_bias import (build_fiducial_d_i_k, build_cosmo_d_floor_k, project_orthogonal,
                                 NAMES, K_FIT)
from heft_s12_zdep_analysis import build_fiducial_d_i_k_at_z as build_fid_z_n50
from heft_s12_zdep_analysis import build_cosmo_d_floor_k_at_z as build_cosmo_z_n50
from heft_s12_zdep_analysis_abundance import build_fiducial_d_i_k_at_z as build_fid_z_abund
from heft_s12_zdep_analysis_abundance import build_cosmo_d_floor_k_at_z as build_cosmo_z_abund

RES = hc.RES_PARTICLE


def compute_powers(z, n_min):
    if z == 0.0:
        d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
        d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
        d_floor_m = build_cosmo_d_floor_k("s8_m", 0)
    elif n_min == 50:
        d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fid_z_n50(z)
        d_floor_p = build_cosmo_z_n50("s8_p", 0, z)
        d_floor_m = build_cosmo_z_n50("s8_m", 0, z)
    else:
        d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fid_z_abund(z, n_min)
        d_floor_p = build_cosmo_z_abund("s8_p", 0, z, n_min)
        d_floor_m = build_cosmo_z_abund("s8_m", 0, z, n_min)

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    B = fit_bi_pinned(d_floor_fid, d_t_floor_fid, kmag, K_FIT)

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

    # Unweighted (plain Parseval) powers -- the absolute-amplitude comparison the ratio conflates.
    P_M_perp_unweighted = float(onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * norm)
    P_S_perp_unweighted = float(onp.sum(onp.abs(S_perp[sel]) ** 2) * norm)
    P_M_unweighted = float(onp.sum(onp.abs(delta_M[sel]) ** 2) * norm)
    P_S_unweighted = float(onp.sum(onp.abs(S[sel]) ** 2) * norm)

    # Fisher-weighted versions (W(k)=1/[P_n(k)+1/n_bar]) -- what actually enters the ratio.
    crows = ht.composite_transfer(d_floor_fid, d_model_fid, B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    numerator = 0.0
    denom_S = 0.0
    denom_M = 0.0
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
        auto_M_shell = onp.sum(onp.abs(dM) ** 2) * norm
        numerator += W_k * cross_shell
        denom_S += W_k * auto_S_shell
        denom_M += W_k * auto_M_shell

    dln = -numerator / denom_S if denom_S > 0 else onp.nan
    r_unweighted = onp.sum((delta_M_perp[sel] * onp.conj(S_perp[sel])).real) / onp.sqrt(
        onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * onp.sum(onp.abs(S_perp[sel]) ** 2))

    return dict(z=z, n_min=n_min, n_bar=float(n_bar), r=float(r_unweighted),
               delta_lnsigma8=float(dln),
               P_M_perp=P_M_perp_unweighted, P_S_perp=P_S_perp_unweighted,
               P_M=P_M_unweighted, P_S=P_S_unweighted,
               rms_M_perp=float(onp.sqrt(P_M_perp_unweighted / hc.BOXSIZE ** 3)),
               rms_S_perp=float(onp.sqrt(P_S_perp_unweighted / hc.BOXSIZE ** 3)),
               fisher_weighted_denom_S=float(denom_S), fisher_weighted_denom_M=float(denom_M))


def main(z, n_min):
    print(f"=== power diagnostic: z={z}, n_min={n_min} ===", flush=True)
    out = compute_powers(z, n_min)
    print(f"n_bar={out['n_bar']:.4e}  r={out['r']:.4f}  Delta_ln_sigma8={out['delta_lnsigma8']*100:.4f}%",
         flush=True)
    print(f"P(Delta_M_perp)={out['P_M_perp']:.4e} (Mpc/h)^3  "
         f"P(S_perp)={out['P_S_perp']:.4e} (Mpc/h)^3  "
         f"rms(Delta_M_perp)={out['rms_M_perp']:.4e}  rms(S_perp)={out['rms_S_perp']:.4e}",
         flush=True)
    print(f"ratio P(Delta_M_perp)/P(S_perp) = {out['P_M_perp']/out['P_S_perp']:.4e}", flush=True)

    with open(hc.RESULTS_DIR / f"s12_zdep_power_z{z}_n{n_min}.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / f's12_zdep_power_z{z}_n{n_min}.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]))
