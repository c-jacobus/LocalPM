"""HEFT_FORWARD_MODEL.md Session 10: the program's deliverable curve, Delta_ln_sigma8(k_max), plus
two attribution tests -- the oracle sigma_8 bias (does field-particle error drive it?) and the
higher-derivative absorbability test (does a per-operator b_lap_i clean up Delta_M_perp?).

Delta_ln_sigma8(k_max): the projection basis {d_i^floor} and hence Delta_M_perp/S_perp are fixed
ONCE (fit over the full k<K_FIT=0.6 band, matching every other headline number this program
reports), then the Fisher numerator/denominator are ACCUMULATED shell-by-shell from k=0 up to a
varying k_max -- pure post-processing on the same projected fields, showing where the bias
accumulates rather than re-fitting bias at every cut (which a real per-k_max analysis would do,
but which needs new projections at every point -- deferred, noted explicitly).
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


def main():
    print("=== building fiducial + s8_p/s8_m (realization 0) d_i_k ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)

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

    sel_full = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    delta_M_perp, _ = project_orthogonal(delta_M, basis_floor, sel_full)
    S_perp, _ = project_orthogonal(S, basis_floor, sel_full)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    # Per-shell W*cross, W*auto_S -- computed once, then cumulated at varying k_max.
    shell_k = []
    shell_num = []
    shell_den = []
    for b in range(len(edges) - 1):
        bsel = (idx == b) & sel_full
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
        shell_k.append(k_mid)
        shell_num.append(W_k * cross_shell)
        shell_den.append(W_k * auto_S_shell)

    shell_k = onp.array(shell_k)
    shell_num = onp.array(shell_num)
    shell_den = onp.array(shell_den)
    order = onp.argsort(shell_k)
    shell_k, shell_num, shell_den = shell_k[order], shell_num[order], shell_den[order]

    print("\n=== ITEM 1: Delta_ln_sigma8(k_max) -- the deliverable curve ===", flush=True)
    print(f"{'k_max':>8s} {'Delta_lnsigma8':>16s} {'ratio(=/sigma_stat)':>20s} "
         f"{'cum_frac_of_total':>18s}", flush=True)
    cum_num = onp.cumsum(shell_num)
    cum_den = onp.cumsum(shell_den)
    total_dln = -cum_num[-1] / cum_den[-1]
    curve = []
    for kmx in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        m = shell_k <= kmx
        if not onp.any(m):
            continue
        i = onp.searchsorted(shell_k, kmx, side="right") - 1
        num_c, den_c = cum_num[i], cum_den[i]
        dln = -num_c / den_c if den_c > 0 else onp.nan
        ratio = -num_c / onp.sqrt(den_c) if den_c > 0 else onp.nan
        frac = dln / total_dln if total_dln != 0 else onp.nan
        print(f"{kmx:8.2f} {dln*100:15.4f}% {ratio:20.3f} {frac:18.3f}", flush=True)
        curve.append(dict(k_max=kmx, delta_lnsigma8=float(dln), ratio=float(ratio),
                          cum_frac_of_total=float(frac)))

    print(f"\n=== ITEM 3: Delta_M_perp onto {{k^2 * d_i^floor}} -- higher-derivative absorbability ===",
         flush=True)
    k2_basis = [(k2.ravel() * d_floor_fid[n].ravel()) for n in NAMES]
    delta_M_perp2, _ = project_orthogonal(delta_M_perp, k2_basis, sel_full)
    P_before = onp.sum(onp.abs(delta_M_perp[sel_full]) ** 2)
    P_after = onp.sum(onp.abs(delta_M_perp2[sel_full]) ** 2)
    frac_absorbed = 1 - P_after / P_before
    print(f"P(Delta_M_perp) before = {P_before:.4e}   after removing {{k^2 d_i}} span = "
         f"{P_after:.4e}   fraction absorbed = {frac_absorbed:.4f}", flush=True)

    out = dict(dlnsigma8_step=float(dlnsigma8), n_bar=float(n_bar), curve=curve,
              total_delta_lnsigma8=float(total_dln),
              higher_deriv_frac_absorbed=float(frac_absorbed))
    with open(hc.RESULTS_DIR / "s10_deliverable.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's10_deliverable.json'}", flush=True)
    print("DONE", flush=True)

    return d_floor_fid, d_model_fid, S_perp, basis_floor, kmag, sel_full, crows, n_bar, Pn_by_bin, edges, idx


if __name__ == "__main__":
    main()
