"""HEFT_FORWARD_MODEL.md Session 12, item 1 (the first, cheapest, highest-priority item -- per
explicit instruction "decides whether calibration is a solver property"): tracer-dependence of
Delta_ln_sigma8. Recompute the headline sigma_8-bias measurement using (a) the halo_mass target
instead of halo_number (same N_MIN=50 catalog/collapse), and (b) an alternate N_part threshold
(N_MIN=152, matching collapse_roc's own M_min=1e14 tracer definition) for the halo_number target.

Both variants FRESH-fit b_i (fit_bi_pinned, k_fit=K_FIT=0.6) against their own target -- consistent
with the FRESH convention this program already established as correct (Session 11) -- then run the
IDENTICAL Fisher-weighted Delta_ln_sigma8 pipeline (project_orthogonal onto span{d_i^floor},
W(k)=1/[P_n(k)+1/n_bar], composite_transfer for P_n) used for every headline number in this
program. No new hyppm/BullFrog advection is needed -- only re-collapse (CHEFT) and re-advection of
the already-cached delta_L/psi_floor/psi_model/gp_grid fields at the new (n_min, mass_weighted)
tracer definition, and (for the N_MIN=152 variant) re-collapse of the already-cached s8_p/s8_m H5-
pilot displacement fields at the same n_min, for full self-consistency between the projection basis
and the signal derivative S(k).

If the offset barely moves across both variants, it is a solver property (the calibration route is
strong); if it tracks the tracer definition, per-sample recalibration would be needed and the route
is much weaker.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, fit_bi_pinned, N_MIN as N_MIN_HEADLINE
from heft_s8_sigma8_bias import project_orthogonal, NAMES, K_FIT, LAM_FRAC
from heft_s6_h5_pilot import H5_DIR, build_delta_L_from_gp
from heft_s6_sigma8_precheck import SIGMA8

RES = hc.RES_PARTICLE
N_MIN_ALT = 152  # collapse_roc.N_MIN_LIST's own M_min=1e14 threshold -- an already-established,
                 # not arbitrarily-chosen, stricter tracer definition.


def build_d_i_k_and_target(n_min, mass_weighted):
    """Full re-collapse + re-advection of the ALREADY-CACHED fiducial fields (q_grid, gp_grid,
    pos_final, disp_z0.0, group_id) at an arbitrary (n_min, mass_weighted) tracer definition. No
    new hyppm advection/dynamics -- this is the same computation `build_fiducial_d_i_k` does,
    generalized to a non-default n_min/mass_weighted."""
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    group_id = build_fof_catalog()

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=n_min)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=n_min)

    delta_L = build_delta_L()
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

    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=n_min,
                                             mass_weighted=mass_weighted)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
    return d_floor_k, d_model_k, d_t_floor_k, n_bar


def build_cosmo_d_floor_k_nmin(cosmo_name, realization, n_min):
    """heft_s8_sigma8_bias.build_cosmo_d_floor_k, generalized to a custom n_min -- needed so the
    N_MIN=152 variant's S(k) signal derivative uses a projection basis + collapse threshold
    consistent with the N_MIN=152 projection basis {d_i^floor} it will be projected against."""
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    psi_floor = onp.load(hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=n_min)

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


def delta_lnsigma8_for_config(d_floor_fid, d_model_fid, B, n_bar, d_floor_p, d_floor_m, kmag,
                             dlnsigma8, label):
    """The IDENTICAL Fisher-weighted projection pipeline used for every headline Delta_ln_sigma8
    number in this program (heft_s8_sigma8_bias.py main(), heft_s10_*.py), parametrized by an
    arbitrary (already target-fit) b_i vector and n_bar."""
    res = hc.RES_PARTICLE
    norm = hc.BOXSIZE ** 3 / res ** 6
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

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, B, kmag, res, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, res)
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
    print(f"{label}: r={r_unweighted:.4f}  ratio(=/sigma_stat)={ratio:.3f}  "
         f"Delta_ln_sigma8={dln*100:.4f}%", flush=True)
    return dict(r=float(r_unweighted), ratio=float(ratio), delta_lnsigma8=float(dln))


def run_config(n_min, mass_weighted, label):
    print(f"\n--- {label} (n_min={n_min}, mass_weighted={mass_weighted}) ---", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_d_i_k_and_target(n_min, mass_weighted)
    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    B = fit_bi_pinned(d_floor_fid, d_t_floor_fid, kmag, K_FIT)
    one_plus_b_delta = 1.0 + B["O_delta"]
    print(f"n_bar={n_bar:.4e}  fitted b_i={ {k: round(v,4) for k,v in B.items()} }  "
         f"1+b_delta={one_plus_b_delta:.4f}", flush=True)
    lo, hi = hc.B_E_REFERENCE_LOW_K
    sane = (0.5 * lo <= one_plus_b_delta <= 2.0 * hi)
    if not sane:
        print(f"  NOTE: 1+b_delta={one_plus_b_delta:.4f} falls outside the N_MIN={N_MIN_HEADLINE} "
             f"reference range {hc.B_E_REFERENCE_LOW_K} -- expected for a different tracer "
             f"definition (bias is a real function of halo mass/tracer selection), not asserted "
             f"as an error here.", flush=True)

    if n_min == N_MIN_HEADLINE:
        d_floor_p = build_cosmo_d_floor_k_nmin("s8_p", 0, N_MIN_HEADLINE)
        d_floor_m = build_cosmo_d_floor_k_nmin("s8_m", 0, N_MIN_HEADLINE)
    else:
        d_floor_p = build_cosmo_d_floor_k_nmin("s8_p", 0, n_min)
        d_floor_m = build_cosmo_d_floor_k_nmin("s8_m", 0, n_min)

    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    result = delta_lnsigma8_for_config(d_floor_fid, d_model_fid, B, n_bar, d_floor_p, d_floor_m,
                                       kmag, dlnsigma8, label)
    result.update(n_min=n_min, mass_weighted=mass_weighted, n_bar=float(n_bar),
                  fitted_b=B, one_plus_b_delta=float(one_plus_b_delta))
    return result


def main():
    print("=== Session 12, item 1: tracer-dependence of Delta_ln_sigma8 ===", flush=True)
    print("Headline reference (Session 8/9, N_MIN=50, halo_number): "
         "r=-0.452 ratio=32.46 Delta_ln_sigma8=1.2006%", flush=True)

    out = {}
    # (a) internal consistency check: rerun the headline config through THIS script's own
    # generalized pipeline (should reproduce 1.2006% closely -- confirms no drift from
    # refactoring the fit/collapse steps out of heft_s8_sigma8_bias.py's hardcoded FIDUCIAL_B).
    out["halo_number_n50_refit"] = run_config(N_MIN_HEADLINE, False, "halo_number, N_MIN=50 (refit check)")

    # (b) tracer weighting: halo_mass instead of halo_number, SAME N_MIN=50 catalog/collapse.
    out["halo_mass_n50"] = run_config(N_MIN_HEADLINE, True, "halo_mass, N_MIN=50")

    # (c) tracer selection: alternate N_part threshold (halo_number, N_MIN=152).
    out["halo_number_n152"] = run_config(N_MIN_ALT, False, "halo_number, N_MIN=152")

    print("\n=== SUMMARY ===", flush=True)
    ref = 1.2006
    for key, r in out.items():
        print(f"{key:28s}: Delta_ln_sigma8={r['delta_lnsigma8']*100:8.4f}%  "
             f"(headline ref = {ref:.4f}%, diff = {r['delta_lnsigma8']*100-ref:+.4f}pp)", flush=True)

    with open(hc.RESULTS_DIR / "s12_tracer_dependence.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's12_tracer_dependence.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
