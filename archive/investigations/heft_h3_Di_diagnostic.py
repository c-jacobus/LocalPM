"""HEFT_FORWARD_MODEL.md, Session 3: response to a second external critique of Session 2's own
H3/H4 "corrected" numbers. Two independent findings, both verified against the actual data
before acting:

1. **P_target/P_err were missing this project's own established `boxsize**3/res**6` power-
   spectrum normalization** (`heft_h3_fit.fit_beta_per_bin`, fixed there directly) -- confirmed
   here by printing the corrected P_target(k)/P_err(k)/(P_err/P_target)/(1/n_bar) table the
   critique asked for as a blocking check.
2. **alpha_model/alpha_floor is mathematically insensitive to a COHERENT per-k rescaling of all
   5 operator fields** (a real linear-algebra fact: rescaling every basis vector of a projection
   by the same nonzero scalar leaves the projection's own span, hence its residual, unchanged) --
   the corrected metric that IS sensitive to this is `D_i(k) = beta_i^floor(k)/beta_i^model(k)`,
   from an UNPINNED per-operator-per-k-bin fit (`beta1_pinned=False`) run independently on the
   floor and model operator/target pairs. `D_i(k)` measures the actual transfer function each
   operator experiences under Hyppm's own dynamics -- if the dominant model error is coherent
   displacement-field damping, `D_i(k)` should be the SAME for all 5 operators and should match
   the analytic `exp(-k^2 sigma_1^2/2)` prediction (the "closure test").
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog
from heft_h3_fit import (build_delta_L, build_halo_target, fit_beta_per_bin, N_MIN)
from heft_h4_rsd import build_psi_s, LAM_FRAC as H4_LAM_FRAC

RESULTS = {}


def build_operator_and_target_ks(op_fields, psi, q_grid, group_id, boxsize, res, worder,
                                 batch_size, mass_weighted=False):
    op_advected = ops.advect_operators(op_fields, psi, q_grid, boxsize, res, worder=worder,
                                       batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_i_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_advected[n])) for n in ops.OPERATOR_NAMES}
    delta_t, n_bar = build_halo_target(group_id, q_grid, psi, n_min=N_MIN,
                                       mass_weighted=mass_weighted)
    d_t_k = onp.fft.rfftn(delta_t - delta_t.mean())
    return d_i_k, d_t_k, n_bar


def compute_D_i(rows_floor, rows_model, op_names):
    """Match floor/model rows by k-bin index (same binning, same k grid -> same order) and
    compute D_i(k) = beta_i^floor(k) / beta_i^model(k) per operator, plus the mean over i and
    the spread (std) over i at each k -- the mean is the coherent-damping estimate, the spread is
    the non-absorbable "operator-mixing" error the critique names as the dangerous component."""
    assert len(rows_floor) == len(rows_model)
    out = []
    for rf, rm in zip(rows_floor, rows_model):
        assert abs(rf["k"] - rm["k"]) < 1e-8
        Ds = []
        row = dict(k=rf["k"], n_modes=rf["n_modes"])
        for nm in op_names:
            bf = rf[f"beta_{nm}"]
            bm = rm[f"beta_{nm}"]
            D = bf / bm if abs(bm) > 1e-300 else onp.nan
            row[f"D_{nm}"] = D
            Ds.append(D)
        Ds = onp.array(Ds)
        row["D_mean"] = float(onp.nanmean(Ds))
        row["D_std"] = float(onp.nanstd(Ds))
        out.append(row)
    return out


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = build_fof_catalog()

    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    print("=== field-particle-only displacement error (real number, not back-of-envelope) ===",
         flush=True)
    counts = onp.bincount(group_id)
    is_member = (counts >= N_MIN)[group_id].reshape(res, res, res)
    eps_raw = hc.wrap_pm(psi_hyppm - psi_quijote)
    sigma1_full = float(onp.sqrt(onp.mean(eps_raw ** 2)))
    sigma1_field = float(onp.sqrt(onp.mean(eps_raw[~is_member] ** 2)))
    sigma1_member = float(onp.sqrt(onp.mean(eps_raw[is_member] ** 2)))
    frac_member = float(is_member.mean())
    print(f"frac_member={frac_member:.4f}  sigma1_full={sigma1_full:.4f}  "
         f"sigma1_member(per-particle)={sigma1_member:.4f}  sigma1_field={sigma1_field:.4f}",
         flush=True)

    print("\n=== CHEFT collapse (halo members -> own halo COM, real FoF membership) ===",
         flush=True)
    psi_hyppm_c = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_quijote_c = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    eps_postcollapse = hc.wrap_pm(psi_hyppm_c - psi_quijote_c)
    sigma1_postcollapse = float(onp.sqrt(onp.mean(eps_postcollapse ** 2)))
    print(f"sigma1_postcollapse (actual field feeding H3/H4 operators) = "
         f"{sigma1_postcollapse:.4f} Mpc/h", flush=True)
    RESULTS["sigma1"] = dict(full=sigma1_full, field_only=sigma1_field,
                            member_per_particle=sigma1_member, postcollapse=sigma1_postcollapse,
                            frac_member=frac_member)

    # ---- Real-space config: halo_number target, Lambda=0.75*k_Nyq (matches the H3/H4 grid) ----
    lam_frac = 0.75
    lam = lam_frac * hc.K_NYQ_PART
    delta_L = build_delta_L()
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4

    print(f"\n=== real-space: halo_number, Lambda/k_Nyq={lam_frac} ===", flush=True)
    d_floor_k, d_t_floor_k, n_bar = build_operator_and_target_ks(
        op_fields, psi_floor_collapsed := psi_quijote_c, q_grid, group_id, hc.BOXSIZE, res,
        hc.WORDER, batch_size)
    d_model_k, d_t_model_k, _ = build_operator_and_target_ks(
        op_fields, psi_model_collapsed := psi_hyppm_c, q_grid, group_id, hc.BOXSIZE, res,
        hc.WORDER, batch_size)

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    # 1) BLOCKING diagnostic table: pinned fit, corrected normalization
    pinned_floor = fit_beta_per_bin(d_floor_k, d_t_floor_k, kmag, res, hc.BOXSIZE, beta1_pinned=True)
    print(f"\n1/n_bar = {1.0/n_bar:.4f}", flush=True)
    print(f"{'k':>8}  {'P_target':>14}  {'P_err':>14}  {'P_err/P_target':>16}  {'n_modes':>8}",
         flush=True)
    diag_rows = []
    for r in pinned_floor:
        if r["k"] > 0.7:
            break
        ratio = r["P_err"] / r["P_target"] if r["P_target"] > 0 else float("nan")
        print(f"{r['k']:8.4f}  {r['P_target']:14.5e}  {r['P_err']:14.5e}  {ratio:16.4f}  "
             f"{r['n_modes']:8d}", flush=True)
        diag_rows.append(dict(k=r["k"], P_target=r["P_target"], P_err=r["P_err"],
                             ratio=ratio, n_modes=r["n_modes"]))
    RESULTS["blocking_table_floor"] = dict(n_bar=n_bar, one_over_nbar=1.0 / n_bar, rows=diag_rows)

    # 2) D_i(k): unpinned fits, floor and model
    print("\n=== D_i(k) = beta_floor(k)/beta_model(k), unpinned per-operator fit ===", flush=True)
    unpinned_floor = fit_beta_per_bin(d_floor_k, d_t_floor_k, kmag, res, hc.BOXSIZE, beta1_pinned=False)
    unpinned_model = fit_beta_per_bin(d_model_k, d_t_model_k, kmag, res, hc.BOXSIZE, beta1_pinned=False)
    D_rows = compute_D_i(unpinned_floor, unpinned_model, list(ops.OPERATOR_NAMES))
    print(f"{'k':>8}  {'D_mean':>10}  {'D_std':>10}  {'exp(-k^2 s^2/2)_full':>20}  "
         f"{'exp(...)_postcollapse':>22}", flush=True)
    for r in D_rows:
        if r["k"] > 1.2:
            break
        pred_full = onp.exp(-r["k"] ** 2 * sigma1_full ** 2 / 2)
        pred_pc = onp.exp(-r["k"] ** 2 * sigma1_postcollapse ** 2 / 2)
        r["pred_full"] = float(pred_full)
        r["pred_postcollapse"] = float(pred_pc)
        print(f"{r['k']:8.4f}  {r['D_mean']:10.4f}  {r['D_std']:10.4f}  {pred_full:20.4f}  "
             f"{pred_pc:22.4f}", flush=True)
    RESULTS["D_i_real_space"] = D_rows

    # ---- Redshift-space config: same as H4, halo_number target ----
    print(f"\n=== redshift-space: H4a (floor) vs H4b (model), Lambda/k_Nyq={H4_LAM_FRAC} ===",
         flush=True)
    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    v_hyppm = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)
    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)
    v_hyppm_c = ops.collapse_velocity_to_halo_mean(v_hyppm, group_id, n_min=N_MIN)
    v_quijote_c = ops.collapse_velocity_to_halo_mean(v_quijote, group_id, n_min=N_MIN)

    lam4 = H4_LAM_FRAC * hc.K_NYQ_PART
    op_fields4 = ops.build_operators(delta_L, hc.BOXSIZE, lam4) if abs(lam4 - lam) > 1e-8 else op_fields

    psi_s_floor = build_psi_s(psi_quijote_c, v_quijote_c, cosmo)
    psi_s_model = build_psi_s(psi_hyppm_c, v_hyppm_c, cosmo)
    d_floor_k4, d_t_floor_k4, n_bar4 = build_operator_and_target_ks(
        op_fields4, psi_s_floor, q_grid, group_id, hc.BOXSIZE, res, hc.WORDER, batch_size)
    d_model_k4, d_t_model_k4, _ = build_operator_and_target_ks(
        op_fields4, psi_s_model, q_grid, group_id, hc.BOXSIZE, res, hc.WORDER, batch_size)

    unpinned_floor4 = fit_beta_per_bin(d_floor_k4, d_t_floor_k4, kmag, res, hc.BOXSIZE, beta1_pinned=False)
    unpinned_model4 = fit_beta_per_bin(d_model_k4, d_t_model_k4, kmag, res, hc.BOXSIZE, beta1_pinned=False)
    D_rows4 = compute_D_i(unpinned_floor4, unpinned_model4, list(ops.OPERATOR_NAMES))
    print(f"{'k':>8}  {'D_mean':>10}  {'D_std':>10}", flush=True)
    for r in D_rows4:
        if r["k"] > 1.0:
            break
        print(f"{r['k']:8.4f}  {r['D_mean']:10.4f}  {r['D_std']:10.4f}", flush=True)
    RESULTS["D_i_redshift_space"] = D_rows4

    with open(hc.RESULTS_DIR / "h3_Di_diagnostic.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h3_Di_diagnostic.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
