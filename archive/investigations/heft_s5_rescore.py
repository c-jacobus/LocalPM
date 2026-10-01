"""HEFT_FORWARD_MODEL.md Session 5, item 4: replace std_i(T_i) with a contribution-weighted
spread, add the frozen-vs-refit P_n pair, divide P_n by W^2, and re-score all six real-space
(target, Lambda) configurations at k_fit=0.6.

Contribution-weighted spread: weight each operator's own T_i by its share of the composite power,
`b_i^2 * Pfloor_i(k)` -- an operator with no power (O_lap at low k) cannot move the gate, unlike
the old unweighted std_i(T_i).

Frozen-vs-refit P_n: `P_n_frozen` is the current headline (b_i frozen at the floor-only fit,
applied to both sides). `P_n_refit` additionally fits b_i on the MODEL's own operators AGAINST
THE TRUE (floor) TARGET (`b_i^model_refit = fit_bi_floor_only(d_model_k, d_t_floor_k, ...)`) --
exactly what a real analysis does: calibrate nuisance/bias parameters against real data using
whatever (possibly imperfect) forward model is at hand. `d_g^model_refit = sum_i
b_i^model_refit * d_i^model` is then compared against `d_g^floor` (still using `b_i^floor`, since
the TRUE universe's own calibration doesn't change) via the same sec 5.4.1 formulas, giving
`T_refit`, `r_refit`, `P_n_refit`. `P_n_frozen - P_n_refit` (>=0) is the part a real analysis's own
nuisance-parameter fit would absorb for free; `P_n_refit` itself is what remains even with
model-optimal bias calibration against the truth -- the non-absorbable part. The frozen number
stays the headline throughout (never used for calibration decisions), per sec 0's own rule that a
model-side fit must never define the primary comparison.

W^2 correction: P_n inherits the same null (undeconvolved) TSC window convention confirmed in
H0.8 (every operator field uses the identical deposit, so P_n(k) implicitly carries the SAME
W^2(k) suppression the composite fields do); `1/n_bar` does not (Poisson shot noise from a real
discrete tracer is not itself window-suppressed). The gate's own `P_n/(1/n_bar)` ratio is
therefore inconsistent -- corrected via `P_n(k)/W^2(k) / (1/n_bar)`.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from heft_h0_closure import tsc_window2

LAM_FRACS = [0.5, 0.75, 1.0]
K_FIT = 0.6
NAMES = ops.OPERATOR_NAMES


def advect_for_lambda(q_grid, psi_floor_c, psi_model_c, lam, batch_size):
    delta_L = build_delta_L()
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    res = hc.RES_PARTICLE
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_floor_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_floor[n])) for n in NAMES}
    d_model_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_model[n])) for n in NAMES}
    return d_floor_k, d_model_k


def contribution_weighted_std(op_rows_at_kfit, b_frozen, names):
    """Weighted spread of T_i across operators, weight = b_i^2 * Pfloor_i(k)."""
    Ts = onp.array([op_rows_at_kfit[f"T_{n}"] for n in names])
    weights = onp.array([b_frozen[n] ** 2 * op_rows_at_kfit[f"Pfloor_{n}"] for n in names])
    if weights.sum() <= 0:
        return float(onp.std(Ts))
    w_norm = weights / weights.sum()
    mean_w = onp.sum(w_norm * Ts)
    var_w = onp.sum(w_norm * (Ts - mean_w) ** 2)
    return float(onp.sqrt(var_w)), dict(zip(names, [float(w) for w in w_norm]))


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    W2 = tsc_window2(kx, ky, kz, hc.DX_PART)
    batch_size = res ** 3 // 4

    advected_by_lambda = {}
    for lam_frac in LAM_FRACS:
        lam = lam_frac * hc.K_NYQ_PART
        advected_by_lambda[lam_frac] = advect_for_lambda(q_grid, psi_floor_c, psi_model_c, lam, batch_size)
        print(f"... advected Lambda/k_Nyq={lam_frac}", flush=True)

    results = []
    print(f"\n{'target':12s} {'Lambda':6s} {'|1-T|':>7s} {'Pn/W2/shot':>10s} {'std_w(Ti)':>10s} "
         f"{'Pn_frozen':>10s} {'Pn_refit':>9s} {'absorbable':>10s} {'GATE':>6s}", flush=True)

    for target_name in ("halo_number", "halo_mass"):
        mass_weighted = (target_name == "halo_mass")
        delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                                 mass_weighted=mass_weighted)
        d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())

        for lam_frac in LAM_FRACS:
            d_floor_k, d_model_k = advected_by_lambda[lam_frac]

            # Frozen fit (headline, unchanged from Session 4).
            b_floor = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, K_FIT, NAMES)
            crows_frozen = ht.composite_transfer(d_floor_k, d_model_k, b_floor, kmag, res, hc.BOXSIZE, NAMES)
            row_frozen = ht.nearest_row(crows_frozen, K_FIT)

            # Model-side refit: fit MODEL's own operators against the TRUE (floor) target.
            b_model_refit = ht.fit_bi_floor_only(d_model_k, d_t_floor_k, kmag, K_FIT, NAMES)
            # d_g^model_refit vs d_g^floor (still b_floor on the floor side) -- reuse
            # composite_transfer by passing b_model_refit as the SHARED coefficient dict is wrong
            # (it would apply b_model_refit to BOTH sides); build the two composite fields by hand.
            shape = d_floor_k[NAMES[0]].shape
            dg_floor_bfloor = sum(b_floor[n] * d_floor_k[n] for n in NAMES)
            dg_model_refit = sum(b_model_refit[n] * d_model_k[n] for n in NAMES)
            norm = hc.BOXSIZE ** 3 / res ** 6
            edges = ht.shell_bin_edges(kmag, res)
            idx = ht._bin_index(kmag, edges)
            b_ = int(onp.searchsorted(edges, K_FIT, side="right") - 1)
            sel = idx == b_
            df = dg_floor_bfloor.ravel()[sel]
            dm = dg_model_refit.ravel()[sel]
            P_floor_r = float(onp.mean(onp.abs(df) ** 2)) * norm
            P_model_r = float(onp.mean(onp.abs(dm) ** 2)) * norm
            cross_r = float(onp.mean((dm * onp.conj(df)).real)) * norm
            T_refit = cross_r / P_floor_r if P_floor_r > 0 else onp.nan
            r_refit = cross_r / onp.sqrt(P_floor_r * P_model_r) if P_floor_r > 0 and P_model_r > 0 else onp.nan
            P_n_refit = P_model_r - T_refit ** 2 * P_floor_r

            # Contribution-weighted spread, at k_fit, using the sec 5.4.1 per-operator rows.
            op_rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE, NAMES)
            op_row_kfit = ht.nearest_row(op_rows, K_FIT)
            std_w, weights = contribution_weighted_std(op_row_kfit, b_floor, NAMES)

            w2_at_kfit = float(W2.ravel()[sel].mean())
            one_over_nbar = 1.0 / n_bar
            Pn_over_shot_corrected = (row_frozen["P_n"] / w2_at_kfit) / one_over_nbar
            absorbable = row_frozen["P_n"] - P_n_refit

            dev_T = abs(1 - row_frozen["T"])
            g1 = dev_T <= 0.025
            g2 = Pn_over_shot_corrected <= 0.2
            g3 = std_w <= 0.02
            passed = g1 and g2 and g3

            print(f"{target_name:12s} {lam_frac:<6} {dev_T:7.4f} {Pn_over_shot_corrected:10.4f} "
                 f"{std_w:10.4f} {row_frozen['P_n']:10.2e} {P_n_refit:9.2e} {absorbable:10.2e} "
                 f"{'PASS' if passed else 'FAIL':>6s}", flush=True)

            results.append(dict(target=target_name, lam_frac=lam_frac, k_fit=K_FIT,
                               T_frozen=row_frozen["T"], dev_T=dev_T, r_frozen=row_frozen["r"],
                               P_n_frozen=row_frozen["P_n"], w2_at_kfit=w2_at_kfit,
                               Pn_over_shot_raw=row_frozen["P_n"] * n_bar,
                               Pn_over_shot_corrected=Pn_over_shot_corrected,
                               std_i_Ti_unweighted=op_row_kfit["T_std"], std_i_Ti_weighted=std_w,
                               weights=weights, b_floor=b_floor, b_model_refit=b_model_refit,
                               T_refit=T_refit, r_refit=r_refit, P_n_refit=P_n_refit,
                               absorbable=absorbable, n_bar=n_bar,
                               gate_T=g1, gate_Pn=g2, gate_std=g3, passed=passed))

    with open(hc.RESULTS_DIR / "s5_rescore.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's5_rescore.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
