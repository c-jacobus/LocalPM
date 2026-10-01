"""HEFT_FORWARD_MODEL.md v2 sec 5.4.1 + 5.4.2 + 5.5 + 5.6: the replacement for the retired
`alpha_model/alpha_floor` grid. Real space. Run after heft_h0_closure.py.

Per sec 9 execution order: (2) sec 5.4.1 per-operator T_i/r_i, fit-free, once per Lambda;
(3) sec 5.4.2 composite T/P_n, b_i fit on the FLOOR side only, over the Lambda x k_fit x target
grid; (6) sec 5.6 closure against exp(-k^2 sigma_1^2/2), using the postcollapse sigma_1 (H1).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN

RESULTS = {}
LAM_FRACS = [0.5, 0.75, 1.0]
K_FIT_LIST = [0.3, 0.6, 1.0]
SIGMA1_POSTCOLLAPSE = 0.5991  # H1/Session 3 breakdown table, HEFT_RESULTS.md


def advect_for_lambda(q_grid, psi_floor_c, psi_model_c, lam, batch_size):
    delta_L = build_delta_L()
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, hc.RES_PARTICLE,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, hc.RES_PARTICLE,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = hc.RES_PARTICLE ** 3
    rho_bar_val = n_part / hc.RES_PARTICLE ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_floor_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_floor[n])) for n in ops.OPERATOR_NAMES}
    d_model_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_model[n])) for n in ops.OPERATOR_NAMES}
    return d_floor_k, d_model_k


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
    batch_size = res ** 3 // 4
    names = ops.OPERATOR_NAMES

    # --- sec 5.4.1: per-operator T_i/r_i, once per Lambda (target-independent) ---
    RESULTS["sec_5_4_1"] = {}
    advected_by_lambda = {}
    for lam_frac in LAM_FRACS:
        lam = lam_frac * hc.K_NYQ_PART
        print(f"\n=== sec 5.4.1: Lambda/k_Nyq={lam_frac} ===", flush=True)
        d_floor_k, d_model_k = advect_for_lambda(q_grid, psi_floor_c, psi_model_c, lam, batch_size)
        advected_by_lambda[lam_frac] = (d_floor_k, d_model_k)
        rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE, names)
        for r in rows[::16]:
            print(f"  k={r['k']:.4f} n={r['n_modes']:7d}  T_mean={r['T_mean']:.4f} "
                 f"T_std={r['T_std']:.4f}  " +
                 "  ".join(f"T_{n}={r[f'T_{n}']:.3f}" for n in names), flush=True)
        row06 = ht.nearest_row(rows, 0.6)
        print(f"  at k~0.6: T_mean={row06['T_mean']:.4f}, T_std={row06['T_std']:.4f} "
             f"(gate: std_i(T_i(0.6))<=0.02)", flush=True)
        RESULTS["sec_5_4_1"][lam_frac] = rows

    # --- sec 5.4.2 + 5.5: composite T/r/P_n, b_i fit on FLOOR side only, full grid ---
    RESULTS["sec_5_4_2"] = {}
    for target_name in ("halo_number", "halo_mass"):
        mass_weighted = (target_name == "halo_mass")
        delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                                 mass_weighted=mass_weighted)
        d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
        RESULTS["sec_5_4_2"][target_name] = {}

        for lam_frac in LAM_FRACS:
            d_floor_k, d_model_k = advected_by_lambda[lam_frac]
            RESULTS["sec_5_4_2"][target_name][lam_frac] = {}
            for k_fit in K_FIT_LIST:
                b_frozen = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, k_fit, names)
                crows = ht.composite_transfer(d_floor_k, d_model_k, b_frozen, kmag, res,
                                              hc.BOXSIZE, names)
                one_over_nbar = 1.0 / n_bar
                row_gate = ht.nearest_row(crows, k_fit)
                op_rows = RESULTS["sec_5_4_1"][lam_frac]
                std_gate = ht.nearest_row(op_rows, k_fit)["T_std"]

                dev_T = abs(1 - row_gate["T"])
                Pn_over_shot = row_gate["P_n"] * n_bar
                print(f"target={target_name:11s} Lambda/k_Nyq={lam_frac} k_fit={k_fit}: "
                     f"b_frozen={ {k: round(v,4) for k,v in b_frozen.items()} }  "
                     f"T({row_gate['k']:.3f})={row_gate['T']:.4f} (|1-T|={dev_T:.4f})  "
                     f"r={row_gate['r']:.4f}  P_n/n_bar^-1={Pn_over_shot:.4f}  "
                     f"std_i(T_i)={std_gate:.4f}", flush=True)

                RESULTS["sec_5_4_2"][target_name][lam_frac][k_fit] = dict(
                    b_frozen=b_frozen, n_bar=n_bar, rows=crows,
                    at_kfit=dict(k=row_gate["k"], T=row_gate["T"], r=row_gate["r"],
                                P_n=row_gate["P_n"], P_n_over_shot=Pn_over_shot,
                                dev_T=dev_T, std_i_Ti=std_gate))

    # --- Real-space acceptance gate at k_fit=0.6 ---
    print("\n=== Real-space acceptance gate at k_fit=0.6: |1-T|<=0.025, "
         "P_n<=0.2/n_bar, std_i(T_i)<=0.02 ===", flush=True)
    gate_summary = []
    for target_name in ("halo_number", "halo_mass"):
        for lam_frac in LAM_FRACS:
            at = RESULTS["sec_5_4_2"][target_name][lam_frac][0.6]["at_kfit"]
            g1 = at["dev_T"] <= 0.025
            g2 = at["P_n_over_shot"] <= 0.2
            g3 = at["std_i_Ti"] <= 0.02
            passed = g1 and g2 and g3
            print(f"  {target_name:11s} Lambda/k_Nyq={lam_frac}: |1-T|={at['dev_T']:.4f} "
                 f"({'OK' if g1 else 'FAIL'})  P_n/shot={at['P_n_over_shot']:.4f} "
                 f"({'OK' if g2 else 'FAIL'})  std_i(T_i)={at['std_i_Ti']:.4f} "
                 f"({'OK' if g3 else 'FAIL'})  -> {'PASS' if passed else 'FAIL'}", flush=True)
            gate_summary.append(dict(target=target_name, lam_frac=lam_frac, **at, passed=passed))
    RESULTS["gate_summary_kfit0p6"] = gate_summary

    # --- sec 5.6: closure against exp(-k^2 sigma_1^2/2), postcollapse sigma_1 ---
    print(f"\n=== sec 5.6: closure vs exp(-k^2 sigma_1^2/2), sigma_1={SIGMA1_POSTCOLLAPSE} "
         f"(postcollapse) -- CAVEAT: H0.9 did not cleanly PASS (O_lap/O_delta low-k deviation, "
         f"see heft_h0_closure.py); reported anyway per sec 12's transparency rule, with this "
         f"caveat attached ===", flush=True)
    closure_rows = []
    for target_name in ("halo_number",):
        for lam_frac in [0.75]:
            crows = RESULTS["sec_5_4_2"][target_name][lam_frac][0.6]["rows"]
            for r in crows:
                pred = float(onp.exp(-r["k"] ** 2 * SIGMA1_POSTCOLLAPSE ** 2 / 2))
                closure_rows.append(dict(k=r["k"], T_measured=r["T"], T_predicted=pred))
            for r in closure_rows[::8]:
                print(f"  k={r['k']:.4f}  T_measured={r['T_measured']:.4f}  "
                     f"T_predicted(smearing)={r['T_predicted']:.4f}", flush=True)
    RESULTS["sec_5_6_closure"] = closure_rows

    with open(hc.RESULTS_DIR / "h3_transfer_grid.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h3_transfer_grid.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
