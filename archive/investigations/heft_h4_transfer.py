"""HEFT_FORWARD_MODEL.md v2 sec 6.2: the 2x2 experiment, now with T_i(k)/T(k) instead of the
retired `alpha_ratio` -- computed for EVERY pair, not just floor-vs-model, per the explicit
instruction that Session 3 only ran floor-vs-model, which is why the differentiator question
stayed open. `Lambda=0.75*k_Nyq`, `k_fit=0.4` (sec 6.4's own redshift-space gate value),
`halo_number` target.

b_i is fit ONCE, on H4a (the true floor) only, against H4a's own target (built from H4a's own
Psi_s) -- then the SAME frozen b_i builds the composite field for ALL FIVE rows, so every pairwise
composite T(k)/r(k)/P_n(k) below uses IDENTICAL coefficients (sec 5.4.2's "same b_i, NOT refit"
rule, generalized: refitting per pair would reintroduce exactly the blindness that retired
`alpha_ratio`).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from heft_h4_rsd import build_psi_s

RESULTS = {}
LAM_FRAC = 0.75
K_FIT = 0.4

PAIRS = [
    ("H4a", "H4b"),   # overall model fidelity in redshift space
    ("H4a", "H4c1"),  # floor vs position-only-swapped
    ("H4a", "H4c2"),  # floor vs velocity-only-swapped
    ("H4a", "H4d"),   # floor vs Zel'dovich-velocity baseline
    ("H4c1", "H4c2"), # position error vs velocity error, isolated (attribution)
    ("H4b", "H4d"),   # differentiator: exact nonlinear velocity vs Zel'dovich
]


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = build_fof_catalog()

    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    v_hyppm = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)
    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)

    gp_grid = hc.load_gp_grid().astype(onp.float64)
    v_za = hc.pi_to_velocity(gp_grid, hc.A_END, cosmo)

    print("CHEFT collapse: Psi/v to halo COM/mean, both sides, before Psi_s.", flush=True)
    psi_hyppm_c = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_quijote_c = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    v_hyppm_c = ops.collapse_velocity_to_halo_mean(v_hyppm, group_id, n_min=N_MIN)
    v_quijote_c = ops.collapse_velocity_to_halo_mean(v_quijote, group_id, n_min=N_MIN)
    v_za_c = ops.collapse_velocity_to_halo_mean(v_za, group_id, n_min=N_MIN)

    rows_def = {
        "H4a": (psi_quijote_c, v_quijote_c),
        "H4b": (psi_hyppm_c, v_hyppm_c),
        "H4c1": (psi_hyppm_c, v_quijote_c),
        "H4c2": (psi_quijote_c, v_hyppm_c),
        "H4d": (psi_quijote_c, v_za_c),
    }

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3
    batch_size = n_part // 4

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    names = ops.OPERATOR_NAMES

    d_i_k_by_row = {}
    n_bar_a = None
    d_t_a_k = None
    for name, (psi, v) in rows_def.items():
        psi_s = build_psi_s(psi, v, cosmo)
        op_advected = ops.advect_operators(op_fields, psi_s, q_grid, hc.BOXSIZE, res,
                                           worder=hc.WORDER, batch_size=batch_size)
        d_i_k_by_row[name] = {n: onp.fft.rfftn(to_contrast_and_meansub(op_advected[n])) for n in names}
        print(f"... advected operators for {name}", flush=True)
        if name == "H4a":
            delta_t_a, n_bar_a = build_halo_target(group_id, q_grid, psi_s, n_min=N_MIN,
                                                    mass_weighted=False)
            d_t_a_k = onp.fft.rfftn(delta_t_a - delta_t_a.mean())

    # b_i fit ONCE, on H4a (true floor) only.
    b_frozen = ht.fit_bi_floor_only(d_i_k_by_row["H4a"], d_t_a_k, kmag, K_FIT, names)
    print(f"\nb_i^floor (fit on H4a only, k_fit={K_FIT}): "
         f"{ {k: round(v,4) for k,v in b_frozen.items()} }", flush=True)

    out = {"lambda_frac": LAM_FRAC, "k_fit": K_FIT, "b_frozen": b_frozen, "n_bar": n_bar_a,
          "pairs": {}}

    for (X, Y) in PAIRS:
        pair_label = f"{X}_vs_{Y}"
        print(f"\n=== pair {pair_label} ===", flush=True)
        d_X = d_i_k_by_row[X]
        d_Y = d_i_k_by_row[Y]
        op_rows = ht.per_operator_transfer(d_X, d_Y, kmag, res, hc.BOXSIZE, names)
        crows = ht.composite_transfer(d_X, d_Y, b_frozen, kmag, res, hc.BOXSIZE, names)

        # H0.9-style closure gate at low k for this pair.
        lowk = [r for r in op_rows if r["k"] < 0.05]
        worst_by_op = {n: float(max(abs(1 - r[f"T_{n}"]) for r in lowk)) for n in names}
        gate_pass = all(v <= 0.005 for v in worst_by_op.values())
        print(f"  closure (k<0.05): worst |1-T_i| = " +
             ", ".join(f"{n}={worst_by_op[n]:.4f}" for n in names) +
             f"  -> {'PASS' if gate_pass else 'FAIL'}", flush=True)

        row_gate = ht.nearest_row(crows, K_FIT)
        std_gate = ht.nearest_row(op_rows, K_FIT)["T_std"]
        dev_T = abs(1 - row_gate["T"])
        Pn_over_shot = row_gate["P_n"] * n_bar_a
        print(f"  at k_fit={K_FIT}: T={row_gate['T']:.4f} (|1-T|={dev_T:.4f})  "
             f"r={row_gate['r']:.4f}  P_n/shot={Pn_over_shot:.4f}  std_i(T_i)={std_gate:.4f}",
             flush=True)

        # Redshift-space gate (sec 6.4): |1-T|<=0.05, P_n<=0.3/n_bar, std_i(T_i)<=0.04.
        g1, g2, g3 = dev_T <= 0.05, Pn_over_shot <= 0.3, std_gate <= 0.04
        rsd_gate_pass = g1 and g2 and g3
        print(f"  RSD gate (k_fit=0.4): |1-T|<=0.05:{'OK' if g1 else 'FAIL'}  "
             f"P_n<=0.3/nbar:{'OK' if g2 else 'FAIL'}  std_i<=0.04:{'OK' if g3 else 'FAIL'}  "
             f"-> {'PASS' if rsd_gate_pass else 'FAIL'}", flush=True)

        out["pairs"][pair_label] = dict(
            closure_worst_by_op=worst_by_op, closure_gate_pass=gate_pass,
            op_rows=op_rows, composite_rows=crows,
            at_kfit=dict(k=row_gate["k"], T=row_gate["T"], r=row_gate["r"], P_n=row_gate["P_n"],
                        P_n_over_shot=Pn_over_shot, dev_T=dev_T, std_i_Ti=std_gate),
            rsd_gate_pass=rsd_gate_pass)

    with open(hc.RESULTS_DIR / "h4_transfer.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h4_transfer.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
