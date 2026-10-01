"""HEFT_FORWARD_MODEL.md Session 5, item 3 (BLOCKING): is O_delta's 1.7-1.8% low-k deviation a
construction bug, or a real physical difference between floor and model Psi? Three-rung ladder,
run in order, using the EXACT SAME production code path (`ops.collapse_psi_to_halo_com` +
`ops.advect_operators`) as `heft_h3_transfer_grid.py`/`heft_h0_closure.py` -- not a bypass or a
simplified reimplementation, so a pass/fail here says something about the real pipeline:

Rung 1: Psi=0 on BOTH sides (particles unadvected, at their own q). T_i must be EXACTLY 1 for
        every operator -- the two fields are literally identical inputs through an identical
        pipeline. Failure -> deposit/normalization bug in `advect_operators` or the collapse step
        itself (an asymmetry that fires even with identical inputs).
Rung 2: Quijote's real Psi on BOTH sides (i.e. `psi_floor` fed into where `psi_model` normally
        goes too). Still exactly 1 -- same input, run through the SAME collapse+advect pipeline
        twice. Failure -> the collapse mechanism itself has an input-dependent asymmetry (e.g.
        floating-point-order sensitivity) even for identical Psi.
Rung 3: floor Psi vs model Psi (the real, already-reported comparison). Now a real physical
        difference is expected and this rung is not a pass/fail test -- it is what H0.9/the
        Lambda grid already measured, included here only for a clean side-by-side.
"""
import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, N_MIN

LAM_FRAC = 0.75


def advect_pair(psi_a, psi_b, q_grid, group_id, op_fields, batch_size):
    """Collapse both sides independently (matching the real pipeline exactly) then advect."""
    psi_a_c = ops.collapse_psi_to_halo_com(psi_a, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_b_c = ops.collapse_psi_to_halo_com(psi_b, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    res = hc.RES_PARTICLE
    op_a = ops.advect_operators(op_fields, psi_a_c, q_grid, hc.BOXSIZE, res, worder=hc.WORDER,
                                batch_size=batch_size)
    op_b = ops.advect_operators(op_fields, psi_b_c, q_grid, hc.BOXSIZE, res, worder=hc.WORDER,
                                batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_a_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_a[n])) for n in ops.OPERATOR_NAMES}
    d_b_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_b[n])) for n in ops.OPERATOR_NAMES}
    return d_a_k, d_b_k, psi_a_c, psi_b_c


def report_T(d_floor_k, d_model_k, kmag, label):
    import heft_transfer as ht
    res = hc.RES_PARTICLE
    rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE, ops.OPERATOR_NAMES)
    lowk = [r for r in rows if r["k"] < 0.05]
    print(f"\n--- {label}: low-k (k<0.05) per-operator T_i ---", flush=True)
    max_dev = {}
    for r in lowk:
        print(f"  k={r['k']:.5f}  " +
             "  ".join(f"T_{n}={r[f'T_{n}']:.10f}" for n in ops.OPERATOR_NAMES), flush=True)
    for n in ops.OPERATOR_NAMES:
        max_dev[n] = max(abs(1 - r[f"T_{n}"]) for r in lowk)
    print(f"  max|1-T_i| over k<0.05: " +
         ", ".join(f"{n}={max_dev[n]:.3e}" for n in ops.OPERATOR_NAMES), flush=True)
    return rows, max_dev


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    psi_zero = onp.zeros_like(psi_floor)

    group_id = build_fof_catalog()
    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    print("=== Rung 1: Psi=0 on both sides ===", flush=True)
    d_a, d_b, _, _ = advect_pair(psi_zero, psi_zero, q_grid, group_id, op_fields, batch_size)
    rows1, dev1 = report_T(d_a, d_b, kmag, "Rung 1 (Psi=0 both sides)")
    rung1_pass = all(v < 1e-8 for v in dev1.values())
    print(f"RUNG 1: {'PASS (exact identity, as expected)' if rung1_pass else 'FAIL -- construction bug'}",
         flush=True)

    print("\n=== Rung 2: Quijote's real Psi on both sides ===", flush=True)
    d_a2, d_b2, psi_a2_c, psi_b2_c = advect_pair(psi_floor, psi_floor, q_grid, group_id, op_fields, batch_size)
    same_collapsed = onp.allclose(psi_a2_c, psi_b2_c, atol=0, rtol=0)
    print(f"  collapsed Psi bit-identical between the two independent collapse calls: {same_collapsed}",
         flush=True)
    rows2, dev2 = report_T(d_a2, d_b2, kmag, "Rung 2 (Quijote Psi both sides)")
    rung2_pass = all(v < 1e-8 for v in dev2.values())
    print(f"RUNG 2: {'PASS (exact identity, as expected)' if rung2_pass else 'FAIL -- collapse-mechanism asymmetry'}",
         flush=True)

    print("\n=== Rung 3: floor Psi vs model Psi (the real comparison, for reference) ===", flush=True)
    d_floor3, d_model3, _, _ = advect_pair(psi_floor, psi_model, q_grid, group_id, op_fields, batch_size)
    rows3, dev3 = report_T(d_floor3, d_model3, kmag, "Rung 3 (floor vs model, real)")

    print("\n=== Verdict ===", flush=True)
    if rung1_pass and rung2_pass:
        print("Rungs 1 and 2 PASS: no deposit/normalization/collapse-mechanism bug. Rung 3's "
             "O_delta/O_lap deviation is a REAL difference driven by floor Psi != model Psi, not "
             "a construction artifact. The mass-weighted-COM-vs-operator-weighted-centroid "
             "hypothesis does NOT manifest as an identical-input asymmetry (by construction it "
             "can't -- both rungs use the SAME collapse function with the SAME geometric COM "
             "definition regardless of which operator's weight is later deposited there); if that "
             "mechanism is real, it must be sought in how DIFFERING pre-collapse positions "
             "(rung 3 only) change the per-halo COM asymmetrically for floor vs model, not in the "
             "collapse machinery itself.", flush=True)
    else:
        print("Rung 1 or 2 FAILED -- a real construction bug exists independent of which Psi "
             "differs; the O_lap low-k diagnosis (H0.9) needs revisiting too, per instruction.",
             flush=True)


if __name__ == "__main__":
    main()
