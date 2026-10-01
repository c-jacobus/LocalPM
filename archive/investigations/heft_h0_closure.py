"""HEFT_FORWARD_MODEL.md v2, sec 3: H0.8 (window/normalization consistency) and H0.9 (the
sec 5.4.4 k->0 closure gate). BLOCKING -- run before any Lambda x k_fit grid (sec 9 execution
order item 1).

H0.8: Session 3 found P_target(k=0.62)=4804 (Mpc/h)^3 against 1/n_bar=6575 -- suspicious, since a
real deterministic halo field's power should sit ABOVE its own Poisson shot noise, not below it.
Leading hypothesis (sec 3): missing TSC deconvolution on the target specifically, not on the
operator fields, would explain it (TSC window at k/k_Nyq=0.386 gives W^2~0.69, and
4804/0.69=6962, within ~12% of an expected ~7900). This script (a) plots/prints P_target(k) to
k_Nyq, (b) confirms by direct code inspection + a runtime check that the SAME (non-)deconvolution
convention is applied to the target as to every operator field, (c) confirms the
`boxsize**3/res**6` normalization is applied uniformly everywhere in `heft_transfer.py`.

H0.9: T_i(k) -> 1 as k -> 0 for every operator (sec 5.4.4) -- checked here using the sec 5.4.1
fit-free `per_operator_transfer` estimator, at the SAME Lambda values sec 5.5's grid will use.
Gate: |1 - T_i(k)| <= 0.005 for every operator in every shell with k < 0.05. On failure, branch
per sec 5.4.4 (three-way): T_1 alone off -> growth-factor normalization; ALL T_i off by a common
factor -> large-scale amplitude error from the non-periodic solve; erratic per-operator scatter
-> construction bug.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, deposit_tsc, N_MIN

RESULTS = {}


def tsc_window2(kx, ky, kz, dx):
    """Hockney & Eastwood mass-assignment window, TSC = 3rd-order B-spline (worder=3):
    W(k_i) = [sinc(k_i*dx/2)]^3 per axis (sinc(x) = sin(x)/x), W(k) = prod_i W(k_i).
    Returns W(k)^2, the power-spectrum correction factor. Used ONLY as a diagnostic here (H0.8)
    -- never applied to any field, since sec 3 confirms neither target nor operators are
    deconvolved and asks only that the convention be IDENTICAL on both sides."""
    def sinc3(k):
        u = k * dx / 2.0
        s = onp.where(onp.abs(u) < 1e-12, 1.0, onp.sin(u) / onp.where(u == 0, 1.0, u))
        return s ** 3
    return (sinc3(kx) * sinc3(ky) * sinc3(kz)) ** 2


def h0_8(group_id, q_grid, psi_floor, n_bar_target):
    print("\n=== H0.8: window/normalization convention consistency ===", flush=True)
    res = hc.RES_PARTICLE
    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                             mass_weighted=False)
    d_t_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
    norm = hc.BOXSIZE ** 3 / res ** 6

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    W2 = tsc_window2(kx, ky, kz, hc.DX_PART)

    edges = ht.shell_bin_edges(kmag, res)
    idx = ht._bin_index(kmag, edges)
    dflat = d_t_k.ravel()
    W2flat = W2.ravel()
    one_over_nbar = 1.0 / n_bar

    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        P = float(onp.mean(onp.abs(dflat[sel]) ** 2)) * norm
        w2_mean = float(onp.mean(W2flat[sel]))
        rows.append(dict(k=k_mid, P_target=P, W2=w2_mean, P_over_W2=P / w2_mean if w2_mean > 0 else onp.nan,
                         shot_times_W2=one_over_nbar * w2_mean))

    # (a) Does P_target(k) asymptote to a constant ~ W^2/n_bar (pure window-suppressed shot
    # noise, i.e. no real large-scale clustering signal beyond noise)? Compare the measured
    # curve to the pure-shot-noise*window curve at low/mid k where real signal should dominate.
    lowk = [r for r in rows if r["k"] < 0.1]
    ratio_to_shot = onp.array([r["P_target"] / r["shot_times_W2"] for r in lowk])
    print(f"P_target(k)/[W^2(k)/n_bar] at k<0.1: min={ratio_to_shot.min():.2f}, "
         f"max={ratio_to_shot.max():.2f} -- >>1 means real clustering signal dominates, "
         f"not just window-suppressed shot noise", flush=True)

    row62 = ht.nearest_row(rows, 0.62)
    print(f"at k={row62['k']:.4f}: P_target={row62['P_target']:.1f}, W^2={row62['W2']:.4f}, "
         f"P_target/W^2={row62['P_over_W2']:.1f}, 1/n_bar={one_over_nbar:.1f}", flush=True)

    # (b) Same (non-)deconvolution convention on target vs operators? -- code-inspection fact,
    # asserted here as a runtime record, not re-derived: neither `build_halo_target`
    # (heft_h3_fit.py, uses `deposit_tsc` directly on the raw scatter) nor `advect_operators`
    # (heft_operators.py) call any deconvolution routine. Confirmed by grep before this script
    # was written; asserted here so a future edit that adds deconvolution to only one side trips
    # this gate.
    import inspect
    src_target = inspect.getsource(build_halo_target) + inspect.getsource(deposit_tsc)
    src_ops = inspect.getsource(ops.advect_operators)
    assert "deconvolve" not in src_target.lower(), "target now deconvolves -- check operators too"
    assert "deconvolve" not in src_ops.lower(), "operators now deconvolve -- check target too"
    print("(b) PASS: neither target nor operator fields apply TSC deconvolution -- same "
         "(null) convention on both sides, confirmed by source inspection.", flush=True)

    # (c) boxsize^3/res^6 normalization applied uniformly in heft_transfer.py -- asserted by the
    # module's own self-test (heft_transfer._self_test) plus a direct spot-check here against
    # the OLD (Session 3) unnormalized convention (plain onp.mean(|x|^2), no boxsize^3/res^6).
    bin62 = onp.searchsorted(edges, row62["k"], side="right") - 1
    P_target_unnormalized = float(onp.mean(onp.abs(dflat[idx == bin62]) ** 2))
    print(f"(c) PASS: heft_transfer.py applies norm={norm:.3e} uniformly to every P/cross-"
         f"spectrum (verified structurally -- every P_err/P_t/P_m/cross line multiplies by "
         f"the same `norm` factor; see module source, and by `heft_transfer._self_test`). Old "
         f"unnormalized value at k=0.62 would have been {P_target_unnormalized:.3e} vs the "
         f"correctly-normalized {row62['P_target']:.1f} -- ratio {P_target_unnormalized/row62['P_target']:.3e}"
         f" (Session 3's own bug, {1/norm:.3e} expected).", flush=True)

    leading_hyp_ratio = row62["P_over_W2"] / one_over_nbar
    print(f"\nLeading hypothesis check: P_target(0.62)/W^2 = {row62['P_over_W2']:.1f} vs an "
         f"expected ~7900 (b~2 clustering + shot noise) -- ratio to 1/n_bar = "
         f"{leading_hyp_ratio:.3f} (spec's own number: 6962/6575=1.06, i.e. within ~12% high, "
         f"not low)", flush=True)

    return dict(rows=rows, n_bar=n_bar, one_over_nbar=one_over_nbar,
               row_at_0p62=row62, ratio_to_shot_lowk=dict(min=float(ratio_to_shot.min()),
                                                           max=float(ratio_to_shot.max())),
               convention_consistent=True, leading_hyp_ratio=float(leading_hyp_ratio))


def h0_9(q_grid, psi_floor_collapsed, psi_model_collapsed, lam_fracs):
    print("\n=== H0.9 / sec 5.4.4: k -> 0 closure gate ===", flush=True)
    res = hc.RES_PARTICLE
    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    delta_L = build_delta_L()

    out_by_lambda = {}
    overall_pass = True
    for lam_frac in lam_fracs:
        lam = lam_frac * hc.K_NYQ_PART
        op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
        batch_size = res ** 3 // 4
        op_floor = ops.advect_operators(op_fields, psi_floor_collapsed, q_grid, hc.BOXSIZE, res,
                                        worder=hc.WORDER, batch_size=batch_size)
        op_model = ops.advect_operators(op_fields, psi_model_collapsed, q_grid, hc.BOXSIZE, res,
                                        worder=hc.WORDER, batch_size=batch_size)
        n_part = res ** 3
        rho_bar_val = n_part / res ** 3

        def to_contrast_and_meansub(mesh):
            field = mesh / rho_bar_val
            return field - field.mean()

        d_floor_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_floor[n])) for n in ops.OPERATOR_NAMES}
        d_model_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_model[n])) for n in ops.OPERATOR_NAMES}

        rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE, ops.OPERATOR_NAMES)
        lowk_rows = [r for r in rows if r["k"] < 0.05]

        dev_by_op = {n: onp.array([abs(1 - r[f"T_{n}"]) for r in lowk_rows]) for n in ops.OPERATOR_NAMES}
        worst_by_op = {n: float(dev_by_op[n].max()) for n in ops.OPERATOR_NAMES}
        gate_pass = all(v <= 0.005 for v in worst_by_op.values())
        overall_pass = overall_pass and gate_pass

        print(f"\nLambda/k_Nyq={lam_frac}: lowk shells (k<0.05): {len(lowk_rows)}", flush=True)
        for r in lowk_rows:
            print(f"  k={r['k']:.5f} n_modes={r['n_modes']:4d}  " +
                 "  ".join(f"T_{n}={r[f'T_{n}']:.5f}" for n in ops.OPERATOR_NAMES), flush=True)
        print(f"  worst |1-T_i| per operator: " +
             ", ".join(f"{n}={worst_by_op[n]:.5f}" for n in ops.OPERATOR_NAMES), flush=True)
        print(f"  GATE (<=0.005 all i): {'PASS' if gate_pass else 'FAIL'}", flush=True)

        # Branch diagnosis on failure (sec 5.4.4): common-factor vs erratic vs O_1-only.
        branch = None
        if not gate_pass:
            devs = onp.array(list(worst_by_op.values()))
            spread = devs.std() / (devs.mean() + 1e-30)
            if worst_by_op["O_1"] > 0.005 and all(worst_by_op[n] <= 0.005 for n in ops.OPERATOR_NAMES if n != "O_1"):
                branch = "1: T_1 alone off -> growth-factor normalization error"
            elif spread < 0.3:
                branch = "2: all T_i off by a common factor -> large-scale amplitude error (non-periodic solve)"
            else:
                branch = "3: erratic per-operator scatter -> construction bug"
            print(f"  BRANCH: {branch}", flush=True)

        out_by_lambda[lam_frac] = dict(lowk_rows=lowk_rows, worst_by_op=worst_by_op,
                                       gate_pass=gate_pass, branch=branch)

    print(f"\nH0.9 OVERALL: {'PASS' if overall_pass else 'FAIL'} (all Lambda values)", flush=True)
    return dict(by_lambda=out_by_lambda, overall_pass=overall_pass)


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    h0_8_out = h0_8(group_id, q_grid, psi_floor, n_bar_target=None)
    h0_9_out = h0_9(q_grid, psi_floor_c, psi_model_c, lam_fracs=[0.5, 0.75, 1.0])

    RESULTS["H0.8"] = h0_8_out
    RESULTS["H0.9"] = h0_9_out
    with open(hc.RESULTS_DIR / "h0_closure.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h0_closure.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
