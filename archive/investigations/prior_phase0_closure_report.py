"""LOCAL_PRIOR_PHASE0_CLOSURE.md sec 5/6: full diagnostic report for the joint LP fit
(prior_phase0_closure_fit.py) -- P2 (LP feasibility/conditioning), P3 (headline number, train and
validate), P5 (e1-only control), P9 (train/validate gap), P10 (full-BZ safeguards + worst-point
classification), P11 (cross-level cancellation check).
"""
import time

import numpy as onp

import prior_symbol_fit as P
from prior_phase0_closure_fit import (build_sample, build_joint_design, band_tol, solve_joint_lp,
                                      evaluate, K_SPLIT, TOL_MIN, EPS_POS, C_MAX, LEVELS,
                                      enumerate_monomials, level_design)
from prior_phase0_closure_filter import H3D


def enumerate_e1_only(d_max):
    return [(a, 0, 0) for a in range(d_max + 1)]


def band_report(kmag, ratio, label):
    bands = [("k<=0.3", kmag <= 0.3, 1e-3), ("0.3<k<=0.6", (kmag > 0.3) & (kmag <= 0.6), 1e-2),
            ("0.6<k<=Nyq", kmag > 0.6, 1e-1)]
    for name, m, tol in bands:
        if m.sum() == 0:
            continue
        r = onp.max(onp.abs(ratio[m] - 1.0))
        print(f"    [{label}] {name}: max|resid|={r:.4e}  tol={tol:.1e}  pass={r < tol}",
             flush=True)


def classify_point(kx, ky, kz, dx_fine):
    ux, uy, uz = onp.abs(kx) * dx_fine / 2.0, onp.abs(ky) * dx_fine / 2.0, onp.abs(kz) * dx_fine / 2.0
    s = onp.sort(onp.array([onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2]))[::-1]
    n_zero = int(onp.sum(s < 1e-9))
    if n_zero >= 2:
        loc = "axis"
    elif n_zero == 1:
        loc = "face"
    else:
        loc = "generic"
    near_nyq = s[0] > 0.999
    return loc, s, near_nyq


def fit_and_report(degrees, label, monomial_fn=None, n_radial=60, n_angular=100,
                   c_max_level=5.0, l1_lambda=0.0):
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz, kmag = build_sample(n_radial=n_radial, n_angular=n_angular)
    target = 1.0 / p_target_fn(kmag)
    tol = band_tol(kmag)
    design, slices, feats = build_joint_design(kx, ky, kz, kmag, degrees, monomial_fn=monomial_fn)
    n_params = design.shape[1]
    print(f"[{label}] sample n_rows={kmag.size} n_params={n_params} degrees={degrees}, "
         f"{time.time() - t0:.1f}s", flush=True)

    c, res, rank, S = solve_joint_lp(design, target, tol, slices=slices, c_max_level=c_max_level,
                                     l1_lambda=l1_lambda)
    cond = S[0] / S[rank - 1] if rank > 0 else float("inf")
    if c is None or not res.success:
        print(f"[{label}] LP FAILED: status={res.status} {res.message}", flush=True)
        return None

    Q = evaluate(design, c)
    ratio = Q / target
    t_val = float(onp.max(onp.abs(ratio - 1.0) / (tol / TOL_MIN)))
    lp_t = float(res.x[rank])
    print(f"[{label}] LP status={res.status} rank={rank}/{n_params} cond={cond:.3e} "
         f"LP_own_t={lp_t:.4e}  recomputed_t={t_val:.4e}  (should match -- cross-check)  "
         f"{time.time() - t0:.1f}s", flush=True)
    assert abs(lp_t - t_val) < 1e-2 * max(1.0, lp_t), (
        f"LP's own t ({lp_t}) does not match design@c-recomputed t ({t_val}) -- coefficient "
        f"recovery bug, do not trust this fit")
    band_report(kmag, ratio, f"{label} TRAIN")

    n_pos_viol = int(onp.sum(Q < EPS_POS * target * (1 - 1e-9)))
    n_bound_viol = int(onp.sum(ratio > C_MAX * (1 + 1e-9)))
    print(f"[{label}] positivity violations={n_pos_viol}/{kmag.size}  "
         f"bounding violations={n_bound_viol}/{kmag.size}  Q range=[{Q.min():.4e},{Q.max():.4e}]",
         flush=True)

    # --- P9: validate on an INDEPENDENT, denser sample ---
    kxv, kyv, kzv, kmagv = build_sample(n_radial=n_radial + 13, n_angular=n_angular + 27)
    targetv = 1.0 / p_target_fn(kmagv)
    tolv = band_tol(kmagv)
    designv, _, _ = build_joint_design(kxv, kyv, kzv, kmagv, degrees, monomial_fn=monomial_fn)
    Qv = evaluate(designv, c)
    ratiov = Qv / targetv
    t_val_v = float(onp.max(onp.abs(ratiov - 1.0) / (tolv / TOL_MIN)))
    print(f"[{label}] VALIDATE (independent denser sample, n={kmagv.size}): "
         f"achieved_t={t_val_v:.4e}  gap(validate/train)={t_val_v / max(t_val, 1e-300):.2f}x",
         flush=True)
    band_report(kmagv, ratiov, f"{label} VALIDATE")

    idx = int(onp.argmax(onp.abs(ratiov - 1.0) / (tolv / TOL_MIN)))
    loc, s_sorted, near_nyq = classify_point(kxv[idx], kyv[idx], kzv[idx], P.DX)
    print(f"[{label}] worst point (validate): k={kmagv[idx]:.4f} s_sorted={s_sorted} "
         f"locus={loc} near_s1={near_nyq}", flush=True)

    print(f"[{label}] full-sample Q range=[{onp.concatenate([Q, Qv]).min():.4e},"
         f"{onp.concatenate([Q, Qv]).max():.4e}] (safeguard: should stay positive, bounded)",
         flush=True)

    # --- P11: cross-level cancellation check, on the validation sample ---
    mf = monomial_fn if monomial_fn is not None else enumerate_monomials
    max_cancel = 0.0
    off = 0
    per_level_contrib = {}
    for (name, F, hw), d_l in zip(LEVELS, degrees):
        monos = mf(d_l)
        n_l = len(monos)
        c_l = c[off:off + n_l]
        dx_l = F * P.DX
        design_l, _ = level_design(kxv, kyv, kzv, dx_l, monos)
        if F == 1:
            M_l = onp.ones_like(kmagv)
        else:
            M_l = H3D(kxv, kyv, kzv, F, hw, P.DX) ** 2
        contrib = M_l * (design_l @ c_l)
        per_level_contrib[name] = contrib
        off += n_l
    assert off == len(c), f"P11 column bookkeeping mismatch: consumed {off}, c has {len(c)}"
    for name, contrib in per_level_contrib.items():
        ratio_contrib = onp.abs(contrib) / onp.abs(Qv)
        max_cancel = max(max_cancel, float(onp.max(ratio_contrib)))
        print(f"    [{label}] level={name}: max|M_l*Q_l|/|Q_diag| = {onp.max(ratio_contrib):.3f}",
             flush=True)
    print(f"[{label}] P11 cancellation check: max={max_cancel:.3f}  pass(<~3)={max_cancel < 3}",
         flush=True)

    print(f"[{label}] total wall time: {time.time() - t0:.1f}s\n", flush=True)
    return {"c": c, "t_train": t_val, "t_validate": t_val_v, "rank": rank, "cond": cond,
           "n_params": n_params, "max_cancel": max_cancel}


def main():
    print("=== P3 headline: joint fit, (e1,e2,e3) basis, degree 14 per level ===", flush=True)
    fit_and_report([14, 14, 14], "joint-e1e2e3-d14")

    print("=== P5 control: e1-ONLY per level (should reproduce the ~1.1-1.4% floor) ===",
         flush=True)
    fit_and_report([40, 20, 40], "e1-only-control", monomial_fn=enumerate_e1_only)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
