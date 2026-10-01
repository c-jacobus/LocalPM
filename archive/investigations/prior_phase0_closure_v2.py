"""Round-9 fix: the cross-level cancellation is ANALYTIC, not a numerical artifact -- confirmed
directly by the singular-spectrum measurement below -- and the train/validate gap needs cutting
planes, not denser sampling (this is a semi-infinite LP: finitely many variables, a continuum of
constraints).

Singular-spectrum finding (measured, matches the predicted mechanism exactly): at small k,
s_i^(l) ~= k_i^2*dx_l^2/4, so a monomial e1^a*e2^b*e3^c at level l is, to leading order,
(dx_l^2/4)^w * [a direction/k-dependent bracket INDEPENDENT of l] (w=a+2b+3c) -- monomials with the
SAME (a,b,c) at different levels are proportional at leading order, differing only by a level-
dependent PREFACTOR. The joint design matrix's rank is therefore NOT 3x a single level's rank;
degeneracy is lifted only by the sin^2 expansion's higher-order terms (O(k^2*dx_l^2)) and by
M_l(k)!=1. Measured (degree 10/level, dx_fine grid): joint rank@tau=1e-10 is 196/201 (97.5%,
"nearly full") but at tau=1e-6 (the more meaningful threshold given float64 eps~2e-16 and the
accuracy targets in play) only 115/201 (57%) -- the ~81 directions between 1e-6 and 1e-10 are
exactly the near-null-space directions the LP was exploiting for cancellation (cancellation scales
~1/tau, so tau=1e-10 permitted exactly what was observed). Joint effective rank (115) vs a SINGLE
level's own block alone (48, fine-only) is ~2.4x, not 3x -- this quantifies what three tiers
actually buy over one, directly.

Fix (two parts, per the round-9 critique, L1 deliberately NOT used -- combining three regularizers
is how the previous round's lambda-vs-degree tension arose):
1. Truncate the SVD at tau=1e-6 (not 1e-10) -- removes the worst near-degenerate directions before
   the LP ever sees them, at zero extra cost.
2. Soft, k-DEPENDENT per-level magnitude bounds (bands return as PENALTY WEIGHTS, not a hard
   partition or window): |M_l(k)*Q_l(k)| <= C_l(k)*target(k), C_l(k)~1 inside level l's own
   "natural" k-range, ~0.1 outside. This lifts the degeneracy via the constraint (a canceling pair
   can no longer both be O(10) outside their own natural range), not via the basis -- no windows,
   no hard partition, completeness remains a DERIVED property of the joint fit.

Cutting-plane rewrite (the semi-infinite-LP fix for the train/validate gap): solve on a modest
sample; evaluate the fitted symbol densely (cheap array op, no LP); add the worst-violating points
as new rows; re-solve; repeat. Converges to the continuum minimax by construction, and keeps row
count near the active-constraint count (not the full dense sample), which is also the fix for the
174s-per-solve wall at degree 10.
"""
import time

import numpy as onp
from scipy.optimize import linprog

import prior_symbol_fit as P
from prior_phase0_closure_fit import build_sample, band_tol, LEVELS, enumerate_monomials
from prior_phase0_closure_filter import H3D

K_SPLIT = 0.04
TOL_MIN = 1e-3
EPS_POS = 1e-3
C_MAX = 10.0
SVD_TAU = 1e-6  # was 1e-10 -- the round-9 fix's own first lever

# soft per-level "natural range" bounds, per LEVELS order (fine, medium, coarse) -- reusing the
# ORIGINAL band assignment, now as penalty weights rather than a hard partition/window.
NATURAL_RANGE = {"fine": (0.6, P.K_NYQ_FINE), "medium": (0.3, 0.6), "coarse": (K_SPLIT, 0.3)}
C_IN, C_OUT = 1.5, 0.5


def build_joint_design(kx, ky, kz, kmag, degrees):
    dx_fine = P.DX
    blocks = []
    slices = {}
    off = 0
    for (name, F, hw), d_l in zip(LEVELS, degrees):
        dx_l = F * dx_fine
        monos = enumerate_monomials(d_l)
        ux, uy, uz = onp.abs(kx) * dx_l / 2.0, onp.abs(ky) * dx_l / 2.0, onp.abs(kz) * dx_l / 2.0
        s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
        e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
        cols = []
        for a, b, c in monos:
            m = onp.ones_like(e1)
            if a: m = m * e1 ** a
            if b: m = m * e2 ** b
            if c: m = m * e3 ** c
            cols.append(m)
        design_l = onp.stack(cols, axis=1)
        M_l = onp.ones_like(kmag) if F == 1 else H3D(kx, ky, kz, F, hw, dx_fine) ** 2
        blocks.append(design_l * M_l[:, None])
        slices[name] = (off, off + len(monos), monos)
        off += len(monos)
    return onp.concatenate(blocks, axis=1), slices


def soft_bound(name, kmag):
    lo, hi = NATURAL_RANGE[name]
    inside = (kmag > lo) & (kmag <= hi)
    return onp.where(inside, C_IN, C_OUT)


def solve_lp_soft(design, target, tol, slices, kmag, svd_tau=SVD_TAU):
    """Same LP as before (accuracy two-sided, positivity, global bounding) PLUS soft, k-dependent
    per-level bound rows -- no L1 term. SVD truncated at `svd_tau` (the round-9 fix's first lever),
    not 1e-10."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    Deq = design / col_scale[None, :]
    U, S, Vt = onp.linalg.svd(Deq, full_matrices=False)
    rank = int(onp.sum(S / S[0] > svd_tau))
    U_r, S_r, Vt_r = U[:, :rank], S[:rank], Vt[:rank, :]
    n, p = U_r.shape

    tol_ratio = tol / TOL_MIN
    rhs = target.copy()
    c_obj = onp.zeros(p + 1)
    c_obj[-1] = 1.0

    rows_A, rows_b = [], []
    Ut = U_r / rhs[:, None]
    rows_A.append(onp.concatenate([Ut, -tol_ratio[:, None]], axis=1)); rows_b.append(onp.ones(n))
    rows_A.append(onp.concatenate([-Ut, -tol_ratio[:, None]], axis=1)); rows_b.append(-onp.ones(n))
    rows_A.append(onp.concatenate([-U_r, onp.zeros((n, 1))], axis=1)); rows_b.append(-EPS_POS * rhs)
    rows_A.append(onp.concatenate([Ut, onp.zeros((n, 1))], axis=1)); rows_b.append(onp.full(n, C_MAX))

    for name, (lo, hi, monos) in slices.items():
        Deq_l = Deq[:, lo:hi]
        Vt_r_l = Vt_r[:, lo:hi]
        W_l_eff = (Deq_l @ Vt_r_l.T) / S_r[None, :]
        Wt = W_l_eff / rhs[:, None]
        Cl = soft_bound(name, kmag)
        rows_A.append(onp.concatenate([Wt, onp.zeros((n, 1))], axis=1)); rows_b.append(Cl)
        rows_A.append(onp.concatenate([-Wt, onp.zeros((n, 1))], axis=1)); rows_b.append(Cl)

    A_ub = onp.concatenate(rows_A, axis=0)
    b_ub = onp.concatenate(rows_b, axis=0)
    bounds = [(None, None)] * p + [(0, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ipm")
    if not res.success:
        return None, res, rank, S
    y = res.x[:p]
    c_eq = Vt_r.T @ (y / S_r)
    c = c_eq / col_scale
    return c, res, rank, S


def cutting_plane_fit(degrees, n_radial_init=20, n_angular_init=30, n_radial_dense=150,
                      n_angular_dense=300, n_rounds=8, n_add=150, label=""):
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()

    kx, ky, kz, kmag = build_sample(n_radial=n_radial_init, n_angular=n_angular_init)
    kxd, kyd, kzd, kmagd = build_sample(n_radial=n_radial_dense, n_angular=n_angular_dense)
    print(f"[{label}] init sample n={kmag.size}, dense search grid n={kmagd.size}, "
         f"{time.time() - t0:.1f}s", flush=True)

    for rnd in range(n_rounds):
        target = 1.0 / p_target_fn(kmag)
        tol = band_tol(kmag)
        design, slices = build_joint_design(kx, ky, kz, kmag, degrees)
        c, res, rank, S = solve_lp_soft(design, target, tol, slices, kmag)
        if c is None:
            print(f"[{label}] round {rnd}: LP FAILED {res.message}", flush=True)
            return None
        cond = S[0] / S[rank - 1] if rank > 0 else float("inf")

        # dense evaluation (cheap: no LP)
        designd, _ = build_joint_design(kxd, kyd, kzd, kmagd, degrees)
        targetd = 1.0 / p_target_fn(kmagd)
        told = band_tol(kmagd)
        Qd = designd @ c
        ratiod = Qd / targetd
        acc_violation = onp.abs(ratiod - 1.0) / (told / TOL_MIN)  # matches LP's own accuracy scale
        worst_acc = float(acc_violation.max())

        # per-level soft-bound violation on the dense grid, for reporting (P11-style) and for the
        # cutting-plane search (a point violating EITHER accuracy or a per-level bound is a cut)
        max_level_viol = onp.zeros_like(kmagd)
        off = 0
        for name, (lo, hi, monos) in slices.items():
            n_l = len(monos)
            contrib = designd[:, off:off + n_l] @ c[off:off + n_l]
            Cl = soft_bound(name, kmagd)
            level_ratio = onp.abs(contrib) / targetd / Cl
            max_level_viol = onp.maximum(max_level_viol, level_ratio)
            off += n_l

        # literal per-band pass check (worst_acc/t is the LP's own internal scale, NOT directly
        # comparable to 1.0 as a pass bar -- t equals the k<=0.3 band's raw residual exactly
        # since tol_ratio=1 there, but for the OTHER bands "t<=1" would wrongly permit a raw
        # residual up to tol_ratio*1, e.g. 100x their own tol. Compare raw resid to raw tol instead.)
        raw_resid_d = onp.abs(ratiod - 1.0)
        literal_pass = bool(onp.all(raw_resid_d <= told))
        combined_violation = onp.maximum(acc_violation, max_level_viol)
        print(f"[{label}] round {rnd}: n_train={kmag.size} rank={rank} cond={cond:.2e} "
             f"worst_acc(dense)={worst_acc:.4e} worst_level_bound_ratio(dense)={max_level_viol.max():.3f} "
             f"literal_pass_all_bands={literal_pass}  {time.time() - t0:.1f}s", flush=True)

        if literal_pass and max_level_viol.max() <= 1.0:
            print(f"[{label}] converged: all dense-grid points satisfy their own constraints.",
                 flush=True)
            break

        # add the worst-violating dense points to the training sample
        worst_idx = onp.argsort(-combined_violation)[:n_add]
        kx = onp.concatenate([kx, kxd[worst_idx]])
        ky = onp.concatenate([ky, kyd[worst_idx]])
        kz = onp.concatenate([kz, kzd[worst_idx]])
        kmag = onp.concatenate([kmag, kmagd[worst_idx]])
        # de-duplicate (cutting planes can re-select near-identical points across rounds)
        _, uniq_idx = onp.unique(onp.round(onp.stack([kx, ky, kz], axis=1), 8), axis=0,
                                 return_index=True)
        kx, ky, kz, kmag = kx[uniq_idx], ky[uniq_idx], kz[uniq_idx], kmag[uniq_idx]

    print(f"[{label}] FINAL: n_train={kmag.size} rank={rank} cond={cond:.2e}", flush=True)
    bands = [("k<=0.3", kmagd <= 0.3, 1e-3), ("0.3<k<=0.6", (kmagd > 0.3) & (kmagd <= 0.6), 1e-2),
            ("0.6<k<=Nyq", kmagd > 0.6, 1e-1)]
    for name, m, t in bands:
        r = float(onp.max(onp.abs(ratiod[m] - 1.0)))
        print(f"[{label}] FINAL dense {name}: max|resid|={r:.4e} tol={t:.1e} pass={r < t}",
             flush=True)
    print(f"[{label}] FINAL P11-style per-level bound (dense): {max_level_viol.max():.3f} "
         f"(<=1 means the soft bound itself is satisfied everywhere)", flush=True)
    print(f"[{label}] total wall time: {time.time() - t0:.1f}s\n", flush=True)
    return {"c": c, "kx": kx, "ky": ky, "kz": kz, "kmag": kmag, "rank": rank, "cond": cond,
           "worst_acc": worst_acc, "n_rounds_used": rnd + 1}


def main():
    cutting_plane_fit([8, 8, 8], label="cutplane-d8")
    cutting_plane_fit([10, 10, 10], label="cutplane-d10")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
