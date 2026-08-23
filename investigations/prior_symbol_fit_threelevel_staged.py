"""Round-7 critique's fix for the three-level angular-enriched fit's own remaining axis-aligned
floor (prior_symbol_fit_threelevel_angular.py): two DIFFERENT mechanisms were conflated at the
worst-residual point across the three levels, distinguishable by whether s=sin^2(k*dx/2) sits at
its endpoint (s=1, i.e. exactly at that level's own Nyquist):

- fine level worst point: s=1.000 EXACTLY -- a genuine branch point. 1/P_target(k) has a
  sqrt-type singularity in s at s=1 (k=k_Nyq(1-delta) => s=cos^2(pi*delta/2)~=1-(pi*delta/2)^2, so
  delta ~ sqrt(1-s)). Chebyshev convergence THROUGH an endpoint branch point is algebraic (~1/n),
  not geometric -- no degree fixes this. But the fine level's OWN band (0.6,k_Nyq(fine)] extends
  past k_Nyq(fine)/2=0.804, the LITERAL T1 gate boundary (sec 5) -- the branch point sits INSIDE
  the fitted band but OUTSIDE the region T1 actually requires accuracy in. Fix: fit for ACCURACY
  only up to k_gate=k_Nyq(fine)/2; above that, only positivity/boundedness/smoothness are needed
  (a real, declared change to the prior spec: P_eff != P_target above k_Nyq(fine)/2 -- see the
  note in the docstring below on what this requires downstream).

- medium/coarse level worst points: s=0.500/0.813, NOT at an endpoint -- Bernstein-ellipse
  estimates (rho~2.77 medium, rho~1.41 coarse) predict ~1e-9/~1e-6 at the ALREADY-TESTED degrees --
  2-6 orders of magnitude better than the ~4.8e-3/~1.7e-3 measured. This is an OBJECTIVE mismatch,
  not a resolution problem: the fit used weight ~ N_modes(k)/tol(k)^2 (an L2/multiplicity
  objective), but T1 is max|...| (L-infinity). The axis-aligned ray has only 6 modes per shell out
  of thousands off-axis -- multiplicity weighting gives it ~1e-3 relative weight and the fit
  CORRECTLY (for an L2 objective) abandons it to improve the bulk. Proper least-squares behaviour,
  wrong objective for an L-infinity gate.

Fix: exploit the EXACT block-triangular structure the invariant basis already has (guaranteed by
the Newton-identity expansion, not a heuristic). Restricted to special loci, invariants vanish
identically:
  axis ray   (2 of kx,ky,kz exactly 0): e2=e3=0 -- ONLY pure-e1 (radial) terms survive.
  face plane (1 of kx,ky,kz exactly 0): e3=0    -- e1,e2 terms survive (monomials with c=0).
  generic    (all 3 nonzero):                     e1,e2,e3 all contribute (monomials with c>=1).
Fit in that order, on each locus's OWN exclusive point set, freezing prior stages' coefficients:
  stage 1: pure radial Chebyshev(mu, d_radial) vs target, restricted to axis-ray points only --
           a well-posed 1D problem in s, no longer sharing its objective with ~1000x more bulk
           points.
  stage 2: e1^a*e2^b (b>=1,c=0) monomials x Chebyshev(mu,d_face), fit to the RESIDUAL
           (target - stage1_prediction) restricted to face-plane points only.
  stage 3: e1^a*e2^b*e3^c (c>=1) monomials x Chebyshev(mu,d_generic), fit to the residual
           (target - stage1 - stage2) restricted to generic points only.
This is exact block-triangular ELIMINATION, not an approximation: stage 2's own equations involve
only the not-yet-determined e2 coefficients (stage 1's part is a known, frozen function evaluated
on the face plane), and likewise stage 3 only introduces the e3 coefficients. The full model
B = stage1(mu) + stage2(mu,e2) + stage3(mu,e2,e3) is then evaluated everywhere (each stage's own
contribution is a genuine polynomial term, well-defined off its own fitting locus too, and vanishes
identically ON the loci where the LATER stages were not yet active -- e.g. stage 2/3 vanish exactly
on the axis ray since they carry an explicit e2^b or e3^c factor with b,c>=1).

Falsifiable predictions (round-7 critique): coarse 1.5e-3 -> <~1e-5 at d_radial=40; medium
4.8e-3 -> <~1e-5 at d_radial=20; fine (gated portion only) 10.8% -> <~1e-3 at d_radial~10;
combined k<=0.804 passes T1 (<1e-3); the next-worst point (after the axis ray is fixed) migrates
into the k3=0 (face) plane. If coarse/medium don't move, the L2/L-infinity diagnosis is wrong.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import prior_symbol_fit as P
from prior_symbol_fit_invariants import angular_monomials

K_SPLIT = 0.04
K_GATE = P.K_NYQ_FINE / 2.0  # 0.8042 -- the LITERAL T1 gate boundary (sec 5), not a band edge

MONOS = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)
MONOS_FACE = [m for m in MONOS if m[2] == 0]     # b>=1, c=0 -- survive on the face plane (e3=0)
MONOS_GENERIC = [m for m in MONOS if m[2] >= 1]  # c>=1 -- vanish on axis ray AND face plane
print(f"MONOS_FACE ({len(MONOS_FACE)}): {MONOS_FACE}")
print(f"MONOS_GENERIC ({len(MONOS_GENERIC)}): {MONOS_GENERIC}")


def eval_monomial(e1, e2, e3, mono):
    a, b, c = mono
    val = onp.ones_like(e1)
    if a: val = val * e1 ** a
    if b: val = val * e2 ** b
    if c: val = val * e3 ** c
    return val


def features(kx, ky, kz, dx):
    ux, uy, uz = onp.abs(kx) * dx / 2.0, onp.abs(ky) * dx / 2.0, onp.abs(kz) * dx / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    mu = -(4.0 / dx ** 2) * e1 * dx ** 2 / 6.0 + 1.0
    return e1, e2, e3, mu


def classify(kx, ky, kz, tol=1e-9):
    zx = onp.abs(kx) < tol
    zy = onp.abs(ky) < tol
    zz = onp.abs(kz) < tol
    n_zero = zx.astype(int) + zy.astype(int) + zz.astype(int)
    axis = n_zero >= 2
    face = n_zero == 1
    generic = n_zero == 0
    return axis, face, generic


def solve_ls_gpu(design, rhs, weight, rtol=1e-10, batch=500_000):
    """Column-equilibrate, form AtA/Atb by GPU-batched direct summation, truncated
    eigendecomposition -- same recipe as prior_symbol_fit_threelevel_angular.py, reused verbatim."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    design_eq = design / col_scale[None, :]
    n_params = design_eq.shape[1]

    AtA = jnp.zeros((n_params, n_params), dtype=jnp.float64)
    Atb = jnp.zeros((n_params,), dtype=jnp.float64)
    n_rows = design_eq.shape[0]
    for start in range(0, n_rows, batch):
        end = min(start + batch, n_rows)
        d_gpu = jnp.asarray(design_eq[start:end])
        w_gpu = jnp.asarray(weight[start:end])[:, None]
        rhs_gpu = jnp.asarray(rhs[start:end])
        dw = d_gpu * w_gpu
        AtA = AtA + dw.T @ d_gpu
        Atb = Atb + dw.T @ rhs_gpu
    AtA = onp.asarray(AtA)
    Atb = onp.asarray(Atb)

    eigval, eigvec = onp.linalg.eigh(AtA)
    order = onp.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    rank = int(onp.sum(eigval / eigval[0] > rtol)) if eigval[0] > 0 else 0
    inv_eigval = onp.zeros_like(eigval)
    inv_eigval[:rank] = 1.0 / eigval[:rank]
    c_eq = eigvec @ (inv_eigval * (eigvec.T @ Atb))
    c = c_eq / col_scale
    return c, eigval, rank


def fit_level_staged(kx_f, ky_f, kz_f, kmag_f, p_target_fn, dx_lvl, tol, d_radial, d_face,
                     d_generic, label):
    e1, e2, e3, mu = features(kx_f, ky_f, kz_f, dx_lvl)
    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    B_target_f = onp.sqrt(target_f)
    weight_f = onp.ones_like(kmag_f) / tol

    axis, face, generic = classify(kx_f, ky_f, kz_f)
    n_ax, n_fc, n_ge = int(axis.sum()), int(face.sum()), int(generic.sum())
    print(f"{label}: n_axis={n_ax} n_face={n_fc} n_generic={n_ge} total={kmag_f.size}", flush=True)
    assert n_ax > d_radial, f"{label}: too few axis-ray points ({n_ax}) for d_radial={d_radial}"
    assert n_fc > 0 and n_ge > 0, f"{label}: face/generic subsets empty -- classify() bug?"

    t0 = time.time()
    # --- Stage 1: pure radial, axis-ray points only ---
    design1_full = P.chebyshev_design(mu, d_radial)
    design1_ax_scaled = design1_full[axis] / B_target_f[axis][:, None]
    rhs1 = onp.ones_like(B_target_f[axis])
    c1, ev1, r1 = solve_ls_gpu(design1_ax_scaled, rhs1, weight_f[axis])
    cond1 = ev1[0] / ev1[r1 - 1] if r1 > 0 else float("inf")
    stage1_pred_full = design1_full @ c1
    resid_ax = onp.max(onp.abs(1.0 / ((stage1_pred_full[axis] ** 2) * p_t_f[axis]) - 1.0))
    print(f"  stage1 (axis, n={n_ax}): d_radial={d_radial} rank={r1}/{d_radial + 1} "
         f"cond={cond1:.3e} max|resid|(axis)={resid_ax:.4e} t={time.time() - t0:.1f}s", flush=True)

    # --- Stage 2: e1^a e2^b (c=0) monomials, face-plane points only, residual vs stage 1 ---
    cross2 = P.chebyshev_design(mu, d_face)
    cols2 = [cross2 * eval_monomial(e1, e2, e3, m)[:, None] for m in MONOS_FACE]
    design2_full = onp.concatenate(cols2, axis=1)
    resid2_target = B_target_f[face] - stage1_pred_full[face]
    design2_fc_scaled = design2_full[face] / B_target_f[face][:, None]
    rhs2 = resid2_target / B_target_f[face]
    c2, ev2, r2 = solve_ls_gpu(design2_fc_scaled, rhs2, weight_f[face])
    cond2 = ev2[0] / ev2[r2 - 1] if r2 > 0 else float("inf")
    stage2_pred_full = design2_full @ c2
    b12_face = stage1_pred_full[face] + stage2_pred_full[face]
    resid_face = onp.max(onp.abs(1.0 / ((b12_face ** 2) * p_t_f[face]) - 1.0))
    print(f"  stage2 (face, n={n_fc}): n_params={design2_full.shape[1]} rank={r2}/"
         f"{design2_full.shape[1]} cond={cond2:.3e} max|resid|(face)={resid_face:.4e} "
         f"t={time.time() - t0:.1f}s", flush=True)

    # --- Stage 3: e1^a e2^b e3^c (c>=1) monomials, generic points only, residual vs stage 1+2 ---
    cross3 = P.chebyshev_design(mu, d_generic)
    cols3 = [cross3 * eval_monomial(e1, e2, e3, m)[:, None] for m in MONOS_GENERIC]
    design3_full = onp.concatenate(cols3, axis=1)
    resid3_target = B_target_f[generic] - stage1_pred_full[generic] - stage2_pred_full[generic]
    design3_ge_scaled = design3_full[generic] / B_target_f[generic][:, None]
    rhs3 = resid3_target / B_target_f[generic]
    c3, ev3, r3 = solve_ls_gpu(design3_ge_scaled, rhs3, weight_f[generic])
    cond3 = ev3[0] / ev3[r3 - 1] if r3 > 0 else float("inf")
    stage3_pred_full = design3_full @ c3

    B_full = stage1_pred_full + stage2_pred_full + stage3_pred_full
    q_full = B_full ** 2
    ratio = 1.0 / (q_full * p_t_f)
    max_resid = float(onp.max(onp.abs(ratio - 1.0)))
    resid_gen = onp.max(onp.abs(ratio[generic] - 1.0))
    print(f"  stage3 (generic, n={n_ge}): n_params={design3_full.shape[1]} rank={r3}/"
         f"{design3_full.shape[1]} cond={cond3:.3e} max|resid|(generic)={resid_gen:.4e} "
         f"t={time.time() - t0:.1f}s", flush=True)

    idx_worst = int(onp.argmax(onp.abs(ratio - 1.0)))
    which = "axis" if axis[idx_worst] else ("face" if face[idx_worst] else "generic")
    print(f"  COMBINED max|resid|={max_resid:.4e}  worst point: k={kmag_f[idx_worst]:.4f} "
         f"e1={e1[idx_worst]:.4f} e2={e2[idx_worst]:.4e} e3={e3[idx_worst]:.4e} locus={which} "
         f"(falsifiable check: should now be 'face', not 'axis')", flush=True)
    print(f"  q_range=[{q_full.min():.4e},{q_full.max():.4e}]  pass(tol={tol:.1e})="
         f"{max_resid < tol}", flush=True)

    return {"max_resid": max_resid, "resid_axis": float(resid_ax), "resid_face": float(resid_face),
           "resid_generic": float(resid_gen), "worst_locus": which, "q_min": float(q_full.min()),
           "q_max": float(q_full.max()), "d_radial": d_radial, "d_face": d_face,
           "d_generic": d_generic}


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kx, ky, kz = kx.reshape(-1), ky.reshape(-1), kz.reshape(-1)
    kmag_all = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    print(f"grid ready, {time.time() - t0:.1f}s, n_modes={kmag_all.size}, "
         f"K_GATE=k_Nyq(fine)/2={K_GATE:.4f}\n", flush=True)

    results = {}

    print("=== coarse (F=4), band=(0.04,0.3], tol=1e-3, prediction: 1.5e-3 -> <~1e-5 ===",
         flush=True)
    dx_c = 4 * P.DX
    mask_c = (kmag_all > K_SPLIT) & (kmag_all <= 0.3)
    results["coarse"] = fit_level_staged(kx[mask_c], ky[mask_c], kz[mask_c], kmag_all[mask_c],
                                         p_target_fn, dx_c, 1e-3, 40, 40, 40, "coarse")

    print("\n=== medium (F=2), band=(0.3,0.6], tol=1e-2, prediction: 4.8e-3 -> <~1e-5 ===",
         flush=True)
    dx_m = 2 * P.DX
    mask_m = (kmag_all > 0.3) & (kmag_all <= 0.6)
    results["medium"] = fit_level_staged(kx[mask_m], ky[mask_m], kz[mask_m], kmag_all[mask_m],
                                         p_target_fn, dx_m, 1e-2, 20, 20, 20, "medium")

    print(f"\n=== fine (F=1), GATED portion only band=(0.6,{K_GATE:.4f}], tol=1e-3, "
         f"prediction: 10.8% -> <~1e-3 at d_radial~10 ===", flush=True)
    dx_f = 1 * P.DX
    mask_f_gated = (kmag_all > 0.6) & (kmag_all <= K_GATE)
    results["fine_gated"] = fit_level_staged(kx[mask_f_gated], ky[mask_f_gated], kz[mask_f_gated],
                                             kmag_all[mask_f_gated], p_target_fn, dx_f, 1e-3,
                                             10, 10, 10, "fine_gated")

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return results


if __name__ == "__main__":
    main()
