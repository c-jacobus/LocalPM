"""The falsifiable test, round 6: does adding genuine (e1,e2,e3)-invariant angular monomials to
the radial (e1-only) basis break the 1.13-1.20% floor measured in prior_symbol_fit_svd_recipe.py?

Newton's identities give |k|^2 (isotropic) as a convergent series in e1,e2,e3 (verified directly
against arcsin^2(sqrt(s)) before trusting it: series truncated at s^3 gives 6.75e-5 relative error
at s=0.083, matching the predicted ~6e-5 exactly) -- so a rich-enough (e1,e2,e3) polynomial basis
CAN represent the isotropic target to arbitrary accuracy; e1-ONLY cannot, at any degree. The
1.13-1.20% "floor" measured previously is the e1-only subfamily's own limit, not evidence about
the local-operator form in general.

Two binning traps avoided this time, per explicit instruction:
1. Do NOT bin by mu/|k| shells -- that averages out exactly the angular structure this basis
   exists to fit, silently reproducing the e1-only result. Fix: no binning at all -- form the
   normal equations (design.T @ diag(w) @ design, design.T @ diag(w) @ rhs) by DIRECT SUMMATION
   over the full ~4.4M-point grid (losslessly -- these ARE the sufficient statistics for weighted
   least squares, and summing in float64 over this many points is fine since forming an
   already-tiny, e.g. 200x200, matrix this way does not need the same conditioning care as
   solving a huge non-square system -- the SOLVE step below still uses truncated eigendecomposition
   on the small resulting matrix, not a naive direct solve).
2. Bin/represent radial position via theta=arccos(mu), not mu itself, wherever a smooth radial
   sub-basis is needed -- matches Chebyshev node density and avoids the sliver-in-mu pathology
   that caused both the 400-bin failure and the degree-200 regression in the previous script.
   (Not strictly needed for a no-binning normal-equations approach, but the CHEBYSHEV BASIS
   itself is defined in mu already via the standard recurrence, which is fine -- theta-uniformity
   matters for BINNING density, not for the analytic basis functions themselves.)

Basis: B(k) = sum_j c_j T_j(mu)   [pure radial, degree d_radial]
            + sum_{monomials m, weighted degree 2..6} sum_i d_{m,i} * m * T_i(mu)   [angular,
              crossed with a REDUCED radial sub-basis, degree d_cross]
Q = B^2 (positivity free, as established).
"""
import time
import itertools

import numpy as onp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B


def angular_monomials(max_weighted_degree=6, min_weighted_degree=2):
    """Enumerate (a,b,c) for e1^a * e2^b * e3^c with weighted degree a+2b+3c in
    [min_weighted_degree, max_weighted_degree] and b+c>=1 (pure e1^a is already in the radial
    basis -- only monomials that genuinely involve e2 or e3 add new angular content)."""
    monos = []
    for d in range(min_weighted_degree, max_weighted_degree + 1):
        for c in range(0, d // 3 + 1):
            for b in range(0, (d - 3 * c) // 2 + 1):
                a = d - 3 * c - 2 * b
                if a < 0:
                    continue
                if b + c >= 1:
                    monos.append((a, b, c))
    return monos


def eval_monomial(e1, e2, e3, mono):
    a, b, c = mono
    val = onp.ones_like(e1)
    if a: val = val * e1 ** a
    if b: val = val * e2 ** b
    if c: val = val * e3 ** c
    return val


def build_design(mu, e1, e2, e3, d_radial, d_cross, monos):
    cols = [P.chebyshev_design(mu, d_radial)]
    cross_cheb = P.chebyshev_design(mu, d_cross)  # reused for every angular monomial's own crossing
    for mono in monos:
        m_val = eval_monomial(e1, e2, e3, mono)
        cols.append(cross_cheb * m_val[:, None])
    return onp.concatenate(cols, axis=1)


def solve_normal_equations_truncated(design, rhs, weight, rtol=1e-10):
    """Form AtA, Atb by DIRECT SUMMATION over all rows (lossless sufficient statistics -- no
    binning, no subsampling), then solve via truncated EIGENDECOMPOSITION of the small (already
    reduced to n_params x n_params) symmetric matrix -- backward-stable for a matrix this size,
    and the whole point of column-equilibrating first is to keep AtA's own dynamic range sane
    before this step."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    design_eq = design / col_scale[None, :]

    w = weight[:, None]
    AtA = (design_eq * w).T @ design_eq
    Atb = (design_eq * w).T @ rhs

    eigval, eigvec = onp.linalg.eigh(AtA)
    order = onp.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    rank = int(onp.sum(eigval / eigval[0] > rtol))
    inv_eigval = onp.zeros_like(eigval)
    inv_eigval[:rank] = 1.0 / eigval[:rank]
    c_eq = eigvec @ (inv_eigval * (eigvec.T @ Atb))
    c = c_eq / col_scale
    return c, eigval, rank


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, P.DX)
    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f, mu_f = kmag_all[mask], mu_all[mask]

    # rebuild e1, e2, e3 DIRECTLY (not the earlier normalized mu/s4n/e3n proxies) for the
    # invariant-monomial basis -- e1=sum sin^2(u_i), e2=sum_{i<j} sin^2(u_i)sin^2(u_j) (the
    # PAIRWISE-product elementary symmetric poly, not the power sum s4=sum sin^4(u_i) computed
    # earlier), e3=sin^2(ux)*sin^2(uy)*sin^2(uz).
    import jax
    jax.config.update("jax_enable_x64", True)
    ux = onp.abs(kx.reshape(-1)[mask]) * P.DX / 2.0
    uy = onp.abs(ky.reshape(-1)[mask]) * P.DX / 2.0
    uz = onp.abs(kz.reshape(-1)[mask]) * P.DX / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1 = s1 + s2 + s3
    e2 = s1 * s2 + s1 * s3 + s2 * s3
    e3 = s1 * s2 * s3
    # sanity: e1 should reproduce -lam*dx^2/4 exactly (lam=-(4/dx^2)*e1)
    lam_check = -(4.0 / P.DX ** 2) * e1
    from hyppm.kernelsplit import lambda_disc
    import jax.numpy as jnp
    lam_direct = onp.asarray(lambda_disc([jnp.asarray(kx.reshape(-1)[mask]),
                                          jnp.asarray(ky.reshape(-1)[mask]),
                                          jnp.asarray(kz.reshape(-1)[mask])], P.DX))
    assert onp.allclose(lam_check, lam_direct, rtol=1e-10), "e1/lambda_disc relationship broken"
    print(f"e1 sanity check passed, {time.time()-t0:.1f}s", flush=True)

    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    weight_f = 1.0 / B.band_tol(kmag_f)
    B_target_f = onp.sqrt(target_f)
    print(f"grid+invariants ready, {time.time()-t0:.1f}s, n_modes={kmag_f.size}", flush=True)

    monos = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)
    print(f"angular monomials (weighted degree 2-6, excluding pure e1^a): {len(monos)} -> {monos}",
         flush=True)

    d_radial, d_cross = 60, 8   # Q-effective radial degree ~120 (B degree 60); each angular
                                # monomial crossed with a degree-8 radial sub-basis (9 terms)
    design = build_design(mu_f, e1, e2, e3, d_radial, d_cross, monos)
    n_params = design.shape[1]
    print(f"design built: n_params={n_params} (radial {d_radial+1} + "
         f"{len(monos)} angular monomials x {d_cross+1} radial cross terms), {time.time()-t0:.1f}s",
         flush=True)

    # row-scale for a RELATIVE objective (the round-5 fix): divide by B_target, rhs=1
    design_scaled = design / B_target_f[:, None]
    rhs_scaled = onp.ones_like(B_target_f)

    c, eigval, rank = solve_normal_equations_truncated(design_scaled, rhs_scaled, weight_f)
    cond_retained = eigval[0] / eigval[rank - 1] if rank > 0 else float("inf")
    print(f"solved: retained_rank={rank}/{n_params}  cond(retained)={cond_retained:.3e}  "
         f"{time.time()-t0:.1f}s", flush=True)

    B_full = design @ c
    q_full = B_full ** 2
    ratio = 1.0 / (q_full * p_t_f)

    bands = [("k<=0.3", kmag_f <= 0.3), ("0.3<k<=0.6", (kmag_f > 0.3) & (kmag_f <= 0.6)),
            ("0.6<k<=Nyq", kmag_f > 0.6)]
    for name, m in bands:
        print(f"  {name}: max|resid|={onp.max(onp.abs(ratio[m]-1)):.4e}", flush=True)
    print(f"  Q_loc_symbol full-grid range: [{q_full.min():.4e}, {q_full.max():.4e}]  "
         f"(safeguard 1)", flush=True)
    print(f"  implied float64 error at this cond: {cond_retained*2.2e-16:.3e}  "
         f"(should be << the measured residual for the number to be trustworthy)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
