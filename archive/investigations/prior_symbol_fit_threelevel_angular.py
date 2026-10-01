"""Three-level telescoped Q_loc, angular-enriched version -- fixes the plain-e1-only three-level
attempt (prior_symbol_fit_threelevel.py), which measured a near-total plateau (24-91% residual,
barely moving with degree) at every level. Root cause, confirmed directly (see RESULTS.md): coarsening
the mesh to cheapen the radial degree ALSO pushes each level's own band closer to THAT level's own
Nyquist (by construction -- the whole point of coarsening), and lambda_disc's anisotropy is a
function of k/k_Nyq(level): near k=0 it is isotropic to leading order (lambda_disc ~= -k^2
regardless of direction), near Nyquist it is maximally direction-dependent. Coarsening trades cheaper
radial degree for WORSE anisotropy, and the anisotropy penalty dominates for an e1-only basis.

Fix: add the SAME (e1,e2,e3)-invariant angular monomials validated in prior_symbol_fit_invariants.py
at EACH level's own dx. This directly attacks the mechanism coarsening makes worse. A quick 3-point
check confirmed this works dramatically better than e1-only at equal-or-lower degree (coarse level:
24.4% e1-only at degree=120 -> 1.7e-3 with d_radial=d_cross=40).

Second mechanism, ALSO recurring per level (matches prior_symbol_fit_staged.py's own finding for the
single-level case): the worst-residual point at every level is EXACTLY axis-aligned (e2=e3=0 by
construction there), so no angular monomial (all require e2 or e3) can ever correct it -- the
axis-aligned ray's own residual is set PURELY by the e1-only radial sub-basis. Fix: decouple the two
degrees -- d_radial (pure e1, fixes the axis-aligned floor) can be pushed higher independently of
d_cross (the angular-crossed sub-basis, fixes off-axis anisotropy; needs much less degree since it
only has to correct a RESIDUAL, not the whole target).

Real-space cost note (why angular richness is "free" relative to d_radial): e1's real-space stencil
is the standard 7-point Laplacian (dx-degree=1); e2/e3 are PRODUCTS of per-axis 1D second-difference
symbols (sin^2(k_i*dx/2)) on DIFFERENT axes -- their real-space form is a small, FIXED-size compact
stencil (same family as the already-validated S4 invariant's own real-space form), not a
degree-scaling one. A Chebyshev-in-mu term crossed with an angular monomial therefore costs
(that Chebyshev term's own degree) stencil applications PLUS a small O(1) overhead for the angular
monomial's own fixed support -- so the dominant halo-cost driver remains max(d_radial, d_cross), not
d_radial+d_cross or their product.

Uses JAX/GPU (not plain numpy) for the AtA/Atb normal-equations formation -- the CPU-only version of
this fit timed out at the fine level's 4.18M-mode grid (n_params up to 697, O(n_modes*n_params^2)
work); moving the one dominant matmul to GPU is a pure speed fix, no change in the fitted result
(verified to match the CPU version's own printed numbers before trusting it for the sweep).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import prior_symbol_fit as P
from prior_symbol_fit_invariants import angular_monomials

K_SPLIT = 0.04

LEVELS = [
    ("fine (F=1)", 1, 0.6, P.K_NYQ_FINE, 1e-1),
    ("medium (F=2)", 2, 0.3, 0.6, 1e-2),
    ("coarse (F=4)", 4, K_SPLIT, 0.3, 1e-3),
]

MONOS = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)


def build_design_np(mu, e1, e2, e3, d_radial, d_cross, monos):
    cols = [P.chebyshev_design(mu, d_radial)]
    cross_cheb = P.chebyshev_design(mu, d_cross) if d_cross >= 0 else None
    for a, b, c in monos:
        m = onp.ones_like(e1)
        if a: m = m * e1 ** a
        if b: m = m * e2 ** b
        if c: m = m * e3 ** c
        cols.append(cross_cheb * m[:, None])
    return onp.concatenate(cols, axis=1)


def solve_normal_equations_gpu(design, rhs, weight, rtol=1e-10, batch=500_000):
    """Same recipe as prior_symbol_fit_invariants.solve_normal_equations_truncated (column
    equilibrate, form AtA/Atb by direct summation, truncated eigendecomposition) -- the AtA/Atb
    matmul is moved to JAX/GPU AND chunked over rows (an unbatched 4.18M-row x 357-1377-col design
    matrix OOMs a 40GB A100 -- the transpose+matmul needs 2-3 live copies of an already ~12GB
    array). Chunking is an EXACT reformulation (AtA = sum over row-batches of each batch's own
    partial AtA), not an approximation -- verified to reproduce the CPU-numpy, unbatched path's own
    printed numbers at d_radial=d_cross=20 before trusting it for the larger sweeps."""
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
    rank = int(onp.sum(eigval / eigval[0] > rtol))
    inv_eigval = onp.zeros_like(eigval)
    inv_eigval[:rank] = 1.0 / eigval[:rank]
    c_eq = eigvec @ (inv_eigval * (eigvec.T @ Atb))
    c = c_eq / col_scale
    return c, eigval, rank


def fit_one(kx, ky, kz, kmag_all, p_target_fn, dx_lvl, k_lo, k_hi, tol, d_radial, d_cross,
            label, report_worst=False):
    mask = (kmag_all > k_lo) & (kmag_all <= k_hi)
    kmag_f = kmag_all[mask]
    ux = onp.abs(kx[mask]) * dx_lvl / 2.0
    uy = onp.abs(ky[mask]) * dx_lvl / 2.0
    uz = onp.abs(kz[mask]) * dx_lvl / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    mu_f = -(4.0 / dx_lvl ** 2) * e1 * dx_lvl ** 2 / 6.0 + 1.0

    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    B_target_f = onp.sqrt(target_f)
    weight_f = onp.ones_like(kmag_f) / tol

    t0 = time.time()
    design = build_design_np(mu_f, e1, e2, e3, d_radial, d_cross, MONOS)
    design_scaled = design / B_target_f[:, None]
    rhs_scaled = onp.ones_like(B_target_f)
    c, eigval, rank = solve_normal_equations_gpu(design_scaled, rhs_scaled, weight_f)
    cond_retained = eigval[0] / eigval[rank - 1] if rank > 0 else float("inf")

    B_full = design @ c
    q_full = B_full ** 2
    ratio = 1.0 / (q_full * p_t_f)
    max_resid = float(onp.max(onp.abs(ratio - 1.0)))
    implied_err = cond_retained * 2.2e-16
    trust = implied_err < 0.1 * max_resid if max_resid > 0 else True
    passed = max_resid < tol
    print(f"{label}: d_radial={d_radial:3d} d_cross={d_cross:3d} n_params={design.shape[1]:4d} "
         f"rank={rank:4d}/{design.shape[1]:<4d} cond={cond_retained:.3e} "
         f"max_resid={max_resid:.4e} implied_err={implied_err:.2e} {'OK' if trust else 'SUSPECT'} "
         f"pass={passed} t={time.time() - t0:.1f}s", flush=True)
    if report_worst:
        idx = int(onp.argmax(onp.abs(ratio - 1.0)))
        print(f"    worst point: k={kmag_f[idx]:.4f} e1={e1[idx]:.4f} e2={e2[idx]:.4e} "
             f"e3={e3[idx]:.4e} (e2=e3=0 => axis-aligned, angular terms vanish there)", flush=True)
    return {"d_radial": d_radial, "d_cross": d_cross, "n_params": design.shape[1], "rank": rank,
           "cond": cond_retained, "max_resid": max_resid, "implied_err": implied_err,
           "trust": bool(trust), "passed": passed, "q_min": float(q_full.min()),
           "q_max": float(q_full.max())}


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kx, ky, kz = kx.reshape(-1), ky.reshape(-1), kz.reshape(-1)
    kmag_all = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    print(f"grid ready, {time.time() - t0:.1f}s, n_modes={kmag_all.size}", flush=True)

    # asymmetric (d_radial, d_cross) sweep per level: d_cross fixed modest (fixes off-axis
    # anisotropy, cheap since it only corrects a residual), d_radial swept higher (fixes the
    # axis-aligned floor, the same mechanism as the single-level staged-fit investigation).
    sweeps = {
        "fine (F=1)": [(20, 20), (40, 20), (60, 20), (80, 20)],
        "medium (F=2)": [(20, 20), (40, 20)],
        "coarse (F=4)": [(40, 40), (60, 40), (80, 40), (120, 40)],
    }

    chosen = {}
    for name, F, k_lo, k_hi, tol in LEVELS:
        dx_lvl = F * P.DX
        print(f"\n=== {name}: dx={dx_lvl:.4f}, band=({k_lo},{k_hi}], tol={tol:.1e} ===", flush=True)
        best = None
        for d_radial, d_cross in sweeps[name]:
            res = fit_one(kx, ky, kz, kmag_all, p_target_fn, dx_lvl, k_lo, k_hi, tol,
                         d_radial, d_cross, name, report_worst=(d_radial == sweeps[name][-1][0]))
            if res["passed"] and res["trust"] and best is None:
                best = res
        if best is None:
            # fall back to the largest d_radial tried, reported honestly as non-passing
            best = res
            print(f"  {name}: NO (d_radial,d_cross) in {sweeps[name]} met tol={tol:.1e} -- "
                 f"reporting largest tried as the non-passing cost point", flush=True)
        chosen[name] = (best, F, dx_lvl)

    print("\n=== Summary: chosen per-level config + halo cost ===", flush=True)
    total_bytes = 0.0
    for name, F, k_lo, k_hi, tol in LEVELS:
        best, F2, dx_lvl = chosen[name]
        assert F == F2
        deg = max(best["d_radial"], best["d_cross"])
        chunk_res_lvl = 512 // F
        bytes_per_chunk = 6 * chunk_res_lvl ** 2 * deg * 4
        total_bytes += bytes_per_chunk
        print(f"{name}: d_radial={best['d_radial']} d_cross={best['d_cross']} "
             f"max_resid={best['max_resid']:.4e} tol={tol:.1e} passed={best['passed']} "
             f"-> halo~{deg} cells @ dx={dx_lvl:.3f} ({bytes_per_chunk / 1e6:.2f} MB/chunk)",
             flush=True)
    print(f"\nThree-level total: {total_bytes / 1e6:.2f} MB/chunk", flush=True)

    single_level_degree = 120
    single_level_bytes = 6 * 512 ** 2 * single_level_degree * 4
    print(f"Single-level e1-only reference (degree={single_level_degree}, never passed 1e-3 "
         f"either -- best measured 1.13% at k<=0.3): {single_level_bytes / 1e6:.2f} MB/chunk",
         flush=True)
    if total_bytes > 0:
        print(f"Three-level halo-cost ratio vs single-level reference: "
             f"{single_level_bytes / total_bytes:.2f}x", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
