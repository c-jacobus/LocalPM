"""The extended-precision discriminator, requested three times and deferred three times while
basis engineering happened instead: re-solve the Q_label=80 (B degree=40, e1-only) linear LEAST
SQUARES problem -- fit B directly to sqrt(1/P_target) (linear in B's coefficients, per the
critique's own point that Q=B^2 with B itself the fit target removes the whole nonlinear-optimizer
apparatus) -- in mpmath arbitrary precision, and compare to the same fit in plain float64.

If float64 gives ~5-7% at k<=0.3 and high precision gives materially better (~1%), conditioning is
confirmed as the (or a) real cause. If both agree, the float64 answer was already trustworthy at
this degree despite the alarming condition number (possible if the ill-conditioned directions
happen not to matter much for the specific quantity being read out).
"""
import time

import numpy as onp
import mpmath as mp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B


def main():
    t0 = time.time()
    mp.mp.dps = 50  # 50 decimal digits -- comfortably past float64's own ~16

    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, P.DX)
    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f, mu_f = kmag_all[mask], mu_all[mask]
    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    weight_f = 1.0 / B.band_tol(kmag_f)
    sqrt_target_f = onp.sqrt(target_f)
    print(f"grid ready, {time.time()-t0:.1f}s", flush=True)

    d1 = 40  # B degree for Q_label=80
    rng = onp.random.default_rng(0)
    # mpmath is pure-Python arbitrary precision -- a 60k-point fit would take far too long to be a
    # quick discriminator. 4000 points is still comfortably overdetermined for 41 parameters and
    # keeps the mpmath matmul (~4000*41*41 ~= 6.7e6 multiply-adds) tractable.
    n_sub = min(4_000, mu_f.size)
    idx = rng.choice(mu_f.size, size=n_sub, replace=False)
    mu_s, w_s, t_s = mu_f[idx], weight_f[idx], sqrt_target_f[idx]

    design64 = P.chebyshev_design(mu_s, d1)
    sv = onp.linalg.svd(design64, compute_uv=False)
    print(f"float64 design cond={sv[0]/sv[-1]:.3e}, subsample n={n_sub}", flush=True)

    # --- float64 weighted linear fit: B ~= sqrt(target) ---
    c64, *_ = onp.linalg.lstsq(design64 * w_s[:, None], t_s * w_s, rcond=None)
    q64 = (P.chebyshev_design(mu_f, d1) @ c64) ** 2
    ratio64 = 1.0 / (q64 * p_t_f)
    m03 = kmag_f <= 0.3
    print(f"float64 linear-B fit: max|resid|(k<=0.3)={onp.max(onp.abs(ratio64[m03]-1)):.4e}", flush=True)

    # --- mpmath (50-digit) weighted linear fit, same design/target, solved via normal equations
    # with mpmath's own high-precision matrix solve (small enough problem: d1+1=41 unknowns) ---
    print(f"building mpmath normal equations ({n_sub} x {d1+1}), {time.time()-t0:.1f}s", flush=True)
    # Build AtA and Atb directly in mpmath from the FLOAT64 design (the design itself is exact to
    # float64 precision regardless; what matters is doing the SUM/matmul/solve in high precision,
    # since that's where float64 rounding in the ill-conditioned normal-equations accumulation
    # actually bites).
    mp_design = mp.matrix(design64.tolist())
    mp_w = mp.matrix(w_s.tolist())
    mp_t = mp.matrix(t_s.tolist())
    Wd_mp = mp.matrix(n_sub, d1 + 1)
    for i in range(n_sub):
        wi = mp_w[i]
        for j in range(d1 + 1):
            Wd_mp[i, j] = mp_design[i, j] * wi
    print(f"  weighted design built (mpmath), {time.time()-t0:.1f}s", flush=True)
    AtA_mp = Wd_mp.T * Wd_mp
    Atb_mp = Wd_mp.T * mp.matrix([mp_t[i] * mp_w[i] for i in range(n_sub)])
    print(f"  normal equations formed, {time.time()-t0:.1f}s", flush=True)
    c_mp = mp.lu_solve(AtA_mp, Atb_mp)
    print(f"  mpmath solve done, {time.time()-t0:.1f}s", flush=True)

    c_mp_np = onp.array([float(c_mp[j]) for j in range(d1 + 1)])
    design_full64 = P.chebyshev_design(mu_f, d1)
    q_mp = (design_full64 @ c_mp_np) ** 2
    ratio_mp = 1.0 / (q_mp * p_t_f)
    print(f"mpmath(50-digit) linear-B fit: max|resid|(k<=0.3)={onp.max(onp.abs(ratio_mp[m03]-1)):.4e}",
         flush=True)

    print(f"\ncoefficient comparison (first 5): float64={c64[:5]}", flush=True)
    print(f"                                    mpmath ={c_mp_np[:5]}", flush=True)
    rel_coeff_diff = onp.abs(c64 - c_mp_np) / (onp.abs(c_mp_np) + 1e-300)
    print(f"max relative coefficient difference: {onp.max(rel_coeff_diff):.4e}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
