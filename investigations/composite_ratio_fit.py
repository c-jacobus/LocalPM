"""Idea #1 (user's own architecture-discussion follow-up): correct the u*cot(u) FD-vs-spectral
composite-ratio systematic with a local polynomial in lambda_disc, evaluated once per BullFrog
step (not per substep), using the field solve's own relaxed-limit identity L*phi ~= delta_res to
get the correction essentially for free.

Derivation, confirmed by hand against CLAUDE.md's own "eighteenth session" claim before trusting
it: our force is F_i(k) = -D1_symbol(k_i,dx)*phi_hat(k), phi_hat(k) = delta_hat(k)/lambda_disc(k,dx)
(the relaxed elliptic solution). For a single axis (k_i=k, others 0), with u=k*dx/2:
  D1_symbol = i*sin(k*dx)/dx = i*2*sin(u)*cos(u)/dx
  lambda_disc = -(4/dx^2)*sin^2(u)
  F(k) = -D1_symbol/lambda_disc = i*dx*cot(u)/2
  F_ideal(k) = i*k/k^2 = i*dx/(2u)
  T(u) = F(k)/F_ideal(k) = u*cot(u)   <-- matches CLAUDE.md exactly, confirms the mechanism.

We want to multiply the FIELD (not the force directly) by C(lambda) = 1/T ~ tan(u)/u
= 1 + u^2/3 + 2u^4/15 + ... before differentiating -- since C acting on phi in Fourier space is a
polynomial in lambda_disc (a LOCAL, no-FFT operation once expressed in terms of the discrete
Laplacian's own real-space stencil), and lambda_disc*phi ~= delta_res (source) in the relaxed
limit, lambda_disc^2*phi ~= apply_laplacian(delta_res, dx) -- ONE extra stencil application on the
SOURCE (cheap, once per step), not on phi (which would need re-relaxing).

This script: (1) builds the EXACT 3D composite ratio T_3D(k) on the real RES_PM=192 grid (not the
1D Taylor formula) via get_fourier_grid + lambda_disc/D1_symbol, shell-averaged; (2) least-squares
fits a degree-2 polynomial P(lambda) such that P(lambda(k))*T_3D(k) ~= 1 for k<=k_Nyquist/2;
(3) sanity-checks the fitted coefficients against the naive 1D Taylor series.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from hyppm.kernelsplit import lambda_disc, D1_symbol

RES_PM = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
K_NYQ = onp.pi * RES_PM / BOXSIZE


def main():
    shape = (RES_PM,) * 3
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    k_vecs = grid["k_vecs"]  # list of 3 arrays, broadcastable to full rfft grid shape
    kx, ky, kz = onp.broadcast_arrays(*k_vecs)
    kmag2 = kx ** 2 + ky ** 2 + kz ** 2
    kmag = onp.sqrt(kmag2)

    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], DX))
    # |F_disc|^2 / |delta_hat|^2 = sum_i D1_symbol(k_i)^2 / lambda_disc^2 (D1_symbol is i*sin(k_i*dx)/dx,
    # so D1_symbol^2 in this real-ratio sense means sin^2(k_i*dx)/dx^2 -- take abs of the symbol)
    sin2_sum = sum(onp.sin(ki * DX) ** 2 for ki in (kx, ky, kz)) / DX ** 2
    with onp.errstate(divide="ignore", invalid="ignore"):
        Fdisc2 = sin2_sum / lam ** 2
        Fideal2 = onp.where(kmag2 > 0, 1.0 / kmag2, 0.0)
        T3d = onp.where(kmag2 > 0, onp.sqrt(Fdisc2 / Fideal2), 1.0)

    mask_fit = (kmag > 0) & (kmag <= K_NYQ / 2)
    print(f"RES_PM={RES_PM}, DX={DX:.4f}, k_Nyq={K_NYQ:.4f}, k_Nyq/2={K_NYQ/2:.4f}, "
         f"n_modes(fit)={mask_fit.sum()}")

    # shell-averaged T3d(k) for reporting/plotting sanity
    kbins = onp.linspace(0, K_NYQ / 2, 15)
    print("\nshell-averaged T_3D(k) vs k (sanity check against u*cot(u)):")
    for lo, hi in zip(kbins[:-1], kbins[1:]):
        m = (kmag >= lo) & (kmag < hi)
        if m.sum() == 0:
            continue
        u_mid = 0.5 * (lo + hi) * DX / 2
        t_1d_pred = u_mid / onp.tan(u_mid) if u_mid > 1e-8 else 1.0
        print(f"  k={0.5*(lo+hi):.4f}  T_3D_measured={T3d[m].mean():.5f}  "
             f"u*cot(u)_1D_pred={t_1d_pred:.5f}  n={int(m.sum())}")

    # Least-squares fit: minimize sum (P(lam)*T3d - 1)^2 over fit mask, P(lam) = c0 + c1*lam + c2*lam^2
    lam_fit = lam[mask_fit]
    t_fit = T3d[mask_fit]
    # Solve for c minimizing || (design @ c) * t_fit - 1 ||^2 where design=[1, lam, lam^2]
    # -> weighted least squares: minimize || diag(t_fit) @ design @ c - 1 ||^2
    design = onp.stack([onp.ones_like(lam_fit), lam_fit, lam_fit ** 2], axis=-1)
    weighted_design = design * t_fit[:, None]
    target = onp.ones_like(t_fit)
    c, residuals, rank, sv = onp.linalg.lstsq(weighted_design, target, rcond=None)
    print(f"\nfitted P(lambda) = {c[0]:.6f} + {c[1]:.6e}*lambda + {c[2]:.6e}*lambda^2")

    # Sanity check vs naive 1D Taylor: tan(u)/u = 1 + u^2/3 + 2u^4/15, u^2 ~= -DX^2*lambda/4
    # => P_taylor(lambda) = 1 + (-DX^2*lambda/4)/3 + 2*(-DX^2*lambda/4)^2/15
    c1_taylor = -(DX ** 2 / 4) / 3
    c2_taylor = 2 * (DX ** 2 / 4) ** 2 / 15
    print(f"naive 1D Taylor  P(lambda) = 1.0 + {c1_taylor:.6e}*lambda + {c2_taylor:.6e}*lambda^2")

    # Residual after correction, in the fit band and beyond (does it generalize past k_Nyq/2?)
    for kt_label, kt in [("k<=k_Nyq/2 (fit band)", K_NYQ / 2), ("k<=k_Nyq (full)", K_NYQ)]:
        m = (kmag > 0) & (kmag <= kt)
        p_fitted = c[0] + c[1] * lam[m] + c[2] * lam[m] ** 2
        resid = p_fitted * T3d[m] - 1.0
        print(f"\n[{kt_label}] max|P*T-1| BEFORE correction (max|T-1|) = {onp.max(onp.abs(T3d[m]-1)):.4f}")
        print(f"[{kt_label}] max|P*T-1| AFTER correction  = {onp.max(onp.abs(resid)):.4f}  "
             f"(rms={onp.sqrt(onp.mean(resid**2)):.4f})")

    # Where does the worst-mode residual actually live? (anisotropy check, per the user's own
    # flagged fallback: axis-aligned vs diagonal modes at the same |k|/lambda)
    resid_fit = (c[0] + c[1] * lam_fit + c[2] * lam_fit ** 2) * t_fit - 1.0
    worst_idx = onp.argmax(onp.abs(resid_fit))
    kx_f, ky_f, kz_f = kx[mask_fit][worst_idx], ky[mask_fit][worst_idx], kz[mask_fit][worst_idx]
    print(f"\nworst residual mode after degree-2 fit: k=({kx_f:.4f},{ky_f:.4f},{kz_f:.4f}), "
         f"|resid|={onp.abs(resid_fit[worst_idx]):.4f} -- "
         f"{'axis-aligned' if min(abs(kx_f),abs(ky_f),abs(kz_f)) < 1e-10 else 'off-axis'}")

    # Degree-3 in lambda alone -- does more polynomial flexibility close the gap without a 2nd invariant?
    design3 = onp.stack([onp.ones_like(lam_fit), lam_fit, lam_fit ** 2, lam_fit ** 3], axis=-1)
    c3, *_ = onp.linalg.lstsq(design3 * t_fit[:, None], target, rcond=None)
    resid3 = (c3[0] + c3[1] * lam_fit + c3[2] * lam_fit ** 2 + c3[3] * lam_fit ** 3) * t_fit - 1.0
    print(f"\ndegree-3 in lambda alone: max|resid|={onp.max(onp.abs(resid3)):.4f}  "
         f"rms={onp.sqrt(onp.mean(resid3**2)):.4f}")

    # Add the user's suggested second invariant: S4 = sum_i sin^4(k_i*dx/2)
    s4_fit = sum(onp.sin(ki[mask_fit] * DX / 2.0) ** 4 for ki in (kx, ky, kz))
    design_s4 = onp.stack([onp.ones_like(lam_fit), lam_fit, lam_fit ** 2, s4_fit], axis=-1)
    c_s4, *_ = onp.linalg.lstsq(design_s4 * t_fit[:, None], target, rcond=None)
    resid_s4 = (c_s4[0] + c_s4[1] * lam_fit + c_s4[2] * lam_fit ** 2 + c_s4[3] * s4_fit) * t_fit - 1.0
    print(f"degree-2 in lambda + S4=sum(sin^4(u_i)) invariant: "
         f"P = {c_s4[0]:.6f} + {c_s4[1]:.4e}*lam + {c_s4[2]:.4e}*lam^2 + {c_s4[3]:.4e}*S4")
    print(f"  max|resid|={onp.max(onp.abs(resid_s4)):.4f}  rms={onp.sqrt(onp.mean(resid_s4**2)):.4f}")

    onp.save("/tmp/composite_ratio_fit_coeffs.npy", c)
    print("\nsaved degree-2-lambda-only coefficients -> /tmp/composite_ratio_fit_coeffs.npy")

    # === REFIT, per user's own diagnosis: the eighteenth session's own table shows the MEASURED
    # dynamical ratio departs upward from T_3D (the LINEAR force ratio) above k~0.18, plateauing
    # near ~0.8 by k~0.588 -- but a degree-2-in-lambda fit calibrated against T_3D out to k_Nyq/2
    # is UNCONSTRAINED above its own fit range and keeps extrapolating T_3D's own (wrong, above
    # k~0.18) growth trend all the way to k_Nyq/2, injecting spurious high-k force. Refit against
    # a target that TRUSTS T_3D only where it's validated (k<=0.18) and tapers to "leave phi
    # unchanged" (target=1.0, since the true high-k deficit has already flattened, not diverged)
    # above k~0.35, smoothly blended in between -- NOT the old "make P*T_3D->1 everywhere" fit.
    print("\n" + "=" * 70)
    print("REFIT: target=1/T_3D(k) for k<=0.18, target=1.0 for k>=0.35, smooth blend between")
    K_LO, K_HI = 0.18, 0.35

    def blend_weight(k):
        # smoothstep: 0 at K_LO (trust T_3D fully), 1 at K_HI (trust T_3D not at all)
        t = onp.clip((k - K_LO) / (K_HI - K_LO), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    kmag_fit = kmag[mask_fit]
    w = blend_weight(kmag_fit)
    target_refit = (1.0 - w) * (1.0 / t_fit) + w * 1.0

    design_refit = onp.stack([onp.ones_like(lam_fit), lam_fit, lam_fit ** 2], axis=-1)
    c_refit, *_ = onp.linalg.lstsq(design_refit, target_refit, rcond=None)
    print(f"refit P(lambda) = {c_refit[0]:.6f} + {c_refit[1]:.6e}*lambda + {c_refit[2]:.6e}*lambda^2")

    # c0 came out at 0.98, not 1.0 -- an unconstrained 3-parameter fit, dominated by the FAR more
    # numerous high-k modes (large-|k| shells have exponentially more grid points than small-|k|
    # ones), trades a small amount of low-k exactness for a better aggregate fit. But target(k->0)
    # = 1/T_3D(k->0) = 1.0 EXACTLY (lambda->0 there) -- known analytically, no need to let least
    # squares negotiate it away. Refit with c0 PINNED at 1.0, solving only for c1,c2.
    target_c0pinned = target_refit - 1.0
    design_c0pinned = onp.stack([lam_fit, lam_fit ** 2], axis=-1)
    c12, *_ = onp.linalg.lstsq(design_c0pinned, target_c0pinned, rcond=None)
    c_refit_pinned = onp.array([1.0, c12[0], c12[1]])
    print(f"refit, c0 PINNED at 1.0: P(lambda) = 1.0 + {c_refit_pinned[1]:.6e}*lambda + "
         f"{c_refit_pinned[2]:.6e}*lambda^2")
    c_refit = c_refit_pinned

    for kt_label, kt in [("k<0.1 (science band)", 0.1), ("k<=0.18 (trusted linear region)", 0.18),
                        ("k<=k_Nyq/2 (fit/application band)", K_NYQ / 2)]:
        m = (kmag > 0) & (kmag <= kt)
        p_fitted = c_refit[0] + c_refit[1] * lam[m] + c_refit[2] * lam[m] ** 2
        resid_uncorrected = T3d[m] - 1.0
        resid_corrected = p_fitted * T3d[m] - 1.0
        print(f"[{kt_label}] max|T-1| UNCORRECTED = {onp.max(onp.abs(resid_uncorrected)):.4f}   "
             f"max|P*T-1| REFIT-CORRECTED = {onp.max(onp.abs(resid_corrected)):.4f}")

    onp.save("/tmp/composite_ratio_refit_coeffs.npy", c_refit)
    print("\nsaved refit coefficients -> /tmp/composite_ratio_refit_coeffs.npy")
    return c, c_refit


if __name__ == "__main__":
    main()
