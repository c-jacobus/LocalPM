"""Step 3 of the staggered vector-field task, done for COMPLETENESS/context even though momentum
conservation (staggered_momentum_check.py) already failed the ~1e-16 floor gate (a genuine ~1-2%
residual, tied to near-Nyquist content, not a fixable indexing bug -- see RESULTS.md). This
answers "was there ever any accuracy upside behind the momentum problem" -- i.e. even in a
hypothetical world where momentum conservation could be patched by some other, more expensive
construction (e.g. a genuinely offset per-axis CIC deposit), would the staggered force's own
composite ratio/transfer function be BETTER than the co-located baseline's `u*cot(u)`
(CLAUDE.md's "eighteenth session")?

Same methodology as `composite_ratio_fit.py`: build the EXACT 3D composite ratio on the real
RES_PM=192 grid (not just the 1D Taylor series), shell-averaged, via `get_fourier_grid` +
`kernelsplit.lambda_disc`.

Derivation (by hand, BEFORE trusting the numeric check -- same discipline `composite_ratio_fit.py`
used for the co-located case): the staggered force, per axis a, single-axis mode k=(k,0,0),
u=k*dx/2:
  g_hat(k) = D_fwd_symbol(k)/lambda_disc(k) * delta_hat(k),  D_fwd_symbol(k) = (e^{ikdx}-1)/dx
           = 2i*sin(u)*e^{iu}/dx
  The physically-correct gather (Design A, `staggered_field_solver.py`) queries at pos-0.5dx,
  which in Fourier terms re-centers g's own phase by e^{-iu} (removing the "which face" bookkeeping
  phase so the result is comparable, mode-for-mode, to a cell-centered force) -- giving an
  EFFECTIVE symbol e^{-iu}*D_fwd_symbol(k) = 2i*sin(u)/dx (purely imaginary, unlike the raw
  D_fwd_symbol itself).
  F_staggered_eff(k) = -[2i*sin(u)/dx] / lambda_disc(k),  lambda_disc(k) = -4*sin^2(u)/dx^2
                       = i*dx/(2*sin(u))
  F_ideal(k) = i*dx/(2u)  (same convention `composite_ratio_fit.py` itself uses)
  T_staggered(u) = F_staggered_eff / F_ideal = u / sin(u) = u*csc(u)

Compare to the co-located T_colocated(u) = u*cot(u) (already established). Ratio:
  T_staggered(u) / T_colocated(u) = 1/cos(u) = sec(u)  -- ALWAYS >= 1, i.e. staggering's own
  transfer function is the co-located one divided by cos(u), a SEC(u) amplification.
Also note the exact identity T_staggered(u)^2 = u^2/sin^2(u), which is EXACTLY the "DRP gradient"
overshoot formula CLAUDE.md already measured and rejected (17th session: "every DRP width tested
gave P_ratio dev 2-20x worse... u^2/sin^2(u), an overshoot, not a deficit") -- i.e. the staggered
force's own transfer function is literally the SQUARE ROOT of the already-rejected DRP overshoot.
Near u=0: T_colocated ~ 1-u^2/3 (undershoot), T_staggered ~ 1+u^2/6 (overshoot) -- HALF the leading-
order deviation magnitude, but the OPPOSITE sign, and it grows back to a WORSE absolute deviation
than T_colocated by u~0.6*(pi/2) or so (checked numerically below) before hitting u=pi/2
(k_Nyquist) where T_colocated->0 (force killed) but T_staggered->pi/2 (57% overshoot, bounded, not
blowing up, but bad).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from hyppm.kernelsplit import lambda_disc

RES_PM = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
K_NYQ = onp.pi * RES_PM / BOXSIZE


def main():
    print(f"RES_PM={RES_PM}, BOXSIZE={BOXSIZE}, DX={DX:.4f}, k_Nyq={K_NYQ:.4f}, "
          f"k_Nyq/2={K_NYQ/2:.4f}\n")

    # --- (1) 1D on-axis analytic check: T_staggered(u) = u*csc(u), T_colocated(u) = u*cot(u) ---
    u = onp.linspace(1e-6, onp.pi / 2 - 1e-6, 500)
    T_stag_1d = u / onp.sin(u)
    T_colo_1d = u / onp.tan(u)
    print("1D on-axis analytic formulas (sanity, before the real 3D grid check):")
    for uu in [0.05, 0.1, 0.2604, 0.5, 1.0, onp.pi / 2 - 1e-6]:
        ts, tc = uu / onp.sin(uu), uu / onp.tan(uu)
        print(f"  u={uu:.4f}: T_colocated={tc:.5f} (dev {tc-1:+.5f})  "
              f"T_staggered={ts:.5f} (dev {ts-1:+.5f})  ratio_stag/colo={ts/tc:.5f} (=sec(u)={1/onp.cos(uu):.5f})")
    # crossover point where |T_stag-1| == |T_colo-1|
    dev_colo = onp.abs(T_colo_1d - 1)
    dev_stag = onp.abs(T_stag_1d - 1)
    worse = onp.where(dev_stag > dev_colo)[0]
    if len(worse) > 0:
        print(f"\n  staggered becomes the WORSE (larger |dev|) of the two at u >= {u[worse[0]]:.4f} "
              f"(k >= {2*u[worse[0]]/DX:.4f}, vs k_Nyq={K_NYQ:.4f})")

    # --- (2) Real 3D shell-averaged check on the actual RES_PM=192 grid ---
    shape = (RES_PM,) * 3
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = onp.broadcast_arrays(*grid["k_vecs"])
    kmag2 = kx ** 2 + ky ** 2 + kz ** 2
    kmag = onp.sqrt(kmag2)

    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], DX))

    # Colocated: |F_disc|^2/|F_ideal|^2 = sum_i sin^2(k_i dx)/dx^2 / lambda_disc^2 / (1/kmag2)
    sin2_sum_colo = sum(onp.sin(ki * DX) ** 2 for ki in (kx, ky, kz)) / DX ** 2
    # Staggered (per axis, phase-corrected): sum_i [2 sin(k_i dx/2)/dx]^2 / lambda_disc^2 / (1/kmag2)
    sin2_sum_stag = sum((2.0 * onp.sin(ki * DX / 2.0) / DX) ** 2 for ki in (kx, ky, kz))

    with onp.errstate(divide="ignore", invalid="ignore"):
        Fdisc2_colo = sin2_sum_colo / lam ** 2
        Fdisc2_stag = sin2_sum_stag / lam ** 2
        Fideal2 = onp.where(kmag2 > 0, 1.0 / kmag2, 0.0)
        T3d_colo = onp.where(kmag2 > 0, onp.sqrt(Fdisc2_colo / Fideal2), 1.0)
        T3d_stag = onp.where(kmag2 > 0, onp.sqrt(Fdisc2_stag / Fideal2), 1.0)

    n_bins = 20
    edges = onp.linspace(0, K_NYQ, n_bins + 1)
    print(f"\n{'k_lo':>7} {'k_hi':>7} {'T_colo-1':>10} {'T_stag-1':>10} {'|T_stag-1|/|T_colo-1|':>22}")
    for i in range(n_bins):
        mask = (kmag >= edges[i]) & (kmag < edges[i + 1]) & (kmag > 0)
        if not onp.any(mask):
            continue
        tc = float(onp.mean(T3d_colo[mask])) - 1.0
        ts = float(onp.mean(T3d_stag[mask])) - 1.0
        ratio = abs(ts) / abs(tc) if abs(tc) > 1e-12 else float("nan")
        print(f"{edges[i]:7.4f} {edges[i+1]:7.4f} {tc:10.5f} {ts:10.5f} {ratio:22.4f}")

    for kt_label, kt in [("k<0.1", 0.1), ("k<=k_Nyq/2", K_NYQ / 2)]:
        mask = (kmag > 0) & (kmag <= kt)
        max_dev_colo = float(onp.max(onp.abs(T3d_colo[mask] - 1)))
        max_dev_stag = float(onp.max(onp.abs(T3d_stag[mask] - 1)))
        print(f"\n{kt_label}: max|T_colocated-1|={max_dev_colo:.5f}   max|T_staggered-1|={max_dev_stag:.5f}   "
              f"(staggered {'WORSE' if max_dev_stag > max_dev_colo else 'better'} by "
              f"{max_dev_stag/max_dev_colo:.2f}x)")


if __name__ == "__main__":
    main()
