"""Can T(k) be applied with NO FFT, in the aperiodic/lightcone geometry? Yes -- as a short
real-space stencil -- and this measures what that costs.

MECHANISM (not new: this project already built and validated exactly this twice).
`operators.apply_laplacian`'s 7-point stencil has Fourier symbol
`lam(k) = -(4/dx^2) sum_i sin^2(k_i dx/2)` (`kernelsplit.lambda_disc`), and `lam -> -k^2` as
`k dx -> 0`. So a transfer function that is a polynomial in `k^2` is a polynomial in `lam`, and a
polynomial in `lam` is a LOCAL STENCIL applied by repeated `apply_laplacian`:

    T * f   ==   a0 * f  +  a1 * L f  +  a2 * L^2 f ,      L = apply_laplacian(., dx)

Support: `L` has radius 1 cell, `L^2` radius 2 -- so a degree-2 transfer function is a radius-2
stencil, trivially inside the buffer this architecture already carries (30 cells). Zero FFTs, no
periodicity assumption, no window leakage. This is the same construction as
`kernelsplit.refit_composite_ratio` (which represents the composite force ratio as
`c0*phi + c1*delta + c2*apply_laplacian(delta)`) and the general case is the local prior's own
`(e1,e2,e3)` invariant basis.

THE ONE THING THAT MUST NOT BE DONE NAIVELY, and this project has already recorded it: substituting
`k^2 -> -lam` via the CONTINUUM Taylor series is only correct to `O(k^2 dx^2)`. At `k=0.3`,
`dx=1.953`, `sin^2(k dx/2) = 0.0819` against `(k dx/2)^2 = 0.0847` -- a 3.3% error in the leading
coefficient alone. The coefficients must be fitted against the EXACT 3D discrete symbol on the real
mesh grid (`refit_composite_ratio`'s own established rule: "fit ... against the EXACT 3D composite
ratio on the real grid, not the 1D Taylor series").

THE KNOWN LIMITATION, measured here rather than argued: `sum_i sin^2(k_i dx/2)` is NOT a function
of `|k|` alone -- at fixed `|k|` it differs between axis-aligned and diagonal directions -- so a
polynomial in `lam` cannot represent an exactly isotropic `T(|k|)`. That anisotropy is the residual
this script reports, and it is the honest price of the no-FFT form.

Usage: python3 tk_local_stencil.py [res_pm]
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.operators import apply_laplacian
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_ANALYSIS
from abacus_realphase_wholebox_vs_abacus_res768 import _k_bins, _bin_radially

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SWEEP_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
BUDGET_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")

# Fitted T(k) target from tk_absorption_test.py (poly family, res_pm=512, k<=0.456 band):
# T(k) = 1 - c1 k^2 - c2 k^4
C1_512, C2_512 = 0.6569, -1.1955
C1_320, C2_320 = 2.2554, -4.9152


def k_grids(res, boxsize):
    kf = 2.0 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    KX, KY, KZ = onp.meshgrid(kx, kx, kz, indexing="ij")
    return KX, KY, KZ


def main():
    res = RES_ANALYSIS                    # analysis mesh (512), where T would be applied
    boxsize = BOXSIZE_SUPER
    dx = boxsize / res
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    c1, c2 = (C1_512, C2_512) if res_pm == 512 else (C1_320, C2_320)

    KX, KY, KZ = k_grids(res, boxsize)
    kmagv = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    # THE TAPER IS NOT OPTIONAL, and running this without it is what showed why. An UNTAPERED
    # `1 - c1 k^2 - c2 k^4` with the fitted (negative) `c2` reaches `T = 68` at the box corner
    # (`|k| = sqrt(3) k_Nyq = 2.786`) -- so applying the nuisance spectrally over the full mesh
    # amplifies corner modes ~68x and destroys the field. That is this project's own standing rule
    # ("a fitted operator must be constrained over the ENTIRE domain it will be evaluated on"),
    # and it applies to the FFT form exactly as much as to the stencil form: it is a property of
    # the nuisance, not of how it is applied. Fixed the established way
    # (`refit_composite_ratio`'s own convention): hold the polynomial below `k_lo`, smoothstep to
    # exactly 1.0 above `k_hi`, and fit over the FULL Brillouin zone so the operator is
    # constrained everywhere it is evaluated.
    K_LO, K_HI = 0.456, 0.9
    T_poly = 1.0 - c1 * kmagv ** 2 - c2 * kmagv ** 4
    u = onp.clip((kmagv - K_LO) / (K_HI - K_LO), 0.0, 1.0)
    blend = u * u * (3.0 - 2.0 * u)                          # smoothstep
    T_target = (1.0 - blend) * T_poly + blend * 1.0
    lam = -(4.0 / dx ** 2) * (onp.sin(KX * dx / 2) ** 2 + onp.sin(KY * dx / 2) ** 2
                              + onp.sin(KZ * dx / 2) ** 2)

    print(f"res={res} dx={dx:.6f}  T(k) = 1 - {c1}k^2 - {c2}k^4 tapered to 1 over "
          f"[{K_LO},{K_HI}]  (res_pm={res_pm} fit)")
    lam_min = -12.0 / dx ** 2
    print(f"UNTAPERED T at box corner |k|={onp.max(kmagv):.3f}: "
          f"{1.0 - c1*onp.max(kmagv)**2 - c2*onp.max(kmagv)**4:.1f}  <- why the taper is required")
    print(f"NOTE a polynomial in lam is INTRINSICALLY BOUNDED (|lam| <= 12/dx^2 = "
          f"{abs(lam_min):.3f}), unlike a polynomial in k^2 which is not: the same coefficients "
          f"give {1.0 + c1*lam_min - c2*lam_min**2:.1f} at the corner, not "
          f"{1.0 - c1*onp.max(kmagv)**2 - c2*onp.max(kmagv)**4:.1f}.")
    print(f"continuum-vs-discrete check at k=0.3 (axis): "
          f"sin^2 = {onp.sin(0.3*dx/2)**2:.6f} vs (kdx/2)^2 = {(0.3*dx/2)**2:.6f}"
          f"  -> {100*abs(onp.sin(0.3*dx/2)**2/(0.3*dx/2)**2 - 1):.2f}% off\n")

    out = {"res": res, "dx": dx, "res_pm_fit": res_pm, "c1": c1, "c2": c2, "bands": []}
    for kmax in (0.3, 0.456):
        m = (kmagv > 0) & (kmagv <= kmax)
        # (A) NAIVE continuum substitution k^2 -> -lam, k^4 -> lam^2 (no fit at all)
        T_naive = 1.0 + c1 * lam - c2 * lam ** 2
        # (B) FITTED polynomial in lam, least squares against the EXACT 3D target on this grid
        # Fit over the FULL zone (the operator is evaluated everywhere, so it must be
        # constrained everywhere) but WEIGHTED -- equal per-mode weighting over the full zone
        # starves the in-band structure, because mode count grows as k^2 and the target is flat
        # at 1.0 over most of the zone. That is this project's own already-recorded "sliver
        # geometry" problem and its already-recorded fix (a weighted objective). The weights
        # below are the literal implementation of the standing rule: ACCURATE where required
        # (in-band), merely BOUNDED everywhere else.
        full = kmagv > 0
        w = onp.where(kmagv[full] <= 0.456, 100.0, 1.0)
        r_naive = T_naive[m] / T_target[m] - 1.0
        print(f"  [k<={kmax}] {'naive continuum k^2->-lam':26s} "
              f"max|resid| = {onp.max(onp.abs(r_naive))*100:7.3f}%"
              f"   rms = {onp.sqrt(onp.mean(r_naive**2))*100:7.3f}%")
        coef = None
        for deg in (2, 3, 4):
            cols = [lam[full] ** j for j in range(deg + 1)]
            A = onp.stack(cols, axis=-1) * w[:, None]
            cf, *_ = onp.linalg.lstsq(A, T_target[full] * w, rcond=None)
            Tl = sum(cf[j] * lam ** j for j in range(deg + 1))
            r = Tl[m] / T_target[m] - 1.0
            gain = float(onp.max(onp.abs(Tl[full])))
            print(f"  [k<={kmax}] {'weighted poly in lam, deg=' + str(deg):26s} "
                  f"max|resid| = {onp.max(onp.abs(r))*100:7.3f}%"
                  f"   rms = {onp.sqrt(onp.mean(r**2))*100:7.3f}%"
                  f"   max|T| over full zone = {gain:6.2f}  (radius {deg} stencil)")
            out.setdefault("weighted_fits", []).append(
                {"kmax": kmax, "degree": deg, "coef": [float(v) for v in cf],
                 "max_resid": float(onp.max(onp.abs(r))),
                 "rms_resid": float(onp.sqrt(onp.mean(r ** 2))), "max_abs_T_full_zone": gain})
            if deg == 2:
                coef = cf
        T_fit = sum(coef[j] * lam ** j for j in range(3))
        out["bands"].append({
            "kmax": kmax,
            "coef_fitted": [float(v) for v in coef],
            "naive_max_resid": float(onp.max(onp.abs(T_naive[m] / T_target[m] - 1.0))),
            "naive_rms_resid": float(onp.sqrt(onp.mean((T_naive[m] / T_target[m] - 1.0) ** 2))),
            "fitted_max_resid": float(onp.max(onp.abs(T_fit[m] / T_target[m] - 1.0))),
            "fitted_rms_resid": float(onp.sqrt(onp.mean((T_fit[m] / T_target[m] - 1.0) ** 2))),
        })
        print(f"       fitted coefficients (a0,a1,a2) = "
              f"{onp.array2string(coef, precision=6)}")

    # -- end-to-end check on a REAL field: apply both ways, compare, and confirm the stencil form
    #    is what the coefficients say it is (i.e. that repeated apply_laplacian reproduces the
    #    symbol, with no index/normalization slip).
    path = (BUDGET_DIR / "delta_respm320_bf1_u8.npy") if res_pm == 320 else \
           (SWEEP_DIR / "delta_meshres512.npy")
    if path.exists():
        f = jnp.asarray(onp.load(path).astype(onp.float64))
        full = kmagv > 0
        w = onp.where(kmagv[full] <= 0.456, 100.0, 1.0)
        A = onp.stack([onp.ones_like(lam[full]), lam[full], lam[full] ** 2], axis=-1) * w[:, None]
        coef, *_ = onp.linalg.lstsq(A, T_target[full] * w, rcond=None)
        Lf = apply_laplacian(f, dx)
        LLf = apply_laplacian(Lf, dx)
        g_stencil = coef[0] * f + coef[1] * Lf + coef[2] * LLf        # NO FFT anywhere
        g_spectral = jnp.fft.irfftn(jnp.asarray(T_target) * jnp.fft.rfftn(f), s=f.shape)
        num = float(jnp.max(jnp.abs(g_stencil - g_spectral)))
        den = float(jnp.std(g_spectral))
        print(f"\n  real-field check: max|stencil - spectral| / std(spectral) = {num/den:.4e}")
        # k-binned amplitude residual of the stencil form vs the ideal spectral form
        kmg, edges = _k_bins((res,) * 3, boxsize, n_bins=res // 2)
        Fs = onp.fft.rfftn(onp.asarray(g_stencil))
        Fp = onp.fft.rfftn(onp.asarray(g_spectral))
        Ps = onp.abs(Fs) ** 2; Pp = onp.abs(Fp) ** 2
        kb, Psb, nm = _bin_radially(Ps, kmg, edges)
        _, Ppb, _ = _bin_radially(Pp, kmg, edges)
        for kmax in (0.3, 0.456):
            mm = (kb > 0) & (kb <= kmax)
            amp = onp.sqrt(Psb[mm] / Ppb[mm])
            print(f"  [k<={kmax}] shell-averaged amplitude ratio stencil/spectral: "
                  f"max|.-1| = {onp.max(onp.abs(amp-1))*100:.4f}%")
            out.setdefault("real_field", []).append(
                {"kmax": kmax, "max_abs_amp_ratio_minus1": float(onp.max(onp.abs(amp - 1)))})
        out["real_field_max_rel"] = num / den

    p = RESULTS_DIR / f"tk_local_stencil_respm{res_pm}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
