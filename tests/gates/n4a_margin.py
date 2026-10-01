"""N4a -- margin sizing for the coarse level (user plan, Tier 1). No new solver: synthesise the
coarse fields (delta_c, Psi_c = grad of the coarse potential) on a large periodic reference box, and
on progressively smaller periodic boxes enclosing the SAME interior region with the SAME coarse white
noise there, and compare the interior. This isolates the operator's physical range (dominated by
the near-unscreened poles) from any boundary treatment.

Coarse grid h_lo = 4 h = 7.8125 Mpc/h. Reference: 384^3 (3 Gpc/h). Interior: central 64^3 cells
(500 Mpc/h). Test boxes: 96, 128, 192, 256 cells -> margins 16, 32, 64, 96 cells = 125, 250, 500,
750 Mpc/h (sizes the multigrid can coarsen).

Error measures, interior only:
  * rms(difference) / rms(TOTAL field) -- the total (fine + coarse) field's rms from P(k) over the
    fine band, since the coarse part is only part of what the sampler sees;
  * the same after a 20 Mpc/h Gaussian smoothing (large scales, where margin matters);
  * rms(difference) / rms(coarse contribution itself), for scale.
The Psi comparison uses a spectral derivative of the coarse potential (test harness; the production
path differentiates after prolongation on the fine grid, which does not change the margin question).

Pre-registered (user): P12 -- interior error < 1e-3 at a margin <= 400 Mpc/h. Confidence 0.5. If
> 1 Gpc/h, the pole set needs an IR cutoff tied to the survey size.

    CUDA_VISIBLE_DEVICES=2 python tests/gates/n4a_margin.py
"""
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp
from scipy.ndimage import gaussian_filter

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, multilevel as ml  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

N_REF = 384
N_INT = 64
SIZES = [96, 128, 192, 256]
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
NCYC = 16


def spectral_grad(u, h):
    n = u.shape[0]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    fu = onp.fft.rfftn(u)
    ks = [k1[:, None, None], k1[None, :, None], kz[None, None, :]]
    return onp.stack([onp.fft.irfftn(1j * k * fu, s=u.shape) for k in ks])


def remove_affine(dp, h):
    """Subtract, per component, the least-squares affine field a + b.x over the interior (a uniform
    bulk shift plus a uniform tidal displacement -- what modes much longer than the box do)."""
    n = dp.shape[-1]
    ax = (onp.arange(n) - (n - 1) / 2) * h
    X, Y, Z = onp.meshgrid(ax, ax, ax, indexing="ij")
    A = onp.stack([onp.ones(X.size), X.ravel(), Y.ravel(), Z.ravel()], 1)
    out = []
    for c in dp:
        coef, *_ = onp.linalg.lstsq(A, c.ravel(), rcond=None)
        out.append((c.ravel() - A @ coef).reshape(c.shape))
    return onp.stack(out)


def central(a, n_int):
    n = a.shape[-1]
    o = (n - n_int) // 2
    sl = (slice(o, o + n_int),) * 3
    return a[(...,) + sl]


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    h = fd.h
    cd = ml.fit_coarse("delta", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    cp = ml.fit_coarse("phi", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    h_lo = cd.h_lo
    # total-field rms over the fine band, from P(k): <delta^2> = int d^3k/(2pi)^3 P ; Psi: P/k^2
    k = onp.geomspace(1e-4, 0.65 * onp.pi / h, 4000)
    P = pk(k)
    rms_d = onp.sqrt(onp.trapezoid(k ** 2 * P, k) / (2 * onp.pi ** 2))
    rms_p = onp.sqrt(onp.trapezoid(P, k) / (2 * onp.pi ** 2))           # |Psi|, all 3 comps
    print(f"total-field rms: delta {rms_d:.3f}, |Psi| {rms_p:.3f} Mpc/h", flush=True)
    eps_ref = onp.asarray(jax.random.normal(jax.random.PRNGKey(9), (N_REF,) * 3, jnp.float64))
    run = lambda e, spec: onp.asarray(jax.jit(lambda x: ml.apply_coarse(x, spec, NCYC,
                                                                          batched=False))(jnp.asarray(e)))
    ref_d = central(run(eps_ref, cd), N_INT)
    ref_p = central(spectral_grad(run(eps_ref, cp), h_lo), N_INT)
    sm = 20.0 / h_lo
    rows = []
    for n in SIZES:
        e = central(eps_ref, n)                      # same noise on the small box's own region
        d = central(run(e, cd), N_INT)
        p = central(spectral_grad(run(e, cp), h_lo), N_INT)
        dd, dp = d - ref_d, p - ref_p
        g = lambda f: gaussian_filter(f, sm, mode="nearest")
        row = dict(n=n, margin_mpc=(n - N_INT) // 2 * h_lo,
                   delta_err_total=float(onp.sqrt(onp.mean(dd ** 2)) / rms_d),
                   psi_err_total=float(onp.sqrt(onp.mean(onp.sum(dp ** 2, 0))) / rms_p),
                   psi_err_total_nobulk=float(onp.sqrt(onp.mean(onp.sum(
                       (dp - dp.mean(axis=(1, 2, 3), keepdims=True)) ** 2, 0))) / rms_p),
                   psi_err_total_noaffine=float(onp.sqrt(onp.mean(onp.sum(
                       remove_affine(dp, h_lo) ** 2, 0))) / rms_p),
                   delta_err_smooth=float(onp.sqrt(onp.mean(g(dd) ** 2)) / onp.sqrt(onp.mean(g(ref_d) ** 2))),
                   psi_err_smooth=float(onp.sqrt(onp.mean(sum(g(c) ** 2 for c in dp))) /
                                        onp.sqrt(onp.mean(sum(g(c) ** 2 for c in ref_p)))),
                   delta_err_coarse=float(onp.sqrt(onp.mean(dd ** 2) / onp.mean(ref_d ** 2))),
                   psi_err_coarse=float(onp.sqrt(onp.mean(onp.sum(dp ** 2, 0)) /
                                                 onp.mean(onp.sum(ref_p ** 2, 0)))))
        rows.append(row)
        print(f"margin {row['margin_mpc']:5.0f} Mpc/h (box {n * h_lo:.0f}): err/total-field rms "
              f"delta {row['delta_err_total']:.1e} Psi {row['psi_err_total']:.1e} (bulk removed "
              f"{row['psi_err_total_nobulk']:.1e}, affine removed {row['psi_err_total_noaffine']:.1e})"
              f" | 20 Mpc/h-smoothed, "
              f"err/coarse: delta {row['delta_err_smooth']:.1e} Psi {row['psi_err_smooth']:.1e} | "
              f"err/coarse rms: delta {row['delta_err_coarse']:.1e} Psi {row['psi_err_coarse']:.1e}",
              flush=True)
    ok = [r["margin_mpc"] for r in rows if max(r["delta_err_total"], r["psi_err_total"]) < 1e-3]
    ok_aff = [r["margin_mpc"] for r in rows
              if max(r["delta_err_total"], r["psi_err_total_noaffine"]) < 1e-3]
    record("N4a", dict(prediction="P12: interior error < 1e-3 at margin <= 400 Mpc/h (user, 0.5)",
                       config=dict(h_lo=h_lo, n_ref=N_REF, n_int=N_INT, sizes=SIZES, n_cycles=NCYC,
                                   rms_total=dict(delta=rms_d, psi=rms_p)),
                       rows=rows, min_margin_for_1e3=(min(ok) if ok else None),
                       min_margin_for_1e3_affine_removed=(min(ok_aff) if ok_aff else None),
                       P12=bool(ok and min(ok) <= 400)))


if __name__ == "__main__":
    main()
