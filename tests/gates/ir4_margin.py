"""IR4 -- N4a re-run with the IR level (user plan, step A, gate 2).

N4a: the coarse operator on small periodic boxes enclosing the same interior, against a 3 Gpc/h
reference; Psi failed P12 (3.6e-3 even at 750 Mpc/h, affine removed). Here the coarse operator is
the BAND refit (T (1 - S) - R, `irlevel.fit_coarse_band`) and the IR level's T S is supplied from the
whole 3 Gpc/h box -- the large-IR-domain limit, whose own size requirement IR2 measures separately.
The IR field is identical in reference and test, so the error is the band operator's own margin.

Registered (user): Psi interior error < 1e-3 at margin <= 250 Mpc/h (errors in units of the TOTAL
field rms over the fine band, as N4a).

    CUDA_VISIBLE_DEVICES=0 python tests/gates/ir4_margin.py [k_s]
"""
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, irlevel as il, multilevel as ml  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402
from n4a_margin import N_REF, N_INT, SIZES, CO, NCYC, spectral_grad, remove_affine, central  # noqa: E402

K_S = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
PPD_BAND = int(os.environ.get("IR_PPD", 5))


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    h = fd.h
    cd = il.fit_coarse_band("delta", fd, fp, pk, K_S, k_max=onp.pi / (4 * h), **dict(CO, poles_per_decade=PPD_BAND))
    cp = il.fit_coarse_band("phi", fd, fp, pk, K_S, k_max=onp.pi / (4 * h), **dict(CO, poles_per_decade=PPD_BAND))
    ir = il.IRSpec(h_fine=h, k_s=K_S)
    h_lo = cd.h_lo
    k = onp.geomspace(1e-4, 0.65 * onp.pi / h, 4000)
    rms_d = onp.sqrt(onp.trapezoid(k ** 2 * pk(k), k) / (2 * onp.pi ** 2))
    rms_p = onp.sqrt(onp.trapezoid(pk(k), k) / (2 * onp.pi ** 2))
    print(f"k_s {K_S}: band refit {len(cd.poles)} poles, fit {cd.fit_err:.1e} / {cp.fit_err:.1e}", flush=True)
    eps_ref = onp.asarray(jax.random.normal(jax.random.PRNGKey(9), (N_REF,) * 3, jnp.float64))
    run = lambda e, spec: onp.asarray(jax.jit(lambda x: ml.apply_coarse(x, spec, NCYC, batched=False))(jnp.asarray(e)))
    syms = il.ir_symbols(N_REF // 4, ir, pk)
    ird, irp = [onp.asarray(a) for a in jax.jit(lambda e: il.ir_on_coarse(e, ir, syms))(jnp.asarray(eps_ref))]
    ir_d, ir_p = central(ird, N_INT), central(spectral_grad(irp, h_lo), N_INT)
    band_d = central(run(eps_ref, cd), N_INT)
    band_p = central(spectral_grad(run(eps_ref, cp), h_lo), N_INT)
    ref_d, ref_p = band_d + ir_d, band_p + ir_p
    print(f"interior rms: band delta {band_d.std():.3f} IR delta {ir_d.std():.4f}; band |Psi| "
          f"{onp.sqrt((band_p ** 2).sum(0).mean()):.2f} IR |Psi| {onp.sqrt((ir_p ** 2).sum(0).mean()):.2f} Mpc/h",
          flush=True)
    rows = []
    for n in SIZES:
        e = central(eps_ref, n)
        d = central(run(e, cd), N_INT)
        p = central(spectral_grad(run(e, cp), h_lo), N_INT)
        dd, dp = d - band_d, p - band_p
        row = dict(n=n, margin_mpc=(n - N_INT) // 2 * h_lo,
                   delta_err_total=float(onp.sqrt(onp.mean(dd ** 2)) / rms_d),
                   psi_err_total=float(onp.sqrt(onp.mean(onp.sum(dp ** 2, 0))) / rms_p),
                   psi_err_total_noaffine=float(onp.sqrt(onp.mean(onp.sum(remove_affine(dp, h_lo) ** 2, 0))) / rms_p))
        rows.append(row)
        print(f"margin {row['margin_mpc']:5.0f}: delta {row['delta_err_total']:.1e} Psi {row['psi_err_total']:.1e} "
              f"(affine removed {row['psi_err_total_noaffine']:.1e})", flush=True)
    ok = [r["margin_mpc"] for r in rows if max(r["delta_err_total"], r["psi_err_total"]) < 1e-3]
    record(f"IR4_ks{K_S}" + ("" if PPD_BAND == 3 else f"_ppd{PPD_BAND}"), dict(prediction="Psi interior < 1e-3 at margin <= 250 Mpc/h with the IR level (user)",
                                config=dict(k_s=K_S, h_ir=ir.h_ir, poles=len(cd.poles), n_ref=N_REF,
                                            n_int=N_INT, sizes=SIZES,
                                            fit_err=dict(delta=cd.fit_err, phi=cp.fit_err)),
                                rows=rows, min_margin_for_1e3=(min(ok) if ok else None),
                                passed=bool(ok and min(ok) <= 250)))


if __name__ == "__main__":
    main()
