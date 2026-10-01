"""Gate G10 -- the 2LPT branch (FFT_FREE_IC_LPT.md sec 5), required because G0 failed (1LPT +
BullFrog leaves a persistent 1-3% small-scale power deficit).

The FFT-free chain `hyppm/ic/lpt2.py` (tidal tensor by band-optimised derivatives of the
two-level-synthesised Psi^(1); S2 pointwise; inverse Laplacian by the same two-level split) against
`investigations/local_2lpt.fft_2lpt` on the EXACT spectral delta of the same white noise, with
  * aliased=True  -- the same same-resolution S2 product, so the difference isolates the operators;
  * aliased=False -- DISCO-DJ's 3/2-rule dealiased S2 (matches dj.with_lpt(exact_growth=True)).
Per shell, aggregated before ratioing: P_psi2 / P_ref - 1 and 1 - r of psi_2_ex (vector).

Criterion. As first written, this gate compared against the ALIASED reference. That was
mis-specified and is kept in the ledger only for the record: the synthesised Psi^(1) is band-limited
(the fine fit stops at 0.65 k_Nyq), so its same-resolution product has almost no near-Nyquist power
to alias into low k, while the aliased FFT reference (full power to Nyquist) does. The FFT-free
chain is therefore much closer to the DEALIASED (true 2LPT, DISCO-DJ) answer, and that is the
operative comparison: pass = |dP| < 1e-3 and 1 - r < 1e-4 per shell for k <= 0.3 against the
dealiased reference; the full band is reported.

The plan's validation reference is Jenkins' analytic spherical test (hazard H9); not done here --
the reference used is the DISCO-DJ-convention FFT 2LPT, which is not MUSIC.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/g10.py [RES]
"""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "investigations"))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy, twolevel as tl, lpt2  # noqa
from hyppm.ic.ledger import record  # noqa: E402
from hyppm.ic.metrics import shell_stats, shell_stats_vec  # noqa: E402
from hyppm.ic import local_2lpt  # noqa: E402

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 256
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    h = spec.h
    kb = 0.65 * onp.pi / h
    cd = ml.fit_coarse("delta", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    cp = ml.fit_coarse("phi", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    f2 = lpt2.fit_poisson(h)
    pspec = lpt2.poisson_spec(f2)
    c2 = lpt2.fit_poisson_coarse(f2, pk)
    print(f"poisson fine M={f2.M} tight {f2.extra['err_tight']:.1e} loose {f2.extra['err_loose']:.1e};"
          f" coarse fit {c2.fit_err:.1e}/{c2.fit_err_all_dirs:.1e}", flush=True)
    eps = jax.random.normal(jax.random.PRNGKey(7), (RES,) * 3, jnp.float64)
    t0 = time.time()
    d, psi1, _ = sy.synthesize_two_level(eps, spec, cd, cp, nc=2, n_cycles=16)
    ttaps = lpt2.tidal_taps(h)
    dtaps = sy.deriv_taps(h, 0.5 * onp.pi / h)
    S2, psi2 = jax.jit(lambda p: lpt2.lpt2_periodic(p, pspec, c2, ttaps, dtaps))(jnp.asarray(psi1))
    S2, psi2 = onp.asarray(S2), onp.asarray(psi2)
    print(f"FFT-free 2LPT chain {time.time() - t0:.0f}s", flush=True)
    rd, rp = tl.global_reference(onp.asarray(eps), h, pk)
    kF = 2 * onp.pi / (RES * h)
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.45, 6)[:-1],
                   onp.geomspace(0.45, kb, 4)]
    out = {}
    for tag, aliased in [("aliased", True), ("dealiased", False)]:
        p1r, p2r = local_2lpt.fft_2lpt(jnp.asarray(rd), RES * h, aliased=aliased)
        p1r = onp.moveaxis(onp.asarray(p1r), -1, 0)
        p2r = onp.moveaxis(onp.asarray(p2r), -1, 0)
        if tag == "aliased":
            s1 = shell_stats_vec(p1r, rp, h, edges=edges)
            out["psi1_convention_check"] = dict(max_dP=float(max(abs(onp.array(s1["P_ratio"]) - 1))),
                                                max_1mr=float(max(s1["one_minus_r"])))
            print("psi_1 (fft_2lpt vs spectral target):", out["psi1_convention_check"], flush=True)
        st = shell_stats_vec(psi2, p2r, h, edges=edges)
        out[tag] = st
        m = onp.array(st["k"]) < kb
        out[tag + "_worst"] = dict(dP=float(max(abs(onp.array(st["P_ratio"])[m] - 1))),
                                   one_minus_r=float(max(onp.array(st["one_minus_r"])[m])))
        print(f"psi_2 vs fft_2lpt({tag}):")
        print("   k  " + " ".join(f"{v:8.4f}" for v in st["k"]))
        print("   P-1" + " ".join(f"{v - 1:+8.1e}" for v in st["P_ratio"]))
        print("   1-r" + " ".join(f"{v:8.1e}" for v in st["one_minus_r"]), flush=True)
    st = out["dealiased"]
    m = onp.array(st["k"]) <= 0.3
    out["dealiased_worst_k_le_0.3"] = dict(dP=float(max(abs(onp.array(st["P_ratio"])[m] - 1))),
                                           one_minus_r=float(max(onp.array(st["one_minus_r"])[m])))
    passed = out["dealiased_worst_k_le_0.3"]["dP"] < 1e-3 and \
        out["dealiased_worst_k_le_0.3"]["one_minus_r"] < 1e-4
    print("G10 worst: aliased", out["aliased_worst"], "dealiased", out["dealiased_worst"],
          "dealiased k<=0.3", out["dealiased_worst_k_le_0.3"], "PASS" if passed else "FAIL")
    record("G10", dict(criterion="psi_2_ex vs fft_2lpt(aliased=False) on the exact delta: |dP| < 1e-3,"
                                 " 1-r < 1e-4 per shell for k <= 0.3; full band and the (mis-specified)"
                                 " aliased comparison reported",
                       config=dict(RES=RES, h=h, poisson_fine=dict(M=f2.M, sigmas=f2.sigmas.tolist(),
                                   err_tight=f2.extra["err_tight"], err_loose=f2.extra["err_loose"]),
                                   poisson_coarse=dict(fit_err=[c2.fit_err, c2.fit_err_all_dirs],
                                                       poles=len(c2.poles), **CO),
                                   tidal_deriv_J=(len(ttaps) - 1) // 2),
                       **out, passed=bool(passed),
                       not_done="Jenkins analytic spherical-collapse validation (H9)"))


if __name__ == "__main__":
    main()
