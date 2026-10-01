"""Sec 56: can a DAMPED initial field make the right halos if the barrier knows it is damped?

The collapse gate is `Phi((delta_l - B_l)/tau_l)` with `delta_l` the level-l smoothed initial
field. `B_l`, `tau_l` are calibrated for a field carrying the FULL variance `sigma_l^2` at that
level; a field damped by `D(k)` carries `sigma_{l,D}^2 = sum_k |R_l|^2 D^2 P / ...` instead, so it
crosses far too rarely and the model cannot place halos where the data have them. Renormalising
each level -- `B_l -> r_l B_l`, `tau_l -> r_l tau_l`, `r_l = sigma_{l,D}/sigma_l` -- is EXACTLY a
rescale of `delta_l` to unit relative variance for the gate (the Hessian peak weight normalises by
its own rms, so it is scale-invariant already). `r_l` comes from `P(k)`, `D(k)` and the cascade's
analytic response only: a pure function of the configuration, never of the field.

Static test at the TRUTH: damp `x_true` by `D(k; k_max)` (the likelihood's own kernel, c = 1),
forward it with the plain and the renormalised barrier at s = 8, and compare with the truth's own
galaxy field, both filtered by the same stop's kernel `W(k; k_max)` -- what the likelihood sees --
plus `-lnL` on that stop's objective. The undamped truth is the reference.

usage: python hs_damp_barrier_test.py [SEED]
"""
import sys

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.tracer import halo_surrogate as hs
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer import hs_collapse_anneal as A

RES, BOX = 128, 250.0


def renorm_factors(ladder, kvecs, p_lin, D, wH):
    """r_l = sigma_{l,D} / sigma_l for every ladder level, from P(k) and the cascade response."""
    out = {}
    for lv in ladder.levels:
        R2 = np.abs(hs.level_response(ladder, lv.index, kvecs)) ** 2
        full = np.sum(wH * R2 * p_lin)
        damped = np.sum(wH * R2 * D ** 2 * p_lin)
        out[lv.index] = float(np.sqrt(damped / full))
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    p_lin, _, _ = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    p_lin = np.where(np.isfinite(np.asarray(p_lin)), np.asarray(p_lin), 0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kvb = np.broadcast_arrays(*kv)
    kmag = np.sqrt(sum(k ** 2 for k in kvb))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    lad = hs.build_ladder(dx, RES)
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)

    fwd0 = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    G_true = np.fft.rfftn(np.asarray(fwd0(x2s(x_true), bvec, None, 8.0)))
    Dd = G_true + np.fft.rfftn(np.random.default_rng(12345).normal(scale=np.sqrt(noise_var),
                                                                   size=(RES,) * 3))

    def score(G, km):
        W = smoothstep_taper(kmag, km, 6.0)
        band = (kmag > 0) & (kmag <= km)
        a, b = (W * G)[band], (W * G_true)[band]
        w = wH[band]
        pa, pb = np.sum(w * np.abs(a) ** 2), np.sum(w * np.abs(b) ** 2)
        r = np.sum(w * np.real(a * np.conj(b))) / np.sqrt(pa * pb)
        nll = 0.5 * norm_ll * float(np.sum(W ** 2 * wH * np.abs(G - Dd) ** 2))
        return r, pa / pb, nll

    print(f"  seed {seed}; galaxy field vs the truth's, both filtered by W(k; k_max), k <= k_max")
    print(f"  {'k_max':>6s} {'field':<34s} {'r':>7s} {'P/P_true':>9s} {'-lnL stop':>10s}   r_l (levels 4, 8, 13)")
    for km in (0.1, 0.2, 0.4, 0.6):
        D = smoothstep_taper(kmag, km, 6.0)
        r_l = renorm_factors(lad, kvb, p_lin, D, wH)
        xd = (jnp.asarray(D) * x_true).at[0, 0, 0].set(0.0)
        Bn = {l: B[l] * r_l[l] for l in B}
        tn = {l: tau[l] * r_l[l] for l in tau}
        fwdn = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, Bn, tn, sig_los)
        rows = [("undamped truth (reference)", G_true),
                ("damped truth, plain barrier", np.fft.rfftn(np.asarray(fwd0(x2s(xd), bvec, None, 8.0)))),
                ("damped truth, RENORMALISED barrier", np.fft.rfftn(np.asarray(fwdn(x2s(xd), bvec, None, 8.0))))]
        for lab, G in rows:
            r, pr, nll = score(G, km)
            print(f"  {km:6.2f} {lab:<34s} {r:7.4f} {pr:9.3f} {nll:10.1f}   "
                  + (" ".join(f"{r_l[l]:.3f}" for l in (4, 8, 13)) if "RENORM" in lab else ""),
                  flush=True)


if __name__ == "__main__":
    main()
