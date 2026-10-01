"""Does the step anneal's low-`s` model make halos? And does it matter inside the band it fits?

The anneal grows the BullFrog step count `s: 1 -> 8` with the fitted band slaved as
`k_max(s) = k_cap s / 8`. That slaving was CALIBRATED on HEFT (LADDER_RESULTS sec 9: the `T ~ 0.99`
boundary sits at 0.05 / 0.10 / 0.20 / 0.40 for s = 1 / 2 / 4 / 8). The collapse tracer is
different in a way that matters here: its weights `p_l(q)` are computed from the initial field
and do not depend on `s` at all, but they are deposited at the particle positions `x(q; s)`, and
a few-step PM does not collapse halos. So at low `s` the right galaxies are painted at
under-collapsed positions -- diffuse clumps where the production model has compact ones.

Three measurements at the TRUTH initial field, per `s`:
  1. halo formation proxies: evolved-matter skewness, max, fraction of cells above delta = 10;
  2. `T(k; s) = sqrt(P_s / P_8)` and `r(k; s)` of the redshift-space galaxy field against s = 8;
  3. the one number that decides whether the mismatch biases the fit: the chi^2 the TRUTH would
     pay at that stop if the data were the production field, `norm * sum W^2 |D_s - D_8|^2`,
     weighted by the stop's own taper `W(k; k_max(s))`, against the number of effective modes
     the taper admits (`sum W^2 w_H`), which is the chi^2 noise alone contributes. A ratio well
     below 1 means the likelihood cannot see the difference at that stop; a ratio near or above 1
     means the optimizer can buy likelihood by distorting the IC -- prior arbitrage.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm import calibration
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.ladder_schedule import kmax_for_ngrid
from hyppm.tracer import hs_collapse_anneal as A

RES, BOX = A.RES, A.BOX
S_LIST = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
N_BAR = 3.0e-4


def main():
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    s_true = x2s(s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0))
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    k_cap = float(kmax_for_ngrid(RES, BOX))
    noise_var = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 16)
    idx = onp.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    ii, ww = idx[ok], w_H.ravel()[ok]
    kc = onp.sqrt(edges[:-1] * edges[1:])

    def spec(a, b):
        pa = onp.bincount(ii, weights=ww * onp.abs(a.ravel()[ok]) ** 2, minlength=len(kc))
        pb = onp.bincount(ii, weights=ww * onp.abs(b.ravel()[ok]) ** 2, minlength=len(kc))
        x = onp.bincount(ii, weights=ww * onp.real(a.ravel()[ok] * onp.conj(b.ravel()[ok])),
                         minlength=len(kc))
        return onp.sqrt(pa / onp.maximum(pb, 1e-300)), x / onp.sqrt(onp.maximum(pa * pb, 1e-300))

    fields = {}
    for s in S_LIST:
        d_s, d_r, rho = jax.lax.stop_gradient(fwd(s_true, bvec, None, s, with_real=True,
                                                  with_matter=True))
        fields[s] = (onp.asarray(jnp.fft.rfftn(d_s)), onp.asarray(d_r), onp.asarray(rho))
        print(f"  forwarded s = {s}", flush=True)
    D8 = fields[8.0][0]

    rows = []
    print(f"\n  {'s':>4s} {'k_max':>6s} | matter: {'skew':>6s} {'max':>6s} {'f>10':>6s} | "
          f"gal(real): {'skew':>6s} {'max':>6s} | T_g at k=0.05/0.1/0.2/0.4       | "
          f"chi2_mis / N_eff (the stop's own band)")
    for s in S_LIST:
        Ds, dr, rho = fields[s]
        sd, sk, mx, f10 = calibration.evolved_stats(rho)
        gsd, gsk, gmx, _ = calibration.evolved_stats(dr + 1.0) if False else (
            float(dr.std()), float(((dr - dr.mean()) ** 3).mean() / dr.std() ** 3),
            float(dr.max()), 0.0)
        T, r = spec(Ds, D8)
        km = k_cap * s / 8.0
        W2 = smoothstep_taper(kmag, km, 6.0) ** 2 * w_H
        chi2 = float(norm_ll * onp.sum(W2 * onp.abs(Ds - D8) ** 2))
        n_eff = float(onp.sum(W2))
        # the same at the FINAL cap, to show what the mismatch would be if the band were NOT slaved
        W2c = smoothstep_taper(kmag, k_cap, 6.0) ** 2 * w_H
        chi2c = float(norm_ll * onp.sum(W2c * onp.abs(Ds - D8) ** 2))
        n_effc = float(onp.sum(W2c))
        Tq = [float(onp.interp(onp.log(q), onp.log(kc), T)) for q in (0.05, 0.1, 0.2, 0.4)]
        # the largest k below which T and r stay within 1% in every bin
        good = (onp.abs(T - 1) < 0.01) & (r > 0.99)
        k99 = float(kc[onp.argmin(good)]) if not good.all() else float(kc[-1])
        rows.append(dict(s=s, k_max=km, k_T99=k99, matter_skew=sk, matter_max=mx, matter_f10=f10,
                         gal_skew=gsk, gal_max=gmx, T=T.tolist(), r=r.tolist(), k=kc.tolist(),
                         chi2_mis=chi2, n_eff=n_eff, chi2_ratio=chi2 / n_eff,
                         chi2_mis_at_cap=chi2c, n_eff_cap=n_effc))
        print(f"  {s:>4.1f} {km:>6.3f} | {'':8s}{sk:>6.2f} {mx:>6.1f} {100*f10:>5.2f}% | "
              f"{'':11s}{gsk:>6.2f} {gmx:>6.1f} | "
              + " ".join(f"{t:.3f}" for t in Tq)
              + f"  (T,r within 1% to k={k99:.3f}) | {chi2:9.1f} / {n_eff:8.1f} = "
              f"{chi2/n_eff:6.3f}   [unslaved, band at cap: {chi2c/n_effc:7.3f}]")

    out = Path(__file__).resolve().parent.parent / "results" / \
        "HS_ANNEAL_STEP_TRANSFER.json"
    json.dump(dict(rows=rows, k_cap=k_cap, noise_var=noise_var, n_bar=N_BAR), open(out, "w"),
              indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
