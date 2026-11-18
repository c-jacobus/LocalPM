"""Where the FFT-free IC's remaining error comes from, level by level, and what the BAO level buys (2026-11-16, user: "further isolate
BAO causes and impacts"). Gate-path synthesis (hyppm.ic.synthesis: fine chunked + coarse + BAO level, the same operators and fits as
the production stage), on the host / CPU; FFTs in the analysis only.

From ONE white-noise field on a periodic RES^3 box at grid spacing 1000 / N_PER_GPC:
  three   the three-level synthesis (fits tag ..._bao3), with its parts kept apart: fine + coarse (broadband) and the BAO level
  two     the two-level synthesis (broadband fine level, the oscillation left to the coarse level)
  ref     the FFT realisation with the CAMB table;  ref_bb  the FFT realisation of the BROADBAND target the fine / coarse levels are
          fitted to (baolevel.split);  ref_bao = ref - ref_bb  the oscillation's own realisation
(1) transfer error E(k) = <model, ref> / <ref, ref> - 1 in FINE bins (2 k_F: the oscillation's period is 0.06 h/Mpc), for both.
(2) the split:  broadband error  = (fine + coarse) against ref_bb;   BAO-level RESPONSE R(k) = <bao part, ref_bao> / <ref_bao, ref_bao>
    (1 = the oscillation fully reproduced, 0 = absent) and its contribution to the total error, (R - 1) T_bao / T.
(3) the correlation function around the acoustic scale: xi(r) of each field, and the feature itself, xi_ref - xi_ref_bb.
    ISO_N=256 ISO_RES=256 python ic_bao_isolation.py -> results/ic_bao_isolation_n{N}_r{RES}.json, figures/ic_bao_isolation_n{N}_r{RES}.png"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import physics as PH
from hyppm.ic import fits_build as FB, gauss_fit as gf, synthesis as sy, twolevel as tl, baolevel as bl

REPO = Path(__file__).resolve().parents[1]
NPG, RES = int(os.environ.get("ISO_N", 256)), int(os.environ.get("ISO_RES", 256))
h = 1000.0 / NPG
BOX = RES * h
assert PH.diffpm_on()
pk = gf.load_pk()
F3 = FB.cached(h, PH.SPECTRUM_TAG + os.environ.get("ISO_TAG3", "_bao3"), gf.load_pk)
F2 = FB.cached(h, PH.SPECTRUM_TAG, gf.load_pk)
sp = bl.split(pk, FB.dewiggle(pk))
eps = jax.random.normal(jax.random.PRNGKey(7), (RES,) * 3, jnp.float32)
f64 = lambda a: onp.asarray(a, onp.float64)
d3, _, parts = sy.synthesize_two_level(eps, F3["spec"], F3["cd"], F3["cp"], nc=2, n_cycles=16, kernel_rank=12, bao=F3["bao"])
d3 = f64(d3)
bb3 = f64(parts["fine_delta"]) + f64(parts["coarse_delta"])
bao3 = f64(parts["bao_delta"])
del parts
d2 = f64(sy.synthesize_two_level(eps, F2["spec"], F2["cd"], F2["cp"], nc=2, n_cycles=16, kernel_rank=12)[0])
eh = f64(eps)
ref = tl.global_reference(eh, h, pk)[0]
ref_bb = tl.global_reference(eh, h, sp["pk_bb"])[0]
ref_bao = ref - ref_bb

k1 = 2 * onp.pi * onp.fft.fftfreq(RES, h)
kz = 2 * onp.pi * onp.fft.rfftfreq(RES, h)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0
if RES % 2 == 0:
    wH[..., -1] = 1.0
kN, kF = onp.pi / h, 2 * onp.pi / BOX
edges = onp.arange(1.5 * kF, 0.65 * kN, 2 * kF)
ib = onp.digitize(K, edges) - 1
nb = len(edges) - 1
ok = (ib >= 0) & (ib < nb)
bsum = lambda q: onp.bincount(ib[ok], (wH * q)[ok], nb)
Fk = {n_: onp.fft.rfftn(f) for n_, f in dict(d3=d3, d2=d2, ref=ref, bb3=bb3, bao3=bao3, ref_bb=ref_bb, ref_bao=ref_bao).items()}
cross = lambda a, b: bsum((Fk[a] * Fk[b].conj()).real)
kc = bsum(K) / bsum(onp.ones_like(K))
Pref = cross("ref", "ref")
E3, E2 = cross("d3", "ref") / Pref - 1, cross("d2", "ref") / Pref - 1
P3, P2 = cross("d3", "d3") / Pref - 1, cross("d2", "d2") / Pref - 1
Ebb = cross("bb3", "ref_bb") / cross("ref_bb", "ref_bb") - 1                      # the broadband levels against their own target
Rbao = cross("bao3", "ref_bao") / cross("ref_bao", "ref_bao")                     # the BAO level's response
O = sp["t_bao"](kc) / onp.sqrt(pk(kc))                                            # the oscillation as a fraction of T
contrib_bao = (Rbao - 1) * O
rec = dict(n_per_gpc=NPG, res=RES, dx=h, box=BOX, k=kc.tolist(), osc_fraction=O.tolist(), E_three=E3.tolist(), E_two=E2.tolist(),
           dP_three=P3.tolist(), dP_two=P2.tolist(), E_broadband_levels=Ebb.tolist(), R_bao_level=Rbao.tolist(), contrib_bao_level=contrib_bao.tolist(),
           k_bao_grid_nyquist=float(onp.pi / bl.H_BAO), k_coarse_nyquist=float(onp.pi / (4 * h)))
print(f"[iso] {NPG} per Gpc/h, {RES}^3 ({BOX:.0f} Mpc/h); coarse Nyquist {rec['k_coarse_nyquist']:.3f}, BAO-grid Nyquist {rec['k_bao_grid_nyquist']:.3f}; "
      f"fine bins of {2 * kF:.4f} h/Mpc", flush=True)
rng = [(0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, min(0.5, 0.65 * kN))]
rms = lambda v, m: float(onp.sqrt(onp.mean(v[m] ** 2))) if m.any() else float("nan")
rec["bands"] = []
print("[iso] k range      |osc| rms   E_two rms   E_three rms   broadband-levels rms   BAO response (mean)   BAO-level contribution rms", flush=True)
for lo, hi in rng:
    m = (kc >= lo) & (kc < hi)
    if not m.any():
        continue
    w = O[m] ** 2
    row = dict(k_lo=lo, k_hi=hi, osc_rms=rms(O, m), E_two_rms=rms(E2, m), E_three_rms=rms(E3, m), E_broadband_rms=rms(Ebb, m),
               R_bao_weighted=float((Rbao[m] * w).sum() / w.sum()), contrib_bao_rms=rms(contrib_bao, m),
               # how much of the two-level error is the oscillation: the regression slope of E_two on the oscillation fraction
               E_two_slope_on_osc=float((E2[m] * O[m]).sum() / (O[m] ** 2).sum()), E_three_slope_on_osc=float((E3[m] * O[m]).sum() / (O[m] ** 2).sum()))
    rec["bands"].append(row)
    print(f"[iso] {lo:.2f}-{hi:.2f}     {row['osc_rms']:.2e}    {row['E_two_rms']:.2e}    {row['E_three_rms']:.2e}      {row['E_broadband_rms']:.2e}              "
          f"{row['R_bao_weighted']:.3f}                 {row['contrib_bao_rms']:.2e}      (slope on the oscillation: two {row['E_two_slope_on_osc']:+.2f}, three {row['E_three_slope_on_osc']:+.3f})", flush=True)

# (3) correlation function around the acoustic scale
def xi(f):
    A = onp.fft.rfftn(f)
    x = onp.fft.irfftn(abs(A) ** 2, s=(RES,) * 3) / RES ** 3
    r1 = onp.minimum(onp.arange(RES), RES - onp.arange(RES)) * h
    R = onp.sqrt(r1[:, None, None] ** 2 + r1[None, :, None] ** 2 + r1[None, None, :] ** 2)
    re = onp.arange(40.0, 170.0, 2 * h)
    j = onp.digitize(R, re) - 1
    g = (j >= 0) & (j < len(re) - 1)
    return 0.5 * (re[:-1] + re[1:]), onp.bincount(j[g], x[g], len(re) - 1) / onp.bincount(j[g], minlength=len(re) - 1)


rr, x_ref = xi(ref)
x_bb, x3, x2 = xi(ref_bb)[1], xi(d3)[1], xi(d2)[1]
feat = x_ref - x_bb
rec["xi"] = dict(r=rr.tolist(), ref=x_ref.tolist(), ref_broadband=x_bb.tolist(), three=x3.tolist(), two=x2.tolist())
pkk = int(onp.argmax(feat))
rec["xi_feature"] = dict(r_peak=float(rr[pkk]), feature_peak=float(feat[pkk]), xi_ref_at_peak=float(x_ref[pkk]),
                         three_err_over_feature_max=float(onp.max(onp.abs(x3 - x_ref)) / feat[pkk]), two_err_over_feature_max=float(onp.max(onp.abs(x2 - x_ref)) / feat[pkk]),
                         three_err_over_feature_at_peak=float((x3 - x_ref)[pkk] / feat[pkk]), two_err_over_feature_at_peak=float((x2 - x_ref)[pkk] / feat[pkk]))
print(f"[iso] correlation function: the acoustic feature (xi_CAMB - xi_broadband) peaks at r = {rr[pkk]:.0f} Mpc/h with {feat[pkk]:.3e} "
      f"(xi itself {x_ref[pkk]:.3e}); model error as a fraction of the feature's peak, max over r = 40-170: two-level "
      f"{rec['xi_feature']['two_err_over_feature_max']:.3f}, three-level {rec['xi_feature']['three_err_over_feature_max']:.4f}", flush=True)
print("[iso]   r:        " + " ".join(f"{v:9.0f}" for v in rr[::2]), flush=True)
print("[iso]   feature:  " + " ".join(f"{v:+9.2e}" for v in feat[::2]), flush=True)
print("[iso]   two-ref:  " + " ".join(f"{v:+9.2e}" for v in (x2 - x_ref)[::2]), flush=True)
print("[iso]   three-ref:" + " ".join(f"{v:+9.2e}" for v in (x3 - x_ref)[::2]), flush=True)
tag = f"n{NPG}_r{RES}" + os.environ.get("ISO_SUFFIX", "")
(REPO / "results" / f"ic_bao_isolation_{tag}.json").write_text(json.dumps(rec, indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(kc, O, color="0.6", lw=1, label="oscillation / T (what must be carried)")
    ax[0].plot(kc, E2, lw=1, label="two-level transfer error")
    ax[0].plot(kc, E3, lw=1, label="three-level transfer error")
    for v, n_ in ((rec["k_coarse_nyquist"], "coarse Nyquist"), (rec["k_bao_grid_nyquist"], "BAO-grid Nyquist")):
        if v < kc.max():
            ax[0].axvline(v, color="k", ls=":", lw=0.7); ax[0].text(v, ax[0].get_ylim()[1] * 0.9, n_, rotation=90, fontsize=7, va="top")
    ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("fraction of T"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("transfer error vs FFT + CAMB")
    ax[1].plot(kc, Rbao, lw=1, label="BAO-level response (1 = reproduced)")
    ax[1].plot(kc, 1 + 100 * Ebb, lw=1, label="1 + 100 x broadband-levels error")
    ax[1].axhline(1, color="k", lw=0.5); ax[1].set_ylim(-0.5, 2.0); ax[1].set_xlabel("k [h/Mpc]"); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("level by level")
    ax[2].plot(rr, rr ** 2 * x_ref, "k-", lw=1, label="FFT + CAMB"); ax[2].plot(rr, rr ** 2 * x_bb, "k--", lw=0.8, label="FFT + broadband")
    ax[2].plot(rr, rr ** 2 * x2, lw=1, label="two-level"); ax[2].plot(rr, rr ** 2 * x3, lw=1, ls="-.", label="three-level")
    ax[2].set_xlabel("r [Mpc/h]"); ax[2].set_ylabel("r^2 xi(r)"); ax[2].legend(frameon=False, fontsize=8); ax[2].set_title("acoustic feature (same noise)")
    fig.suptitle(f"FFT-free IC, BAO isolation: {NPG} per Gpc/h, {BOX:.0f} Mpc/h box")
    fig.tight_layout()
    (REPO / "figures").mkdir(exist_ok=True)
    fig.savefig(REPO / "figures" / f"ic_bao_isolation_{tag}.png", dpi=130)
except Exception as e:                                      # noqa: BLE001
    print("[iso] figure not written:", e, flush=True)
