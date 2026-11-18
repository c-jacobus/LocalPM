"""What the IC's BAO error does to the EVOLVED matter field (2026-11-16, user: "further isolate BAO causes and impacts"): the same
white noise through the production model (one tile = the periodic box, dark matter only, lightcone) with the two-level and the
three-level IC; the two evolved matter fields are compared in fine k bins and in the correlation function around the acoustic scale.
The three-level IC matches an FFT realisation of the CAMB spectrum to < 1e-4 below k = 0.4 (ic_bao_isolation.py), so the difference
IS the two-level IC's BAO error carried through the dynamics.
    HYPPM_IC_LEVELS=2 ... python ic_bao_evolved_impact.py save      (then again with HYPPM_IC_LEVELS=3)
    python ic_bao_evolved_impact.py compare <tag>                    (host) -> results/ic_bao_evolved_impact_<tag>.json"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("IMPACT_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/bao_impact"))
OUT.mkdir(parents=True, exist_ok=True)

if sys.argv[1] == "save":
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm import physics as PH
    import jax
    C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 8))
    Mdl = LH.build(C, B)
    eps = jax.random.normal(jax.random.PRNGKey(7), Mdl["shape"], LH.DT)
    g, m = Mdl["forward"](eps)
    m = onp.asarray(m, onp.float64)
    tag = f"n{int(round(1000 / LH.DX))}_c{C}"
    onp.save(OUT / f"matter_{tag}_lev{PH.ic_levels(LH.DX)}.npy", m.astype(onp.float32))
    json.dump(dict(dx=LH.DX, C=C, mean=float(m.mean()), sigma=float(m.std() / m.mean()), skew=float(((m / m.mean() - 1) ** 3).mean() / (m.std() / m.mean()) ** 3),
                   max=float(m.max() / m.mean())), open(OUT / f"meta_{tag}_lev{PH.ic_levels(LH.DX)}.json", "w"))
    print(f"[impact] saved {tag} lev{PH.ic_levels(LH.DX)}: evolved matter sigma {m.std() / m.mean():.3f}, max {m.max() / m.mean():.0f}", flush=True)
else:
    tag = sys.argv[2]
    meta = json.load(open(OUT / f"meta_{tag}_lev3.json"))
    h = meta["dx"]
    a = onp.load(OUT / f"matter_{tag}_lev2.npy").astype(onp.float64)
    b = onp.load(OUT / f"matter_{tag}_lev3.npy").astype(onp.float64)
    a, b = a / a.mean() - 1, b / b.mean() - 1
    N = a.shape[0]; BOX = N * h
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, h); kz = 2 * onp.pi * onp.fft.rfftfreq(N, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    kF, kN = 2 * onp.pi / BOX, onp.pi / h
    edges = onp.arange(1.5 * kF, 0.65 * kN, 2 * kF)
    ib = onp.digitize(K, edges) - 1; nb = len(edges) - 1; ok = (ib >= 0) & (ib < nb)
    bs = lambda q: onp.bincount(ib[ok], (wH * q)[ok], nb)
    A, Bk = onp.fft.rfftn(a), onp.fft.rfftn(b)
    kc = bs(K) / bs(onp.ones_like(K))
    pa, pb, x = bs(abs(A) ** 2), bs(abs(Bk) ** 2), bs((A * Bk.conj()).real)
    dP, omr = pa / pb - 1, 1 - x / onp.sqrt(pa * pb)
    sys.path.insert(0, str(REPO))
    from hyppm.ic import fits_build as FB, gauss_fit as gf, baolevel as bl
    pk = gf.load_pk(); sp = bl.split(pk, FB.dewiggle(pk))
    O = sp["t_bao"](kc) / onp.sqrt(pk(kc))
    rec = dict(tag=tag, meta_lev2=json.load(open(OUT / f"meta_{tag}_lev2.json")), meta_lev3=meta, k=kc.tolist(), dP_two_over_three=dP.tolist(),
               one_minus_r=omr.tolist(), osc_fraction=O.tolist(), bands=[])
    print(f"[impact] {tag}: evolved matter, two-level IC vs three-level IC (same noise); sigma {rec['meta_lev2']['sigma']:.3f} / {meta['sigma']:.3f}", flush=True)
    print("[impact] k range     P_two / P_three - 1: rms, max      1 - r (max)     2 x |oscillation| rms (the linear expectation if all of it were lost)", flush=True)
    for lo, hi in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)):
        m_ = (kc >= lo) & (kc < hi)
        if not m_.any():
            continue
        row = dict(k_lo=lo, k_hi=hi, dP_rms=float(onp.sqrt(onp.mean(dP[m_] ** 2))), dP_max=float(onp.max(onp.abs(dP[m_]))), one_minus_r_max=float(omr[m_].max()),
                   twice_osc_rms=float(2 * onp.sqrt(onp.mean(O[m_] ** 2))), slope_on_twice_osc=float((dP[m_] * 2 * O[m_]).sum() / ((2 * O[m_]) ** 2).sum()))
        rec["bands"].append(row)
        print(f"[impact] {lo:.2f}-{hi:.2f}      {row['dP_rms']:.2e}  {row['dP_max']:.2e}          {row['one_minus_r_max']:.2e}        {row['twice_osc_rms']:.2e}   "
              f"(regression of dP on 2 x oscillation: {row['slope_on_twice_osc']:+.2f})", flush=True)

    def xi(f):
        Fq = onp.fft.rfftn(f)
        xx = onp.fft.irfftn(abs(Fq) ** 2, s=(N,) * 3) / N ** 3
        r1 = onp.minimum(onp.arange(N), N - onp.arange(N)) * h
        R = onp.sqrt(r1[:, None, None] ** 2 + r1[None, :, None] ** 2 + r1[None, None, :] ** 2)
        re = onp.arange(40.0, 170.0, 2 * h)
        j = onp.digitize(R, re) - 1; g_ = (j >= 0) & (j < len(re) - 1)
        return 0.5 * (re[:-1] + re[1:]), onp.bincount(j[g_], xx[g_], len(re) - 1) / onp.bincount(j[g_], minlength=len(re) - 1)
    rr, xa = xi(a); xb = xi(b)[1]
    rec["xi"] = dict(r=rr.tolist(), two=xa.tolist(), three=xb.tolist())
    i100 = int(onp.argmin(abs(rr - 100.0)))
    print("[impact] correlation function r^2 xi(r), two vs three: " + "  ".join(f"r {rr[i]:.0f}: {rr[i] ** 2 * xa[i]:+.2f} / {rr[i] ** 2 * xb[i]:+.2f}" for i in range(0, len(rr), 2)), flush=True)
    rec["xi_rel_diff_max_80_120"] = float(onp.max(onp.abs((xa - xb)[(rr > 80) & (rr < 120)])) / abs(xb[i100]))
    print(f"[impact] max |xi_two - xi_three| over r = 80-120 Mpc/h, relative to xi_three(100): {rec['xi_rel_diff_max_80_120']:.3f}", flush=True)
    (REPO / "results" / f"ic_bao_evolved_impact_{tag}.json").write_text(json.dumps(rec, indent=1))
