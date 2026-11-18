"""Matched comparison of the two IC generators (2026-10-19, user): LH_IC=fft (one global FFT synthesis, exact by construction)
vs LH_IC=fftfree (the chunked two-level synthesis, the default since 2026-10-19), feeding the SAME production forward: one
C = 512 (+32) chunk over the periodic 1 Gpc/h box, the same white noise eps, CIC N-body from 2LPT at a = 0.1 with 12 steps,
HEFT tracer at its reference coefficients, the same allocator. Only LH_IC (and the device mode it allows) differs.

    LH_IC=fft     python compare_ic_fft_vs_fftfree.py run fft            (host mode: the FFT path has no device mode)
    LH_IC=fftfree LH_DEVCACHE=off python compare_ic_fft_vs_fftfree.py run ff_host   (matched mode, for the cost)
    LH_IC=fftfree python compare_ic_fft_vs_fftfree.py run ff_dev        (production: full device mode)
    python compare_ic_fft_vs_fftfree.py compare fft ff_dev              (CPU) -> results/compare_ic_fft_vs_fftfree.json

run: IC fields (delta_L, psi_1, psi_2 on the whole box), the evolved lightcone matter and galaxy field, the gradient of a fixed
random cotangent, warm timings and the section profile (LH_PROF=1, both modes alike). compare: k-resolved P ratio and 1 - r
over the WHOLE periodic box (power aggregated per shell first), plus the ABSOLUTE sigma_8 / band-power check of each delta_L.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/ic_compare")
REPO = Path(__file__).resolve().parents[1]
DX = 1000.0 / 512


def run(tag):
    os.environ.setdefault("LH_NCH", "1")
    os.environ.setdefault("LH_NDEV", "1")
    os.environ.setdefault("LH_TRACER", "heft")
    os.environ["LH_PROF"] = "1"
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.lightcone import prof as PF
    import jax
    import jax.numpy as jnp
    C, B = int(os.environ.get("CMP_C", 512)), int(os.environ.get("CMP_B", 32))
    Mdl = LH.build(C, B)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
    ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
    tf, tg, secs = [], [], []
    for rep in range(3):                                  # rep 0 compiles
        PF.clear()
        t0 = time.time(); g, m, cache = Mdl["forward"](eps, keep=True); jax.block_until_ready((g, m)); t1 = time.time()
        fs = dict(PF.acc); PF.clear()
        ge = Mdl["grad_through"](eps, ct, cache); jax.block_until_ready(ge); t2 = time.time()
        secs.append((fs, dict(PF.acc)))
        tf.append(t1 - t0); tg.append(t2 - t1)
        print(f"rep {rep}: forward {t1 - t0:.2f} s, gradient {t2 - t1:.2f} s", flush=True)
        if rep < 2:
            del g, m, cache, ge
    del cache
    # the IC fields on the whole box
    Wg, icc = Mdl["ic_groups"](eps)
    ic_mode = os.environ.get("LH_IC", "fftfree")
    if ic_mode != "fftfree":
        dL, p1, p2 = (onp.asarray(v, onp.float32) for v in icc)
    else:
        P1, P2, DLw = Wg[0]
        L = C + 2 * B
        core = lambda a: a[B:B + C, B:B + C, B:B + C]
        dL = onp.asarray(core(onp.asarray(DLw)[0]), onp.float32)
        p1 = onp.asarray(core(onp.asarray(P1)[0].reshape(L, L, L, 3)), onp.float32)
        p2 = onp.asarray(core(onp.asarray(P2)[0].reshape(L, L, L, 3)), onp.float32)
    to_cf = lambda p: onp.moveaxis(p, -1, 0) if p.shape[-1] == 3 else p     # -> (3, N, N, N)
    p1, p2 = to_cf(p1), to_cf(p2)
    OUT.mkdir(parents=True, exist_ok=True)
    onp.savez(OUT / f"{tag}.npz", dL=dL, p1=p1, p2=p2, g=onp.asarray(g, onp.float32), m=onp.asarray(m, onp.float32),
              ge=onp.asarray(ge, onp.float32))
    rec = dict(tag=tag, ic_mode=ic_mode, C=C, B=B, tracer=LH.TRACER_KIND, pm_order=LH.M.PM_ORDER, a_ini=LH.M.A_INI,
               n_p=LH.NP, allocator=os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"), devcache=os.environ.get("LH_DEVCACHE", "auto"),
               t_forward_warm=min(tf[1:]), t_gradient_warm=min(tg[1:]), t_first=(tf[0], tg[0]),
               forward_sections=secs[-1][0], gradient_sections=secs[-1][1])
    (OUT / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if "sections" not in k}), flush=True)


def shells(a, b, edges):
    """k-resolved P_b / P_a - 1 and 1 - r of two fields over the whole periodic box (aggregate per shell, then ratio)."""
    A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b)
    n = a.shape
    k = [2 * onp.pi * onp.fft.fftfreq(n[0], DX), 2 * onp.pi * onp.fft.fftfreq(n[1], DX), 2 * onp.pi * onp.fft.rfftfreq(n[2], DX)]
    K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
    w = onp.full(K.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    i = onp.digitize(K, edges) - 1; ok = (i >= 0) & (i < len(edges) - 1)
    agg = lambda x: onp.bincount(i[ok], (w * x)[ok], len(edges) - 1)
    paa, pbb, pab = agg(onp.abs(A) ** 2), agg(onp.abs(Bf) ** 2), agg((A * Bf.conj()).real)
    return (pbb / paa - 1.0).tolist(), (1.0 - pab / onp.sqrt(paa * pbb)).tolist()


def absolute(dL):
    """sigma_8 and band power of delta_L against the target linear P(k) (CLAUDE.md READ FIRST), never a ratio to a run."""
    from hyppm.lightcone import chunk_hmc_mosaic as M
    n = dL.shape[0]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(dL.shape[2], DX)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    A = onp.fft.rfftn(dL.astype(onp.float64)); N = dL.size
    pk = M.gf.load_pk(); Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
    x8 = K * 8.0; W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    s8 = float(onp.sqrt((wH * abs(A) ** 2 * W8 ** 2).sum()) / N); s8e = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    bands = {}
    for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.05), (1.05, 1.61)):
        m_ = (K > lo) & (K <= hi)
        bands[f"{lo}-{hi}"] = float((wH * abs(A) ** 2)[m_].sum() * DX ** 3 / N / (wH * Pk)[m_].sum())
    return dict(sigma8=s8, sigma8_expected=s8e, ratio=s8 / s8e, band_power_ratio=bands)


def compare(ta, tb):
    a, b = onp.load(OUT / f"{ta}.npz"), onp.load(OUT / f"{tb}.npz")
    edges = onp.array([0.006, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.05, 1.3, 1.61])
    res = dict(reference=ta, test=tb, k_edges=edges.tolist(), fields={})
    for f in ("dL", "p1", "p2", "m", "g", "ge"):
        A, Bf = a[f].astype(onp.float64), b[f].astype(onp.float64)
        if A.ndim == 4:                                   # psi: power summed over the three components
            P_, R_ = [], []
            Fa = [onp.fft.rfftn(x) for x in A]; Fb = [onp.fft.rfftn(x) for x in Bf]
            n = A.shape[1:]
            k = [2 * onp.pi * onp.fft.fftfreq(n[0], DX), 2 * onp.pi * onp.fft.fftfreq(n[1], DX), 2 * onp.pi * onp.fft.rfftfreq(n[2], DX)]
            K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
            w = onp.full(K.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
            i = onp.digitize(K, edges) - 1; ok = (i >= 0) & (i < len(edges) - 1)
            agg = lambda x: onp.bincount(i[ok], (w * x)[ok], len(edges) - 1)
            paa = sum(agg(onp.abs(x) ** 2) for x in Fa); pbb = sum(agg(onp.abs(x) ** 2) for x in Fb)
            pab = sum(agg((x * y.conj()).real) for x, y in zip(Fa, Fb))
            P_, R_ = (pbb / paa - 1.0).tolist(), (1.0 - pab / onp.sqrt(paa * pbb)).tolist()
            rel = float(onp.sqrt(((Bf - A) ** 2).sum() / (A ** 2).sum()))
        else:
            if f in ("m", "g"):
                A, Bf = A / A.mean() - 1.0, Bf / Bf.mean() - 1.0
            P_, R_ = shells(A, Bf, edges)
            rel = float(onp.sqrt(((Bf - A) ** 2).sum() / (A ** 2).sum()))
        res["fields"][f] = dict(P_test_over_ref_minus_1=P_, one_minus_r=R_, rms_rel_diff=rel)
        print(f"{f:3s} rms rel diff {rel:.2e} | P-1: " + " ".join(f"{v:+.1e}" for v in P_) + " | 1-r: "
              + " ".join(f"{v:.1e}" for v in R_), flush=True)
    for t, d in ((ta, a), (tb, b)):
        res[f"absolute_{t}"] = absolute(d["dL"])
        print(f"[absolute] {t}: sigma_8 {res[f'absolute_{t}']['sigma8']:.4f} vs band-limited "
              f"{res[f'absolute_{t}']['sigma8_expected']:.4f} (ratio {res[f'absolute_{t}']['ratio']:.4f}); band P ratios "
              + " ".join(f"[{k}] {v:.3f}" for k, v in res[f'absolute_{t}']['band_power_ratio'].items()), flush=True)
    for t in sorted(p.stem for p in OUT.glob("*.json")):
        r = json.load(open(OUT / f"{t}.json"))
        res.setdefault("timings", {})[t] = {k: r[k] for k in ("ic_mode", "devcache", "allocator", "t_forward_warm", "t_gradient_warm")}
        res["timings"][t]["forward_sections"] = r["forward_sections"]; res["timings"][t]["gradient_sections"] = r["gradient_sections"]
        print(f"[time] {t:8s} ({r['ic_mode']}, devcache {r['devcache']}): forward {r['t_forward_warm']:.2f} s, gradient "
              f"{r['t_gradient_warm']:.2f} s", flush=True)
    (REPO / "results" / "compare_ic_fft_vs_fftfree.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "compare": lambda: compare(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
