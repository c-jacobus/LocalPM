"""Gradient gates of the P3M option in the production tile (LH_PP; hyppm/gravity/p3m.py; 2026-11-21, P3M_HALO_CORRECTION_DESIGN.md sec 14).
Run once with LH_PP=0 and once with LH_PP=1 (same seeds), then MODE=compare:
  run     : the tile (matter output, LH_TRACER=none, C = 256 + 16, 1x convf), L = <ct, delta(eps)>; grad_through -> dL/deps; central finite
            differences along 3 random unit directions at h = 0.3 / 0.1 / 0.03 (the analytic gradient must match the FD);
            saves dL/deps and delta to scratch.
  compare : the scale-mixing test -- dL/deps with pairs vs without, in Fourier bands of the IC noise grid: their cross-correlation r(k)
            and amplitude ratio. The pair term is compact (r < 2 dx), so the gradient it adds must live at small scales: r -> 1 and
            ratio -> 1 at low k (no leakage of the pair term's small-scale structure into large-scale gradients).
    LH_PP=0 python gate_lc_p3m_grad.py run ; LH_PP=1 python gate_lc_p3m_grad.py run ; python gate_lc_p3m_grad.py compare
    -> results/gate_lc_p3m_grad.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/p3m_gate")
REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "gate_lc_p3m_grad.json"


def run():
    os.environ.setdefault("LH_NCH", "1")
    os.environ.setdefault("LH_TRACER", "none")
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    import jax.numpy as jnp
    C, B = int(os.environ.get("GG_C", 256)), int(os.environ.get("GG_B", 16))
    Mdl = LH.build(C, B)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
    out, _m, cache = Mdl["forward"](eps, keep=True)
    ct = onp.asarray(jax.random.normal(jax.random.PRNGKey(1), out.shape, jnp.float32), onp.float64)
    RS = float(os.environ.get("GG_CT_RS", 0))
    if RS > 0:                     # a LARGE-SCALE observable: ct Gaussian-smoothed at RS Mpc/h (the scale-mixing test's input)
        kk = [2 * onp.pi * onp.fft.fftfreq(nn, LH.DX) for nn in ct.shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(ct.shape[-1], LH.DX)]
        K2 = kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2
        ct = onp.fft.irfftn(onp.fft.rfftn(ct) * onp.exp(-0.5 * K2 * RS ** 2), s=ct.shape)
        ct = ct / onp.sqrt((ct ** 2).mean())
    ct = jnp.asarray(ct.astype(onp.float32))
    L = lambda e: float(jnp.sum(Mdl["forward"](e)[0].astype(jnp.float64) * ct))
    ge = onp.asarray(Mdl["grad_through"](eps, ct, cache), onp.float64)
    d = onp.asarray(out, onp.float32)
    del cache
    pp = os.environ.get("LH_PP", "0")
    print(f"[gate] LH_PP={pp}: output field sigma {d.std():.3f} skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.1f} max {d.max():.0f}; "
          f"|dL/deps| {onp.sqrt((ge ** 2).sum()):.4e}", flush=True)
    rows = []
    for j in range(3 if os.environ.get("GG_FD", "1") == "1" else 0):
        v = onp.asarray(jax.random.normal(jax.random.PRNGKey(10 + j), shape, jnp.float32), onp.float64)
        v /= onp.sqrt((v ** 2).sum())
        an = float((ge * v).sum())
        for h in (3e-1, 1e-1, 3e-2):
            vj = jnp.asarray(v, LH.DT)
            fd = (L(eps + h * vj) - L(eps - h * vj)) / (2 * h)
            rows.append(dict(dir=j, h=h, analytic=an, fd=fd, rel=abs(fd - an) / abs(an)))
            print(f"[gate] LH_PP={pp} dir {j} h {h:.0e}: analytic {an:+.6e} fd {fd:+.6e} rel {rows[-1]['rel']:.2e}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    TAG = os.environ.get("GG_TAG", "")
    onp.save(OUT / f"ge_pp{pp}{TAG}.npy", ge.astype(onp.float32))
    onp.save(OUT / f"delta_pp{pp}.npy", d)
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    rec[f"pp{pp}{TAG}"] = dict(C=C, B=B, shape=list(shape), rows=rows, best_rel_per_dir=[min((r["rel"] for r in rows if r["dir"] == j), default=None) for j in range(3)],
                          delta=dict(sigma=float(d.std()), max=float(d.max())))
    RES.write_text(json.dumps(rec, indent=1))


def compare():
    TAG = os.environ.get("GG_TAG", "")
    a, b = onp.load(OUT / f"ge_pp0{TAG}.npy").astype(onp.float64), onp.load(OUT / f"ge_pp1{TAG}.npy").astype(onp.float64)
    sh = a.shape
    n = int(round(onp.prod(sh) ** (1 / 3)))
    if a.ndim != 3:
        a, b = a.reshape((n,) * 3), b.reshape((n,) * 3)
    dx = 1000.0 / 512
    A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b)
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(n, dx)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    edges = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.61]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi) & (K > 0)
        if not s.any():
            continue
        ab = (A[s] * onp.conj(Bf[s])).real.sum(); aa = (onp.abs(A[s]) ** 2).sum(); bb = (onp.abs(Bf[s]) ** 2).sum()
        dd = (onp.abs(Bf[s] - A[s]) ** 2).sum()
        rows.append(dict(k_lo=lo, k_hi=hi, r=float(ab / onp.sqrt(aa * bb)), amp_ratio=float(onp.sqrt(bb / aa)), diff_frac=float(onp.sqrt(dd / aa)),
                         n=int(s.sum())))
        print(f"[scale] k {lo:.2f}-{hi:.2f}: r(grad pp, grad no-pp) {rows[-1]['r']:.6f}, amplitude ratio {rows[-1]['amp_ratio']:.4f}, "
              f"|difference| / |grad| {rows[-1]['diff_frac']:.3e}", flush=True)
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    rec[f"scale_mixing{TAG}"] = rows
    RES.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    run() if MODE == "run" else compare()
