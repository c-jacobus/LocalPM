"""Is the P3M gradient usable for HMC? Leapfrog energy conservation on a real field-level posterior (2026-11-21, user: "return to
optimizing the P3M matrix algebra and gradient flow"; P3M_HALO_CORRECTION_DESIGN.md sec 14.5 item 1 -> 14.8).

Model: the production tile (C = 128 + 16, G = 16, 1x convf, 16 steps from a = 0.05, DM output), with or without LH_PP and with the exact or
the softened pair adjoint (LH_PP_GRAD). Posterior on the IC noise eps:
    U(eps) = 0.5 |eps|^2 + 0.5 |F delta(eps) - d|^2 / sigma^2,   d = F delta(eps_true) + sigma n,   F = Gaussian smoothing at HMC_R Mpc/h
(F applied with an FFT on the output: an analysis-side filter, not part of the model). Leapfrog (identity mass) from eps_true with momentum
p ~ N(0, I): L steps at step size e, H = U + 0.5 |p|^2 evaluated EXACTLY (the true U of that model); the gradient is the model's
(exact or surrogate). |dH| vs e per model: a gradient that drives HMC well keeps |dH| small at a given e; a chaotic exact adjoint forces a
smaller e; a surrogate shows its mismatch as a floor in |dH| as e -> 0.
    LH_PP=0|1 [LH_PP_GRAD=0.25] HMC_TAG=name python gate_lc_p3m_hmc.py   -> results/gate_lc_p3m_hmc.json (one entry per HMC_TAG)
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("LH_NCH", "1")
os.environ.setdefault("LH_NDEV", "1")
os.environ.setdefault("LH_TRACER", "none")
os.environ.setdefault("CH_GHOST", "16")
os.environ.setdefault("LH_NP", "16")
os.environ.setdefault("CH_A_INI", "0.05")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "gate_lc_p3m_hmc.json"
TAG = os.environ.get("HMC_TAG", "pp" + os.environ.get("LH_PP", "0") + ("_g" + os.environ["LH_PP_GRAD"] if os.environ.get("LH_PP_GRAD") else ""))
C, B = int(os.environ.get("HMC_C", 128)), int(os.environ.get("HMC_B", 16))
R = float(os.environ.get("HMC_R", 2.0))
SIG = float(os.environ.get("HMC_SIG", 0.1))
L = int(os.environ.get("HMC_L", 10))
EPS = [float(v) for v in os.environ.get("HMC_EPS", "0.001 0.002 0.004 0.008 0.016 0.032").split()]
NSEED = int(os.environ.get("HMC_NSEED", 2))

Mdl = LH.build(C, B)
shape = Mdl["shape"]
eps_true = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
out0 = Mdl["forward"](eps_true)[0]
oshape = out0.shape
k = [2 * onp.pi * onp.fft.fftfreq(n, LH.DX) for n in oshape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(oshape[-1], LH.DX)]
K2 = jnp.asarray(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2, jnp.float32)
W = jnp.exp(-0.5 * K2 * R ** 2)


def filt(f):
    return jnp.fft.irfftn(jnp.fft.rfftn(f.astype(jnp.float32)) * W, s=oshape).astype(jnp.float32)


d = filt(out0) + SIG * jax.random.normal(jax.random.PRNGKey(7), oshape, jnp.float32)
d0 = onp.asarray(out0, onp.float64)
print(f"[hmc {TAG}] output sigma {d0.std():.3f} skew {((d0 - d0.mean()) ** 3).mean() / d0.std() ** 3:+.1f} max {d0.max():.0f}; "
      f"filtered field rms {float(jnp.std(filt(out0))):.3f}, noise sigma {SIG}", flush=True)


def U_and_grad(e):
    e = jnp.array(e, copy=True)                    # the tile may donate its inputs: never hand it an array the leapfrog keeps
    out, m, cache = Mdl["forward"](jnp.array(e, copy=True), keep=True)
    r = filt(out) - d
    U = 0.5 * float(jnp.sum(e.astype(jnp.float64) ** 2)) + 0.5 * float(jnp.sum(r.astype(jnp.float64) ** 2)) / SIG ** 2
    ct = (filt(r) / SIG ** 2).astype(out.dtype)
    g = Mdl["grad_through"](jnp.array(e, copy=True), ct, cache)
    del cache
    return U, e + g


U0, g0 = U_and_grad(eps_true)
print(f"[hmc {TAG}] U(eps_true) {U0:.4e} (N = {int(onp.prod(shape))}); |grad U| {float(jnp.linalg.norm(g0)):.4e}", flush=True)
rows = []
t0 = time.time()
for s in range(NSEED):
    p0 = jax.random.normal(jax.random.PRNGKey(100 + s), shape, LH.DT)
    for e in EPS:
        x, p, g = eps_true, p0, g0
        H0 = U0 + 0.5 * float(jnp.sum(p0.astype(jnp.float64) ** 2))
        p = p - 0.5 * e * g
        for i in range(L):
            x = x + e * p
            U, g = U_and_grad(x)
            p = p - (e if i < L - 1 else 0.5 * e) * g
        H1 = U + 0.5 * float(jnp.sum(p.astype(jnp.float64) ** 2))
        rows.append(dict(seed=s, eps=e, dH=H1 - H0))
        print(f"[hmc {TAG}] seed {s} e {e:.4f}: dH {H1 - H0:+.4e}  (acc. prob {min(1.0, float(onp.exp(-(H1 - H0)))):.3f})", flush=True)
rec = json.loads(RES.read_text()) if RES.exists() else {}
rec[TAG] = dict(C=C, B=B, R=R, sigma=SIG, L=L, U_true=U0, grad_norm=float(jnp.linalg.norm(g0)), rows=rows, t=time.time() - t0,
                lh_pp=os.environ.get("LH_PP", "0"), lh_pp_grad=os.environ.get("LH_PP_GRAD", ""))
RES.write_text(json.dumps(rec, indent=1))
print(f"[hmc {TAG}] done {time.time() - t0:.0f} s", flush=True)
