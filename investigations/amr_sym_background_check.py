"""Diagnostic for the momentum-conserving AMR correction (QH_AMR_SYM, 2026-11-10): how well do the separately fitted 1x and 2x short-range operators
cancel on a SMOOTH field? On a 320^3 open tile (dx 1.953, the fid512 C = 256 geometry), W = the tapered mask of a random 10% of 8^3-cell blocks:
F_bg = grad SR_2(upsample W) - grad SR_1(W) (sampled on the coarse cells) against grad SR_1(W) itself -- the mean-mass term of the weighted source,
which must vanish for the correction to be physical. Also the k-dependence: the two kernels' transfer on a single low-k plane wave.
    python amr_sym_background_check.py -> results/amr_sym_background_check.json"""
import json
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
from hyppm.lightcone import chunk_hmc_mosaic as M

REPO = Path(__file__).resolve().parents[1]
DX, Lp, ABL = 1000.0 / 512, 320, 8
DT = jnp.float32
SR = {}
for r in (1, 2):
    sd, _ = M.sg.fit_kernel_potential(1.8 * r, DX / r)
    _, inf = M.sg.make_open_multilevel(sd, Lp * r, s_ratio_lo=2.5)
    SR[r] = (inf["potential"], inf["deriv"])
rng = onp.random.default_rng(0)
nb = Lp // ABL
bm = (rng.random((nb,) * 3) < 0.10).astype(onp.float32)
wf = onp.repeat(onp.repeat(onp.repeat(bm, ABL, 0), ABL, 1), ABL, 2)
tap = onp.asarray([1, 2, 3, 2, 1], onp.float32) / 9
for a in range(3):
    wf = sum(tap[j] * onp.roll(onp.pad(wf, [(2, 2) if b == a else (0, 0) for b in range(3)]), -(j - 2), a) for j in range(5))[tuple(slice(2, -2) if b == a else slice(None) for b in range(3))]
wf = jnp.asarray(wf, DT)


def force(r, field):
    u = SR[r][0](field)
    return jnp.stack([SR[r][1](u, a) for a in range(3)])


f1 = onp.asarray(jax.jit(lambda w: force(1, w))(wf), onp.float64)
f2 = onp.asarray(jax.jit(lambda w: force(2, jax.image.resize(w, (2 * Lp,) * 3, "linear")))(wf), onp.float64)
f2c = f2.reshape(3, Lp, 2, Lp, 2, Lp, 2).mean((2, 4, 6))          # fine force averaged onto the coarse cells
core = (slice(None),) + (slice(32, -32),) * 3
rms = lambda a: float(onp.sqrt((a[core] ** 2).sum(0).mean()))
rec = dict(rms_F1_of_W=rms(f1), rms_F2_minus_F1=rms(f2c - f1), ratio=rms(f2c - f1) / rms(f1))
# plane-wave transfer of each operator (k along x, interior)
for kk in (0.05, 0.1, 0.2, 0.4):
    x = (onp.arange(Lp) + 0.5) * DX
    n = round(kk * Lp * DX / (2 * onp.pi)); kq = 2 * onp.pi * n / (Lp * DX)
    w1 = jnp.asarray(onp.broadcast_to(onp.cos(kq * x)[:, None, None], (Lp,) * 3).copy(), DT)
    xf = (onp.arange(2 * Lp) + 0.5) * DX / 2
    w2 = jnp.asarray(onp.broadcast_to(onp.cos(kq * xf)[:, None, None], (2 * Lp,) * 3).copy(), DT)
    a1 = onp.asarray(jax.jit(lambda w: force(1, w)[0])(w1), onp.float64)[64:-64, 160, 160]
    a2 = onp.asarray(jax.jit(lambda w: force(2, w)[0])(w2), onp.float64)[128:-128:2, 320, 320]
    rec[f"transfer_ratio_k{kq:.3f}"] = float((a2 * a1).sum() / (a1 * a1).sum())
print(json.dumps(rec, indent=1))
(REPO / "results" / "amr_sym_background_check.json").write_text(json.dumps(rec, indent=1))
