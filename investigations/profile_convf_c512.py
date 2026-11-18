"""Components of the convf step at C = 512 (L = 560, Lp = 576, NF = 608, nwin = 152), dx = 1.953, one GPU (2026-10-23)."""
import sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.gravity.split import short_range_gsum as sg, multilevel_conv as MLC
DX = 1000 / 512; L, Lp, NF, nwin, FCL = 560, 576, 608, 152, 4
DT = jnp.float32
rng = onp.random.default_rng(0)
n = L ** 3
ax = onp.arange(L, dtype=onp.float32) * DX + 16 * DX
x = jnp.asarray((onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3) + rng.normal(0, 3.0, (n, 3)).astype(onp.float32)), DT)
def tm(name, f, *a):
    f = jax.jit(f); jax.block_until_ready(f(*a)); ts = []
    for _ in range(3):
        t0 = time.time(); jax.block_until_ready(f(*a)); ts.append(time.time() - t0)
    print(f"{name}: {min(ts) * 1e3:.0f} ms", flush=True); return f(*a)
m = tm("deposit 176M on 608^3", lambda p: M.scatter_multi_scan(p, jnp.ones((n, 1), DT), NF, NF * DX, 2 ** 21, 2)[0].reshape((NF,) * 3), x)
r = tm("RS: anti-alias Gaussian (2 dx) + F=4 restriction on 608^3", lambda mm: M.lr.restrict_lagrange(M.lr.gaussian_fine(mm, 2 * DX, DX), FCL, 5), m)
Sg, Wg = MLC.tail_gaussians(float(onp.sqrt((7.2 * DX) ** 2 - (2 * DX) ** 2)), nwin * FCL * DX)
far, info = MLC.make(nwin, FCL * DX, Sg, Wg)
tm(f"far on the 152^3 window ({info['levels']} levels, sizes {info['sizes']})", far, r)
sd, _ = sg.fit_kernel_potential(1.8, DX)
_, si = sg.make_open_multilevel(sd, Lp)
u = tm("short-range potential (multilevel) on 576^3", si["potential"], m[16:16 + Lp, 16:16 + Lp, 16:16 + Lp] - 1.0)
F0 = tm("one derivative component (21 taps)", lambda uu: si["deriv"](uu, 0), u)
tm("gather one component 176M", lambda f, p: M.gather_multi(f[None], p, Lp, Lp * DX, 2 ** 21, 2), F0, x - 16 * DX)
w = jnp.zeros((nwin,) * 3, DT)
def lr_comp(w):
    s0, hf = 14, 2
    fine = M.lr.prolong_lagrange(w, FCL, 5)[s0:s0 + Lp + 2 * hf, s0:s0 + Lp + 2 * hf, s0:s0 + Lp + 2 * hf]
    g = sum(cj * jnp.roll(fine, -(j - 2), 0) for j, cj in enumerate((1 / 12, -8 / 12, 0, 8 / 12, -1 / 12)) if cj) / DX
    return g[hf:-hf, hf:-hf, hf:-hf]
tm("long-range window, one component (prolong + grad4)", lr_comp, w)
