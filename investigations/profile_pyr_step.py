"""Per-component time of one 2x-mesh chunk-step with the pyramid short range (2026-11-04), C = 256 + 24, 8-cell ghosts, CIC, dx 0.98,
fine mesh dx / 2, one GPU, float32 -- the same particle load as profile_conv_step.py (which times the conv + multilevel step):
fine deposit; lattice-mesh (NF^3 padded) deposit + long range (anti-alias, F = 4 restriction, far field); pyramid potential with the
long range merged (Pallas fine passes); fine derivative; one 3-channel fine gather.
    python profile_pyr_step.py   -> results/profile_pyr_step_mf2_dx0.98.json"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.gravity.split import short_range_gsum as sg, multilevel_conv as MLC, pyramid_sr as PY
from hyppm.paint_gather import scatter_multi_scan, gather_multi

MF, DX = 2, 1000 / 1024
C, B, G, FCL, HCW = 256, 24, 8, 4, 4
L, Lp = C + 2 * B, C + 2 * B + 2 * G
Lm = Lp * MF
nwin = Lp // FCL + 2 * HCW
NF = FCL * nwin
PADF = FCL * HCW
DT = jnp.float32
rng = onp.random.default_rng(0)
ax = onp.arange(L) * DX
q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
x = jnp.asarray(q + G * DX + rng.normal(0, 2.5, q.shape), DT)
ng = Lp ** 3 - L ** 3
gp = jnp.asarray(rng.uniform(0, Lp * DX, (ng, 3)), DT)
sd, _ = sg.fit_kernel_potential(1.8 * MF, DX / MF)
pot, info = PY.make(sd, Lm, s_r=1.2, pallas_fine=True)
Sg, Wg = MLC.tail_gaussians(float(onp.sqrt((7.2 * DX) ** 2 - (2 * DX) ** 2)), nwin * FCL * DX)
far, _ = MLC.make(nwin, FCL * DX, Sg, Wg)
chs = 2 ** 21
BOXL, BOXF = Lp * DX, NF * DX


def dep_f(xx):
    pos = jnp.concatenate([xx, gp])
    return scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), Lm, BOXL, chs, 2)[0].reshape((Lm,) * 3) * 8.0 - 1.0


def lr(xx):
    pos = jnp.concatenate([xx + PADF * DX, gp + PADF * DX])
    m = scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), NF, BOXF, chs, 2)[0].reshape((NF,) * 3)
    return far(M.lr.restrict_lagrange(M.lr.gaussian_fine(m, 2 * DX, DX), FCL, 5))


def pyr(m, w):
    return pot(m, extra=-M.lr.prolong_lagrange(w, FCL, 5))


def der(U):
    return PY.force_from(U, sd[1], info["out_halo"], pallas=True)


def gat(F, xx):
    return gather_multi(F, xx, Lm, BOXL, chs, 2)


def tm(f, *a):
    f = jax.jit(f); r = f(*a); jax.block_until_ready(r); b = 1e9
    for _ in range(5):
        t0 = time.time(); jax.block_until_ready(f(*a)); b = min(b, time.time() - t0)
    return b * 1e3, r


out = {}
out["deposit_fine"], m = tm(dep_f, x)
out["lr_deposit_and_far"], w = tm(lr, x)
out["pyramid_potential_with_lr"], U = tm(pyr, m, w)
out["fine_derivative"], F = tm(der, U)
out["gather_fine_3ch"], _ = tm(gat, F, x)
out["step_total"] = sum(out.values())
out["step_fused_one_jit"], _ = tm(lambda xx: gat(der(pyr(dep_f(xx), lr(xx))), xx), x)
print("pyramid 2x step: " + ", ".join(f"{k} {v:.1f} ms" for k, v in out.items()), flush=True)
json.dump(dict(MF=MF, DX=DX, ms=out, pyramid=info["per_level"], gpu=jax.devices()[0].device_kind),
          open(Path(__file__).resolve().parents[1] / "results" / "profile_pyr_step_mf2_dx0.98.json", "w"), indent=1)
