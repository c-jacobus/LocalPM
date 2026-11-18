"""Can the AMR refinement set be PREDEFINED from the 2LPT ICs? (2026-11-10, user: "lets try the Eulerian AMR then, can this graph be predefined
based on the 2LPT ICs for better compilation and smoother performance?")

Same production chunk and the same dF = F_2x - F_1x at the last step as amr_need_map.py (C = 256 + 32, open tile, convf, 12 steps, PGD off).
Eulerian 8^3-cell blocks (15.6 Mpc/h) are ranked by several SCORES and, at fixed block budgets (fraction of blocks refined), we report the
fraction of the correction power |dF|^2 (core particles) that falls in the chosen blocks at the TRUE final positions:
  oracle      blocks ranked by their own dF^2 (upper bound)
  live_cnt2   sum over the block's cells of n_cell^2 at the TRUE final positions (a per-step dynamic mask: known only during the run)
  lpt_cnt2    the same statistic at the 2LPT positions extrapolated to the final epoch (known from the ICs, before any dynamics)
  lpt_cnt     2LPT particle count per block
  lpt_cnt2+dK the 2LPT mask dilated by K blocks (26-neighbour), budget counted AFTER dilation
Also: the 2LPT-predicted mask's overlap with the live mask, and the fraction of dF^2 within one block of the 2LPT mask.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_PGD=off LH_NP=12 python amr_lpt_mask.py -> results/amr_lpt_mask.json"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 32))
BL = int(os.environ.get("AMR_BLOCK", 8))
CAP = {}
_orig = LH.make_lc_chunk


def _wrap(*a, **k):
    LC = _orig(*a, **k)
    CAP.setdefault("mk", (a, k))
    f = LC["fwd"]

    def fwd(*args):
        CAP.setdefault("args", args)
        return f(*args)
    LC["fwd"] = fwd
    CAP["LC"] = LC
    return LC


LH.make_lc_chunk = _wrap
assert LH.MF == 1
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
jax.block_until_ready(Mdl["forward"](eps)[0])
LC1, args = CAP["LC"], CAP["args"]
a_mk, k_mk = CAP["mk"]
LC2 = _orig(*a_mk, **dict(k_mk, mf=2))
one = lambda a: a[0] if hasattr(a, "shape") and a.ndim and a.shape[0] == LH.NDEV else a
p1, p2, dL, FL = (one(a) for a in args[:4])
obs = one(args[6])
L = LC1["L"]
q, own = LH.lattice_q_own(L, B, C, onp.asarray(p1).reshape(-1)[0])
R1 = LC1["CH"]["raw"]
NP = LH.NP

x, pi, st, Bk = jax.jit(lambda p1, p2, FL, q, obs: LC1["raw"]["dynamics_lc"](p1, p2, FL, q, obs))(p1, p2, FL, q, obs)
(p1i, p1g), (p2i, p2g) = R1["psi_split"](p1), R1["psi_split"](p2)
k = NP - 1
gpos = R1["ghost_pos"](p1g, p2g, k)
F1 = onp.asarray(jax.jit(LC1["raw"]["convf"]["accel"])(x, gpos, Bk[k]), onp.float64)
F2 = onp.asarray(jax.jit(LC2["raw"]["convf"]["accel"])(x, gpos, Bk[k]), onp.float64)
own_h = onp.asarray(own) > 0
w = ((F2 - F1) ** 2).sum(1) * own_h
tot = w.sum()

# 2LPT positions extrapolated to the final epoch (growth_is reads M.A_INI at call time)
a_ini = M.A_INI
M.A_INI = float(M.A_END)
x_lpt = onp.asarray(jax.jit(lambda q, a, b: LC1["raw"]["growth_is"](q, a, b)[0])(q, p1i, p2i), onp.float64)
M.A_INI = a_ini
x_fin = onp.asarray(x, onp.float64)
BOXL = L * LH.DX
nb = -(-L // BL)
NB = nb ** 3


def cells(xx):
    return onp.floor(onp.mod(xx, BOXL) / LH.DX).astype(onp.int64) % L


def bkey(ix):
    return (ix[:, 0] // BL) * nb * nb + (ix[:, 1] // BL) * nb + ix[:, 2] // BL


def cnt2_score(xx):
    ix = cells(xx)
    cnt = onp.zeros((L,) * 3); onp.add.at(cnt, (ix[:, 0], ix[:, 1], ix[:, 2]), 1.0)
    ci = onp.indices((L,) * 3).reshape(3, -1).T
    return onp.bincount(bkey(ci), weights=(cnt ** 2).reshape(-1), minlength=NB), onp.bincount(bkey(ix), minlength=NB).astype(float)


ix_fin = cells(x_fin)
key_fin = bkey(ix_fin)
wb = onp.bincount(key_fin, weights=w, minlength=NB)                     # the correction power per Eulerian block (true positions)
live2, _ = cnt2_score(x_fin)
lpt2, lptc = cnt2_score(x_lpt)
bi = onp.stack(onp.unravel_index(onp.arange(NB), (nb,) * 3), 1)


def dilate(mask, K):
    m = mask.reshape((nb,) * 3)
    out = m.copy()
    for dx in range(-K, K + 1):
        for dy in range(-K, K + 1):
            for dz in range(-K, K + 1):
                sh = m
                # no wrap: the chunk is open; shift with zero fill
                sh = onp.roll(sh, (dx, dy, dz), (0, 1, 2))
                if dx > 0: sh[:dx] = False
                if dx < 0: sh[dx:] = False
                if dy > 0: sh[:, :dy] = False
                if dy < 0: sh[:, dy:] = False
                if dz > 0: sh[:, :, :dz] = False
                if dz < 0: sh[:, :, dz:] = False
                out |= sh
    return out.reshape(-1)


def top(score, frac):
    n = max(1, int(round(frac * NB)))
    m = onp.zeros(NB, bool); m[onp.argsort(score)[::-1][:n]] = True
    return m


def top_dilated(score, frac, K):
    """largest seed set whose K-dilation stays within the budget"""
    lo, hi = 1, NB
    best = dilate(top(score, 1.0 / NB), K)
    while lo <= hi:
        mid = (lo + hi) // 2
        m = dilate(top(score, mid / NB), K)
        if m.sum() <= frac * NB:
            best, lo = m, mid + 1
        else:
            hi = mid - 1
    return best


budgets = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
rec = dict(C=C, B=B, NP=NP, block_cells=BL, block_mpc=BL * LH.DX, n_blocks=int(NB), budgets=budgets, captured={})
scores = dict(oracle=wb, live_cnt2=live2, lpt_cnt2=lpt2, lpt_cnt=lptc)
for name, s in scores.items():
    rec["captured"][name] = [float(wb[top(s, f)].sum() / tot) for f in budgets]
for K in (1,):
    rec["captured"][f"lpt_cnt2+d{K}"] = [float(wb[top_dilated(lpt2, f, K)].sum() / tot) for f in budgets]
    rec["captured"][f"live_cnt2+d{K}"] = [float(wb[top_dilated(live2, f, K)].sum() / tot) for f in budgets]
# overlap of the predefined and the live masks
rec["overlap_lpt_vs_live"] = [float((top(lpt2, f) & top(live2, f)).sum() / max(1, top(live2, f).sum())) for f in budgets]
# the 2LPT displacement error at the final epoch, absolute (Mpc/h), core particles
d = onp.linalg.norm(x_lpt - x_fin, axis=1)[own_h]
rec["lpt_vs_nbody_disp_err_mpc"] = dict(median=float(onp.median(d)), p90=float(onp.percentile(d, 90)), p99=float(onp.percentile(d, 99)))
print(f"[amr-lpt] {BL}^3-cell blocks ({BL * LH.DX:.1f} Mpc/h), {NB} blocks; |x_2LPT - x_Nbody| median/p90/p99 "
      f"{rec['lpt_vs_nbody_disp_err_mpc']['median']:.2f} / {rec['lpt_vs_nbody_disp_err_mpc']['p90']:.2f} / {rec['lpt_vs_nbody_disp_err_mpc']['p99']:.2f} Mpc/h")
print("[amr-lpt] fraction of |dF|^2 captured at block budget " + " ".join(f"{100 * f:5.1f}%" for f in budgets))
for name, v in rec["captured"].items():
    print(f"[amr-lpt]   {name:14s} " + " ".join(f"{x_:6.3f}" for x_ in v))
print("[amr-lpt] overlap 2LPT mask / live mask        " + " ".join(f"{x_:6.3f}" for x_ in rec["overlap_lpt_vs_live"]), flush=True)
# ACTUAL fine-level work of a mask: the union of the refined blocks' halo regions (reach R coarse cells of the compact correction operator,
# 2.5 coarse cells -> 3), as a fraction of the full fine mesh; neighbouring refined blocks share their halos, so this is below 4.3 x budget.
from scipy.ndimage import binary_dilation
REACH = int(os.environ.get("AMR_REACH", 3))


def fine_work(mask):
    cm = onp.repeat(onp.repeat(onp.repeat(mask.reshape((nb,) * 3), BL, 0), BL, 1), BL, 2)[:L, :L, :L]
    return float(binary_dilation(cm, structure=onp.ones((3, 3, 3), bool), iterations=REACH).mean())


rec["fine_work"] = {name: [fine_work(top(s, f)) for f in budgets] for name, s in scores.items()}
print("[amr-lpt] fine-level work (fraction of the full 2x fine mesh, halo union, reach %d cells)" % REACH)
for name, v in rec["fine_work"].items():
    print(f"[amr-lpt]   {name:14s} " + " ".join(f"{x_:6.3f}" for x_ in v), flush=True)
out = REPO / "results" / f"amr_lpt_mask{'' if BL == 8 else f'_b{BL}'}{'' if REACH == 3 else f'_reach{REACH}'}.json"
out.write_text(json.dumps(rec, indent=1))
print("[amr-lpt] wrote", out)
