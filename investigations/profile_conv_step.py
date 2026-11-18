"""Per-component time of one chunk-step in the convolution-shaped force (2026-10-23), C = 256 + 24, 8-cell ghosts, CIC, one GPU:
deposit (evolved + ghost) on the short-range mesh, the short-range force (all-fine vs multilevel), its gather, the conv long-range
correction (two deposits on the 352^3 padded mesh, anti-alias Gaussian, F = 4 restriction, multilevel far field), the long-range
force window (quintic prolongation + 4th-order gradient) and its gather.
    CUDA_VISIBLE_DEVICES=0 python profile_conv_step.py [MF] [dx]   -> results/profile_conv_step_mf{MF}_dx{dx}.json
"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.gravity.split import short_range_gsum as sg, multilevel_conv as MLC
from hyppm.paint_gather import scatter_multi_scan, gather_multi

MF = int(sys.argv[1]) if len(sys.argv) > 1 else 1
DX = float(sys.argv[2]) if len(sys.argv) > 2 else 1000 / 1024
C, B, G, FCL, HCW, HF4 = 256, 24, 8, 4, 4, 2
L, Lp = C + 2 * B, C + 2 * B + 2 * G
Lm, DXM = Lp * MF, DX / MF
nwin = Lp // FCL + 2 * HCW
NF = FCL * nwin
DT = jnp.float32
rng = onp.random.default_rng(0)
ax = onp.arange(L) * DX
q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
x = jnp.asarray(q + rng.normal(0, 2.5, q.shape), DT)
xl = jnp.asarray(q + rng.normal(0, 2.0, q.shape), DT)
n = L ** 3
ng = Lp ** 3 - L ** 3
gp = jnp.asarray(rng.uniform(0, Lp * DX, (ng, 3)), DT)
spec, _ = sg.fit_kernel_potential(1.8 * MF, DXM)
ml_force, info = sg.make_open_multilevel(spec, Lm)
chs = 2 ** 21
BOXM = Lp * DX
Sg, Wg = MLC.tail_gaussians(float(onp.sqrt((7.2 * DX) ** 2 - (2 * DX) ** 2)), nwin * FCL * DX)
far, _ = MLC.make(nwin, FCL * DX, Sg, Wg)

def dep(xx):
    pos = jnp.concatenate([xx + G * DX, gp])
    return scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), Lm, BOXM, chs, 2)[0].reshape((Lm,) * 3) * float(MF ** 3) - 1.0
def sr_fine(m):
    return sg.force_open_potential(m, spec)
def gat_m(F, xx):
    return gather_multi(F.astype(DT), xx + G * DX, Lm, BOXM, chs, 2)
def corr(xx):
    off = (G + FCL * HCW) * DX
    pos = jnp.concatenate([xx + off, xl + off])
    w = jnp.concatenate([jnp.ones(n, DT), -jnp.ones(n, DT)])[:, None]
    d = scatter_multi_scan(pos, w, NF, NF * DX, chs, 2)[0].reshape((NF,) * 3)
    return far(M.lr.restrict_lagrange(M.lr.gaussian_fine(d, 2 * DX, DX), FCL, 5))
def fwin(w):
    s0 = FCL * HCW - HF4
    fine = M.lr.prolong_lagrange(w, FCL, 5)[s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4]
    return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)
def gat_p(F, xx):
    return gather_multi(F, xx + G * DX, Lp, BOXM, chs, 2)

def tm(f, *a):
    f = jax.jit(f); r = f(*a); jax.block_until_ready(r); ts = []
    for _ in range(3):
        t0 = time.time(); jax.block_until_ready(f(*a)); ts.append(time.time() - t0)
    return min(ts), r
out = {}
t, m = tm(dep, x); out["deposit_sr_mesh"] = t
t, Ff = tm(sr_fine, m); out["sr_force_allfine"] = t
t, Fm = tm(ml_force, m); out["sr_force_multilevel"] = t
t, _ = tm(gat_m, Fm, x); out["gather_sr"] = t
t, w = tm(corr, x); out["conv_lr_correction"] = t
t, FL = tm(fwin, w); out["lr_force_window"] = t
t, _ = tm(gat_p, FL, x); out["gather_lr"] = t
tot_ml = sum(out[k] for k in ("deposit_sr_mesh", "sr_force_multilevel", "gather_sr", "conv_lr_correction", "lr_force_window", "gather_lr"))
out["step_total_multilevel"] = tot_ml
print(f"MF {MF} dx {DX:.3f} (Lm {Lm}): " + ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in out.items()), flush=True)
json.dump(dict(MF=MF, DX=DX, ms={k: v * 1e3 for k, v in out.items()}, sr_info={k: info[k] for k in ("fine_sigmas_h", "moved_sigmas_h", "per_level")}),
          open(Path(__file__).resolve().parents[1] / "results" / f"profile_conv_step_mf{MF}_dx{DX:.2f}.json", "w"), indent=1)
