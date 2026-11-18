"""One 2x-mesh chunk-step, forward and forward + VJP (the gradient's per-step cost), old vs new (2026-11-04). C = 256 + 24, 8-cell
ghosts, CIC, dx 0.98, fine mesh dx / 2, float32, one GPU; the step map is x_mid -> acceleration of every evolved particle, its VJP
the cotangent wrt x_mid (deposits and gathers by paint_gather's own VJPs).
  old  = the conv + multilevel 2x step at its best existing setting: HYPPM_SR_PALLAS=1 short-range potential, the explicit
         transpose -S (sum_a D_a g_a) of the short range (as the lightcone convf's field_lin_T), the per-step (evolved - 2LPT)
         conv long-range correction, lattice-mesh grad4 window, two gathers;
  new  = the pyramid fast path (pyramid_sr.make_fast: Pallas, hand-coded adjoint), long range merged, one fine gather.
    python profile_step_vjp.py   -> results/profile_step_vjp_mf2_dx0.98.json"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
os.environ["HYPPM_SR_PALLAS"] = "1"
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.gravity.split import short_range_gsum as sg, multilevel_conv as MLC, pyramid_sr as PY
from hyppm.paint_gather import scatter_multi_scan, gather_multi

MF, DX = 2, 1000 / 1024
C, B, G, FCL, HCW, HF4 = 256, 24, 8, 4, 4, 2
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
xl = jnp.asarray(q + G * DX + rng.normal(0, 2.0, q.shape), DT)
n = L ** 3
gp = jnp.asarray(rng.uniform(0, Lp * DX, (Lp ** 3 - n, 3)), DT)
sd, _ = sg.fit_kernel_potential(1.8 * MF, DX / MF)
dtaps = sd[1]
Sg, Wg = MLC.tail_gaussians(float(onp.sqrt((7.2 * DX) ** 2 - (2 * DX) ** 2)), nwin * FCL * DX)
far, _ = MLC.make(nwin, FCL * DX, Sg, Wg)
chs = 2 ** 21
BOXL, BOXF = Lp * DX, NF * DX
Bk = jnp.zeros((nwin,) * 3, DT)

# ---- old: multilevel short range with the explicit transpose
_, mli = sg.make_open_multilevel(sd, Lm)
potm, derm = mli["potential"], mli["deriv"]


@jax.custom_vjp
def sr_old(m):
    u = potm(m)
    return jnp.stack([derm(u, a) for a in range(3)]).astype(DT)


sr_old.defvjp(lambda m: (sr_old(m), None), lambda _, g: (-potm(sum(derm(g[a], a) for a in range(3))).astype(DT),))


def dep_f(xx):
    pos = jnp.concatenate([xx, gp])
    return scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), Lm, BOXL, chs, 2)[0].reshape((Lm,) * 3) * 8.0 - 1.0


def lr_comp(w, a):
    s0 = FCL * HCW - HF4
    fine = M.lr.prolong_lagrange(w, FCL, 5)[s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4]
    c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
    g = sum(cj * jnp.roll(fine, -(j - 2), a) for j, cj in enumerate(c) if cj != 0.0) / DX
    return (-g[HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)


def step_old(xx):
    off = PADF * DX
    pos = jnp.concatenate([xx + off, xl + off])
    wgt = jnp.concatenate([jnp.ones(n, DT), -jnp.ones(n, DT)])[:, None]
    d = scatter_multi_scan(pos, wgt, NF, BOXF, chs, 2)[0].reshape((NF,) * 3)
    w = Bk + far(M.lr.restrict_lagrange(M.lr.gaussian_fine(d, 2 * DX, DX), FCL, 5)).astype(DT)
    FS = sr_old(dep_f(xx))
    FL = jnp.stack([lr_comp(w, a) for a in range(3)])
    return gather_multi(FS, xx, Lm, BOXL, chs, 2) + gather_multi(FL, xx, Lp, BOXL, chs, 2)


# ---- new: pyramid fast path, long range merged
fast, fi = PY.make_fast(sd, Lm, s_r=1.2)


def step_new(xx):
    pos = jnp.concatenate([xx + PADF * DX, gp + PADF * DX])
    m = scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), NF, BOXF, chs, 2)[0].reshape((NF,) * 3)
    w = Bk + far(M.lr.restrict_lagrange(M.lr.gaussian_fine(m, 2 * DX, DX), FCL, 5)).astype(DT)
    F = fast(dep_f(xx), -M.lr.prolong_lagrange(w, FCL, 5))
    return gather_multi(F, xx, Lm, BOXL, chs, 2)


ct = jax.random.normal(jax.random.PRNGKey(3), (n, 3), DT)


def tm(f, *a, reps=5):
    jf = jax.jit(f)
    try:
        r = jf(*a); jax.block_until_ready(r)
    except Exception as ex:
        print("   failed:", repr(ex)[:200], flush=True)
        return float("nan"), float("nan")
    b = 1e9
    for _ in range(reps):
        t0 = time.time(); jax.block_until_ready(jf(*a)); b = min(b, time.time() - t0)
    try:
        temp = jf.lower(*a).compile().memory_analysis().temp_size_in_bytes / 2 ** 30
    except Exception:
        temp = float("nan")
    return b * 1e3, temp


out = {}
for name, f in (("old_multilevel_srpallas_explicitT", step_old), ("new_pyramid_fast_handadjoint", step_new)):
    tf = tm(f, x)
    tb = tm(lambda xx: jax.vjp(f, xx)[1](ct)[0], x)
    out[name] = dict(fwd_ms=tf[0], fwd_temp_gib=tf[1], vjp_incl_fwd_ms=tb[0], vjp_temp_gib=tb[1])
    print(f"{name:40s} forward {tf[0]:6.1f} ms (temp {tf[1]:5.2f} GiB)   forward + VJP {tb[0]:6.1f} ms (temp {tb[1]:5.2f} GiB)", flush=True)
json.dump(dict(MF=MF, DX=DX, gpu=jax.devices()[0].device_kind, steps=out),
          open(Path(__file__).resolve().parents[1] / "results" / "profile_step_vjp_mf2_dx0.98.json", "w"), indent=1)
