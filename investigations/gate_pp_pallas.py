"""Gate + timing of the fused Pallas stencil kernel (hyppm/gravity/pp_pallas.py) against the pure-JAX stencil (hyppm/gravity/pp.py),
2026-11-02. Clustered test configuration: a lattice displaced by a Gaussian random displacement field with a sub-cell component so
that many pairs fall within r_cut; window = density-like smoothstep of a random field. Reports max / rms relative differences of dA,
momentum conservation, the VJP against jax.vjp of the pure-JAX stencil (float32 and float64 references), a dot-product test, and the
kernel's forward / VJP time at L = 304 (C = 256 + 24) and L = 560 (C = 512 + 24) with the pure-JAX forward at 304 for the ratio.
    cd investigations && python gate_pp_pallas.py [W]   -> results/gate_pp_pallas.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM
from hyppm.gravity import pp_pallas as PPK

REPO = Path(__file__).resolve().parents[1]
W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
DX, EPS = 1000.0 / 512, 0.6
r_ext, dF_ext, r_cut, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx1.9531.json", EPS, r_cut=2.0 * DX)
OFFS = PPM.offsets_for_width(W)
F = PPK.make_stencil(OFFS, r_ext, dF_ext, r_cut)
rec = dict(W=W, n_off=int(len(OFFS)), eps=EPS, r_cut=r_cut, n_tab=int(F.table.shape[0] - 2), dr=F.dr, block=F.block)
print(f"W = {W} ({len(OFFS)} offsets), r_cut {r_cut:.3f}, table dr {F.dr:.4f}", flush=True)


def config(L, key, dt=jnp.float32):
    k1, k2, k3 = jax.random.split(key, 3)
    q = jnp.stack(jnp.meshgrid(*[jnp.arange(L, dtype=dt) * DX] * 3, indexing="ij"), -1)
    # smooth large-scale displacement (few Mpc/h) + a sub-cell jitter; then pull 1/4 of the particles toward random "halo" centres
    psi = jax.random.normal(k1, (L, L, L, 3), dt) * 1.2
    x = q + psi
    cen = jax.random.uniform(k2, (L // 8, L // 8, L // 8, 3), dt) * (8 * DX)
    cen = jnp.repeat(jnp.repeat(jnp.repeat(cen, 8, 0), 8, 1), 8, 2) + (q // (8 * DX)) * (8 * DX)
    sel = (jax.random.uniform(k3, (L, L, L, 1), dt) < 0.25).astype(dt)
    x = x * (1 - sel) + (cen + 0.4 * (x - cen)) * sel                 # collapsed fraction: 2.5x closer to the centre
    dens = jax.random.uniform(jax.random.fold_in(key, 7), (L, L, L), dt) * 20.0
    w = PPM.density_window(dens, 3.0, 10.0).astype(dt)
    return x, w


def stats(a, b):
    a = onp.asarray(a, onp.float64); b = onp.asarray(b, onp.float64)
    sc = onp.sqrt((b ** 2).mean())
    return dict(max_abs=float(onp.abs(a - b).max()), rms_rel=float(onp.sqrt(((a - b) ** 2).mean()) / sc),
                max_rel=float(onp.abs(a - b).max() / onp.abs(b).max()))


# ---- correctness at L = 64 (float32 kernel vs pure JAX in float32 and float64)
L = 64
x, w = config(L, jax.random.PRNGKey(0))
ref32 = PPM.stencil_force(x, w, OFFS, r_ext, dF_ext)
out = F(x, w)
jax.block_until_ready((ref32, out))
rec["fwd_vs_jax32"] = stats(out, ref32)
rec["momentum"] = dict(sum_dA_over_sum_abs=[float(abs(onp.asarray(out)[..., c].sum()) / onp.abs(onp.asarray(out)[..., c]).sum()) for c in range(3)],
                       n_pairs_active=float((onp.abs(onp.asarray(out)) > 0).any(-1).mean()))
print("forward vs pure JAX f32:", rec["fwd_vs_jax32"], "| momentum", rec["momentum"], flush=True)
jax.config.update("jax_enable_x64", True)
x64, w64 = jnp.asarray(x, jnp.float64), jnp.asarray(w, jnp.float64)
ref64 = PPM.stencil_force(x64, w64, OFFS, r_ext, dF_ext)
rec["fwd_vs_jax64"] = stats(out, ref64)
rec["jax32_vs_jax64"] = stats(ref32, ref64)
print("forward vs pure JAX f64:", rec["fwd_vs_jax64"], "| pure JAX f32 vs f64:", rec["jax32_vs_jax64"], flush=True)
# the SAME uniform table in the pure-JAX stencil (f64): isolates the kernel from the coarse -> uniform resampling of Delta_F
r_uni = onp.arange(F.table.shape[0]) * F.dr
ref_u = PPM.stencil_force(x64, w64, OFFS, r_uni, F.table.astype(onp.float64))
rec["fwd_vs_jax64_same_table"] = stats(out, ref_u)
print("forward vs pure JAX f64, SAME table:", rec["fwd_vs_jax64_same_table"], flush=True)
# ---- VJP: kernel vs autodiff of the pure-JAX stencil (f64 reference), and a dot-product test on the kernel itself
g = jax.random.normal(jax.random.PRNGKey(3), (L, L, L, 3), jnp.float64) * 1e-3
_, vj64 = jax.vjp(lambda xx, ww: PPM.stencil_force(xx, ww, OFFS, r_ext, dF_ext), x64, w64)
gx_ref, gw_ref = vj64(g)
_, vjk = jax.vjp(F, x, w)
gx_k, gw_k = vjk(jnp.asarray(g, jnp.float32))
jax.block_until_ready((gx_ref, gx_k))
rec["vjp_x_vs_jax64"] = stats(gx_k, gx_ref); rec["vjp_w_vs_jax64"] = stats(gw_k, gw_ref)
print("VJP x vs f64 autodiff (coarse table):", rec["vjp_x_vs_jax64"], "| VJP w:", rec["vjp_w_vs_jax64"], flush=True)
_, vju = jax.vjp(lambda xx, ww: PPM.stencil_force(xx, ww, OFFS, r_uni, F.table.astype(onp.float64)), x64, w64)
gxu, gwu = vju(g)
rec["vjp_x_vs_jax64_same_table"] = stats(gx_k, gxu); rec["vjp_w_vs_jax64_same_table"] = stats(gw_k, gwu)
print("VJP x vs f64 autodiff, SAME table:", rec["vjp_x_vs_jax64_same_table"], "| VJP w:", rec["vjp_w_vs_jax64_same_table"], flush=True)
# dot-product test: <g, J v> (FD of the kernel forward) vs <v, J^T g>
v = jax.random.normal(jax.random.PRNGKey(5), (L, L, L, 3), jnp.float64) * 1.0
h = 1e-3
jv = (onp.asarray(F(jnp.asarray(x64 + h * v, jnp.float32), w), onp.float64) - onp.asarray(F(jnp.asarray(x64 - h * v, jnp.float32), w), onp.float64)) / (2 * h)
lhs = float((onp.asarray(g) * jv).sum()); rhs = float((onp.asarray(v) * onp.asarray(gx_k, onp.float64)).sum())
rec["dot_test"] = dict(lhs=lhs, rhs=rhs, rel=abs(lhs - rhs) / max(abs(lhs), 1e-30))
print("dot-product test (FD h=1e-3 of the kernel, f32):", rec["dot_test"], flush=True)
jax.config.update("jax_enable_x64", False)

# ---- timing
def warm(f, *a, rep=3):
    o = f(*a); jax.block_until_ready(o); t0 = time.time(); o = f(*a); jax.block_until_ready(o); t1 = time.time() - t0
    best = t1
    for _ in range(rep - 1):
        t0 = time.time(); o = f(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
    return best


rec["timing"] = {}
Fj = jax.jit(F)
vj = jax.jit(lambda xx, ww, gg: jax.vjp(F, xx, ww)[1](gg))
for L in (304, 560):
    x, w = config(L, jax.random.PRNGKey(1))
    gg = jax.random.normal(jax.random.PRNGKey(2), (L, L, L, 3), jnp.float32) * 1e-3
    tf = warm(Fj, x, w)
    tb = warm(vj, x, w, gg)
    peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
    row = dict(t_forward=tf, t_vjp=tb, peak_gib=peak, particles=L ** 3)
    if L == 304:
        Pj = jax.jit(lambda xx, ww: PPM.stencil_force(xx, ww, OFFS, r_ext, dF_ext))
        row["t_forward_pure_jax"] = warm(Pj, x, w, rep=2)
        row["speedup"] = row["t_forward_pure_jax"] / tf
    rec["timing"][L] = row
    print(f"L = {L}: kernel forward {tf:.3f} s, VJP {tb:.3f} s, peak {peak:.1f} GiB" + (f"; pure JAX forward {row['t_forward_pure_jax']:.2f} s ({row['speedup']:.0f}x)" if L == 304 else ""), flush=True)
    del x, w, gg
json.dump(rec, open(REPO / "results" / f"gate_pp_pallas_w{W}.json", "w"), indent=1)
print("wrote", REPO / "results" / f"gate_pp_pallas_w{W}.json")
