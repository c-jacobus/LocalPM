"""Gate of the production P3M module hyppm/gravity/p3m.py (2026-11-21; P3M_HALO_CORRECTION_DESIGN.md sec 14).
  1. forward and VJP vs a float64 brute-force sum through the SAME Hermite table (jax autodiff of the brute sum), momentum;
  2. gradient consistency: central finite differences of g . f(x + h v) vs (VJP g) . v over h = 1e-1 .. 1e-4 Mpc/h, for the linear-table
     pp_list kernel and the Hermite p3m kernel (the linear table's adjoint is not the derivative of its forward);
  3. timing on the pp16 fid512 z = 0 state (134M particles, all pairs): forward and VJP, p3m vs pp_list.
    python gate_p3m.py   -> results/gate_p3m.json
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.gravity import pp as PPM, pp_list as PL, p3m as P3

REPO = Path(__file__).resolve().parents[1]
DX = 1000.0 / 512
r_ext, dF_ext, rc, _ = PPM.load_table(str(REPO / "results" / "pp_pairforce_dx1.9531.json"), 0.2, r_cut=2 * DX)
rec = dict(r_cut=rc)


def rel(a, b):
    a, b = onp.asarray(a, onp.float64), onp.asarray(b, onp.float64)
    return float(onp.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-300)))


# ---- 1. brute force (float64, the same Hermite table)
tab, dr = P3.hermite_table(r_ext, dF_ext, rc)
CF = jnp.asarray(tab.reshape(-1, 4), jnp.float64)
n_tab = CF.shape[0] - 2


def G64(r):
    u = r / dr
    k0 = jnp.minimum(u.astype(jnp.int32), n_tab - 1)
    t = u - k0
    c = CF[k0]
    return c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))


def brute(x, w):
    d = x[None, :, :] - x[:, None, :]
    r = jnp.sqrt(jnp.sum(d * d, -1) + PPM.NUMERICAL_FLOOR ** 2)
    c = (w[:, None] * w[None, :]) * G64(r)
    return -jnp.sum(c[..., None] * d, axis=1)


rng = onp.random.default_rng(0)
box = 40.0
cen = rng.uniform(5, 35, (12, 3))
x = onp.concatenate([cen[rng.integers(0, 12, 4000)] + rng.normal(0, 0.8, (4000, 3)), rng.uniform(0, box, (2000, 3))])
x = onp.clip(x, 0, box - 1e-3)
w = onp.where(rng.uniform(size=len(x)) < 0.9, 1.0, 0.0)
X64, W64 = jnp.asarray(x), jnp.asarray(w)
f = P3.make_p3m(r_ext, dF_ext, rc, box)
out = onp.asarray(f(X64.astype(jnp.float32), W64.astype(jnp.float32)))
ref = onp.asarray(brute(X64, W64))
g = rng.normal(0, 1.0, x.shape)
gx_k = onp.asarray(jax.vjp(f, X64.astype(jnp.float32), W64.astype(jnp.float32))[1](jnp.asarray(g, jnp.float32))[0])
gx_b = onp.asarray(jax.vjp(lambda a: brute(a, W64), X64)[1](jnp.asarray(g))[0])
act = w > 0
rec["brute"] = dict(n=len(x), fwd_rel=rel(out[act], ref[act]), vjp_rel=rel(gx_k[act], gx_b[act]),
                    momentum=[float(abs(out[:, c].sum()) / onp.abs(out[:, c]).sum()) for c in range(3)],
                    inactive_zero=bool((out[~act] == 0).all() and (gx_k[~act] == 0).all()))
print("1. vs brute force (f64, same Hermite table):", rec["brute"], flush=True)

# ---- 2. gradient consistency along a random direction
v = rng.normal(0, 1.0, x.shape) * act[:, None]
fl = PL.make_list_force(r_ext, dF_ext, rc, box)
rows = {}
for name, fn in (("pp_list (linear table)", fl), ("p3m (Hermite)", f)):
    g32 = jnp.asarray(g, jnp.float64)
    an = float(jnp.sum(jax.vjp(lambda a: fn(a.astype(jnp.float32), W64.astype(jnp.float32)).astype(jnp.float64), X64)[1](g32)[0] * v))
    # the finite difference in float64 through the brute sum would test the table, not the kernel: use the kernel in float32 at small
    # shifts on a float64 lattice offset (x itself is float32-exact after the cast) -- report the relative FD error per h
    out_h = []
    for h in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
        fp_ = onp.asarray(fn(jnp.asarray(x + h * v, jnp.float32), W64.astype(jnp.float32)), onp.float64)
        fm_ = onp.asarray(fn(jnp.asarray(x - h * v, jnp.float32), W64.astype(jnp.float32)), onp.float64)
        fd = float((g * (fp_ - fm_)).sum() / (2 * h))
        out_h.append((h, abs(fd - an) / abs(an)))
    rows[name] = out_h
    print(f"2. {name}: analytic {an:.6e}; |FD - VJP| / |VJP| at h = " + ", ".join(f"{h:g}: {e:.2e}" for h, e in out_h), flush=True)
rec["fd_consistency"] = rows
# the same test on the brute f64 Hermite sum vs the brute f64 linear sum: the table's own C^1 property, free of float32 noise
lin_F = jnp.asarray(PL.uniform_table(r_ext, dF_ext, rc)[0], jnp.float64)
lin_dr = PL.uniform_table(r_ext, dF_ext, rc)[1]


def lin64(r):
    u = r / lin_dr
    k0 = jnp.minimum(u.astype(jnp.int32), len(lin_F) - 3)
    t = u - k0
    return lin_F[k0] + t * (lin_F[k0 + 1] - lin_F[k0])


def brute_lin(xx):
    d = xx[None, :, :] - xx[:, None, :]
    r = jnp.sqrt(jnp.sum(d * d, -1) + PPM.NUMERICAL_FLOOR ** 2)
    return -jnp.sum(((W64[:, None] * W64[None, :]) * lin64(r) / r)[..., None] * d, axis=1)


# per-pair smoothness: the second derivative of the scalar g . f along v, i.e. how fast the gradient changes -- a linear table
# has a piecewise-constant f', so d/dh of the gradient jumps at every node crossing
for name, fn in (("brute linear table", brute_lin), ("brute Hermite", lambda a: brute(a, W64))):
    hs = onp.linspace(-0.05, 0.05, 41)
    gv = [float(jnp.sum(jax.vjp(fn, X64 + h * jnp.asarray(v))[1](jnp.asarray(g))[0] * v)) for h in hs]
    jumps = onp.abs(onp.diff(onp.diff(gv)))
    rec.setdefault("gradient_smoothness", {})[name] = dict(max_second_diff=float(jumps.max()), median_second_diff=float(onp.median(jumps)))
    print(f"2b. {name}: d(gradient)/dh along the path -- max / median |2nd difference| {jumps.max():.3e} / {onp.median(jumps):.3e}", flush=True)
jax.config.update("jax_enable_x64", False)

# ---- 3. timing on the z = 0 state
xs = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast/pos_1x_np16_all.npy", mmap_mode="r") \
    if Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast/pos_1x_np16_all.npy").exists() else None
if xs is not None:
    xs = onp.mod(onp.asarray(xs[..., :3], onp.float32).reshape(-1, 3), 1000.0)
    X, W = jnp.asarray(xs), jnp.ones(xs.shape[0], jnp.float32)
    del xs
    G = jax.random.normal(jax.random.PRNGKey(1), X.shape, jnp.float32)

    def warm(fn, *a, rep=3):
        o = fn(*a); jax.block_until_ready(o); best = 1e9
        for _ in range(rep):
            t0 = time.time(); o = fn(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
        return best, o
    T = {}
    for name, fn in (("pp_list", PL.make_list_force(r_ext, dF_ext, rc, 1001.0)), ("p3m", P3.make_p3m(r_ext, dF_ext, rc, 1001.0))):
        tf, of = warm(jax.jit(fn), X, W)
        tv, ov = warm(jax.jit(lambda a, b, c, fn=fn: jax.vjp(fn, a, b)[1](c)[0]), X, W, G, rep=2)
        T[name] = dict(fwd=tf, fwd_plus_vjp=tv, out=of, gx=ov)
        print(f"3. {name}: forward {tf:.3f} s; forward + VJP {tv:.3f} s", flush=True)
    rec["timing"] = {k: dict(fwd=v["fwd"], fwd_plus_vjp=v["fwd_plus_vjp"]) for k, v in T.items()}
    rec["timing"]["p3m_vs_list_force_rel"] = rel(T["p3m"]["out"], T["pp_list"]["out"])
    print(f"   p3m vs pp_list force on the state: rel {rec['timing']['p3m_vs_list_force_rel']:.2e} (Hermite vs linear table)", flush=True)
(REPO / "results" / "gate_p3m.json").write_text(json.dumps(rec, indent=1, default=float))
print("wrote results/gate_p3m.json")
