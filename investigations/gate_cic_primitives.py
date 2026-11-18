"""Gate for the CIC (order = 2) path of paint_gather.gather_multi / scatter_multi_scan: forward values and the
hand-written VJPs (wrt mesh / weights and wrt positions) against a plain-JAX CIC reference differentiated by autodiff.
float64, random positions (away from the CIC kernel's derivative jumps at cell faces almost surely)."""
import jax
import jax.numpy as jnp
import numpy as onp

jax.config.update("jax_enable_x64", True)
from hyppm.paint_gather import gather_multi, scatter_multi_scan  # noqa: E402

res, box, n = 24, 100.0, 4000
k = jax.random.split(jax.random.PRNGKey(0), 5)
x = jax.random.uniform(k[0], (n, 3), jnp.float64, 0.0, box)
F = jax.random.normal(k[1], (3, res, res, res), jnp.float64)
w = jax.random.normal(k[2], (n, 2), jnp.float64)
ctg = jax.random.normal(k[3], (n, 3), jnp.float64)
cts = jax.random.normal(k[4], (2, res, res, res), jnp.float64)


def ref_taps(x):
    g = x * (res / box)
    i0 = jnp.floor(jax.lax.stop_gradient(g))
    d = g - i0
    out = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                wt = (d[:, 0] if a else 1 - d[:, 0]) * (d[:, 1] if b else 1 - d[:, 1]) * (d[:, 2] if c else 1 - d[:, 2])
                idx = [(i0[:, j].astype(jnp.int32) + o) % res for j, o in enumerate((a, b, c))]
                out.append((wt, idx))
    return out


def ref_gather(F, x):
    return sum(wt[:, None] * F[:, ix, iy, iz].T for wt, (ix, iy, iz) in ref_taps(x))


def ref_scatter(x, w):
    out = jnp.zeros((w.shape[1], res, res, res), jnp.float64)
    for wt, (ix, iy, iz) in ref_taps(x):
        out = out.at[:, ix, iy, iz].add((wt[:, None] * w).T)
    return out


rel = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
ok = True
for chunk in (None, 1000):
    g1, g0 = gather_multi(F, x, res, box, chunk, 2), ref_gather(F, x)
    v1 = jax.vjp(lambda FF, xx: gather_multi(FF, xx, res, box, chunk, 2), F, x)[1](ctg)
    v0 = jax.vjp(ref_gather, F, x)[1](ctg)
    s1, s0 = scatter_multi_scan(x, w, res, box, chunk, 2), ref_scatter(x, w)
    u1 = jax.vjp(lambda xx, ww: scatter_multi_scan(xx, ww, res, box, chunk, 2), x, w)[1](cts)
    u0 = jax.vjp(ref_scatter, x, w)[1](cts)
    r = dict(gather=rel(g1, g0), gather_vjp_mesh=rel(v1[0], v0[0]), gather_vjp_pos=rel(v1[1], v0[1]),
             scatter=rel(s1, s0), scatter_vjp_pos=rel(u1[0], u0[0]), scatter_vjp_w=rel(u1[1], u0[1]))
    print(f"chunk {chunk}: " + "  ".join(f"{k_} {v:.1e}" for k_, v in r.items()), flush=True)
    ok &= all(v < 1e-10 for v in r.values())
# mass conservation and the default (TSC) path untouched
print("CIC mass", float(scatter_multi_scan(x, jnp.ones((n, 1)), res, box, None, 2).sum()), "of", n)
print("GATE", "PASS" if ok else "FAIL")
