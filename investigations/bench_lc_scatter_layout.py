"""Gather-VJP and 3-channel scatter layouts at L = 192 (separate (3, L^3) vs interleaved (L^3, 3|4)); GRAVITY_SPLIT_RESULTS, kernel profile 2026-10-07."""
import time, jax, jax.numpy as jnp, numpy as onp
from hyppm import paint_fused as PFU
from hyppm.paint_gather import gather_multi, scatter_multi_scan
L, DX = 192, 1000.0/512; BOXL = L*DX; n = L**3; ch = 2**21
x = (jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(L)*DX]*3, indexing="ij"), -1).reshape(-1, 3), jnp.float32)
     + 6.0*jax.random.normal(jax.random.PRNGKey(0), (n, 3), jnp.float32)) % BOXL
ct = jax.random.normal(jax.random.PRNGKey(1), (n, 3), jnp.float32)
F3 = jax.random.normal(jax.random.PRNGKey(2), (3, L, L, L), jnp.float32)
def bench(name, f, *a, rep=5):
    jf = jax.jit(f); o = jf(*a); jax.block_until_ready(o); t = time.time()
    for _ in range(rep): o = jf(*a)
    jax.block_until_ready(o); dt = (time.time()-t)/rep; print(f"  {name:52s} {1e3*dt:8.1f} ms", flush=True); return o
def chunked(f, *arrs):
    nc = -(-n//ch); pad = nc*ch-n
    return f(*[jnp.pad(a, ((0, pad), (0, 0))).reshape(nc, ch, a.shape[1]) for a in arrs])
bench("gather_multi VJP (production: 3 scatters + reads)", lambda F, x, c: jax.vjp(lambda F, x: gather_multi(F, x, L, BOXL, ch), F, x)[1](c), F3, x, ct)
def sc3_sep(x, c):
    def body(out, xs):
        p, cc = xs; _d, W, f = PFU._stencil(p, L, BOXL); wt = PFU._outer27(W); f = f.reshape(-1)
        for a in range(3): out = out.at[a, f].add((wt*cc[:, a:a+1]).reshape(-1))
        return out, None
    return chunked(lambda xs, cs: jax.lax.scan(body, jnp.zeros((3, L**3), jnp.float32), (xs, cs))[0], x, c)
def sc3_il(x, c, k=3):
    def body(out, xs):
        p, cc = xs; _d, W, f = PFU._stencil(p, L, BOXL); wt = PFU._outer27(W)
        upd = (wt[:, :, None]*cc[:, None, :k]).reshape(-1, k)
        return out.at[f.reshape(-1)].add(upd), None
    return chunked(lambda xs, cs: jax.lax.scan(body, jnp.zeros((L**3, k), jnp.float32), (xs, cs))[0], x, c)
bench("3-channel TSC scatter, 3 separate (production form)", sc3_sep, x, ct)
bench("3-channel TSC scatter, interleaved (L^3, 3)", sc3_il, x, ct)
ct4 = jnp.concatenate([ct, jnp.zeros((n, 1), jnp.float32)], 1)
bench("3-channel TSC scatter, interleaved (L^3, 4)", lambda x, c: sc3_il(x, c, 4), x, ct4)
bench("1-channel TSC scatter (reference)", lambda x: scatter_multi_scan(x, jnp.ones((n, 1), jnp.float32), L, BOXL, ch), x)
Fi3 = jnp.moveaxis(F3, 0, -1).reshape(-1, 3); Fi4 = jnp.concatenate([Fi3, jnp.zeros((n, 1), jnp.float32)], 1)
def g_il(Fi, x):
    def body(c, p):
        _d, W, f = PFU._stencil(p, L, BOXL); return c, jnp.einsum("mt,mtc->mc", PFU._outer27(W), Fi[f])
    return chunked(lambda xs: jax.lax.scan(body, None, xs)[1], x)
bench("TSC gather 3ch production (3, L^3)", lambda F, x: gather_multi(F, x, L, BOXL, ch), F3, x)
bench("TSC gather interleaved (L^3, 3)", g_il, Fi3, x)
bench("TSC gather interleaved (L^3, 4)", g_il, Fi4, x)
