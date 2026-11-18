"""TSC scatter / gather time vs the lax.scan chunk size at L = 192: padding to a 2^21 multiple; GRAVITY_SPLIT_RESULTS, kernel profile 2026-10-07."""
import time, jax, jax.numpy as jnp, numpy as onp
from hyppm.paint_gather import gather_multi, scatter_multi_scan
L, DX = 192, 1000.0/512; BOXL = L*DX; n = L**3
x = (jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(L)*DX]*3, indexing="ij"), -1).reshape(-1, 3), jnp.float32)
     + 6.0*jax.random.normal(jax.random.PRNGKey(0), (n, 3), jnp.float32)) % BOXL
F3 = jax.random.normal(jax.random.PRNGKey(2), (3, L, L, L), jnp.float32); w = jnp.ones((n, 1), jnp.float32)
def bench(name, f, *a, rep=10):
    jf = jax.jit(f); o = jf(*a); jax.block_until_ready(o); t = time.time()
    for _ in range(rep): o = jf(*a)
    jax.block_until_ready(o); print(f"  {name:44s} {1e3*(time.time()-t)/rep:8.2f} ms", flush=True)
for ch in (2**21, n // 4, n // 2, n // 8, n // 16):
    print(f"chunk {ch} ({-(-n // ch)} pieces, {100*((-(-n//ch))*ch - n)/n:.1f}% padding)")
    bench("scatter", lambda x, ch=ch: scatter_multi_scan(x, w, L, BOXL, ch), x)
    bench("gather 3ch", lambda F, x, ch=ch: gather_multi(F, x, L, BOXL, ch), F3, x)
