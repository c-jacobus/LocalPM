"""The default (TSC) path of the order-generalised primitives is bit-identical to the repo's (dev copy vs repo)."""
import importlib.util, sys
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=None)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
import hyppm.paint_fused  # noqa: F401  (shared helpers)
new = load("/global/u1/c/cjacobus/hyppm_dev4/hyppm/paint_gather.py", "hyppm.paint_gather_new")
old = load("/global/u1/c/cjacobus/LocalPM/hyppm/paint_gather.py", "hyppm.paint_gather_old")
res, box, n = 48, 100.0, 20000
k = jax.random.split(jax.random.PRNGKey(1), 4)
x = jax.random.uniform(k[0], (n, 3), jnp.float32, 0.0, box)
F = jax.random.normal(k[1], (3, res, res, res), jnp.float32); w = jax.random.normal(k[2], (n, 1), jnp.float32)
ct = jax.random.normal(k[3], (n, 3), jnp.float32); cs = jax.random.normal(k[3], (1, res, res, res), jnp.float32)
same = lambda a, b: all(bool(jnp.array_equal(u, v)) for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
for ch in (None, 5000):
    r = dict(
        gather=same(new.gather_multi(F, x, res, box, ch), old.gather_multi(F, x, res, box, ch)),
        gather_vjp=same(jax.vjp(lambda a, b: new.gather_multi(a, b, res, box, ch), F, x)[1](ct),
                        jax.vjp(lambda a, b: old.gather_multi(a, b, res, box, ch), F, x)[1](ct)),
        scatter=same(new.scatter_multi_scan(x, w, res, box, ch), old.scatter_multi_scan(x, w, res, box, ch)),
        scatter_vjp=same(jax.vjp(lambda a, b: new.scatter_multi_scan(a, b, res, box, ch), x, w)[1](cs),
                         jax.vjp(lambda a, b: old.scatter_multi_scan(a, b, res, box, ch), x, w)[1](cs)))
    print(f"chunk {ch}: bit-identical {r}", flush=True)
rel = lambda a, b: max(float(jnp.max(jnp.abs(u - v)) / jnp.max(jnp.abs(v))) for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
for ch in (None,):
    s_new, s_old, s_old2 = (m.scatter_multi_scan(x, w, res, box, ch) for m in (new, old, old))
    g_new, g_old, g_old2 = (jax.vjp(lambda a, b, m=m: m.gather_multi(a, b, res, box, ch), F, x)[1](ct) for m in (new, old, old))
    print(f"scatter: new vs old {rel(s_new, s_old):.1e}, old vs old {rel(s_old2, s_old):.1e} (atomics)")
    print(f"gather VJP: new vs old {rel(g_new, g_old):.1e}, old vs old {rel(g_old2, g_old):.1e} (atomics)")
