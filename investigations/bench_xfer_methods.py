"""Transfer methods on one 4-GPU node (2026-10-20, the mosaic's f.plc_xfer / f.fold / ica.plc): a pmap-sharded (4, 576^3)
window stack to GPU 0, and a 1024 x 1024 x 512 float32 field GPU 0 -> host, each method checked bit-equal to the first."""
import time
import numpy as onp
import jax
import jax.numpy as jnp

devs = jax.local_devices()[:4]
dev0, cpu = devs[0], jax.local_devices(backend="cpu")[0]
L = 576
x = jax.pmap(lambda k: jax.random.normal(jax.random.PRNGKey(0), (L, L, L)) + k, devices=devs)(jnp.arange(4.0))
x.block_until_ready()


def t(name, f, ref=None, n=3):
    o = f(); jax.block_until_ready(o)
    best = 1e9
    for _ in range(n):
        t0 = time.time(); o = f(); jax.block_until_ready(o); best = min(best, time.time() - t0)
    ok = "" if ref is None else f" equal {bool(onp.array_equal(onp.asarray(o), onp.asarray(ref)))}"
    print(f"{name:60s} {best * 1e3:8.1f} ms{ok}", flush=True)
    return o


ref = t("pmap stack -> GPU0: jax.device_put(x, dev0)", lambda: jax.device_put(x, dev0))
t("pmap stack -> GPU0: per-shard device_put + jnp.stack on GPU0",
  lambda: jnp.stack([jax.device_put(s.data[0], dev0) for s in sorted(x.addressable_shards, key=lambda s: s.device.id)]), ref)
t("pmap stack -> GPU0: per-shard device_put (list only)",
  lambda: [jax.device_put(s.data[0], dev0) for s in x.addressable_shards])
del ref
g = jax.random.normal(jax.random.PRNGKey(1), (1024, 1024, 512), jnp.float32, ).block_until_ready() if False else \
    jax.device_put(jax.random.normal(jax.random.PRNGKey(1), (1024, 1024, 512), jnp.float32), dev0)
g.block_until_ready()
ref = t("GPU0 -> host: jax.device_put(g, cpu)", lambda: jax.device_put(g, cpu))
t("GPU0 -> host: onp.asarray(g)", lambda: onp.asarray(g), ref)
try:
    ph = jax.sharding.SingleDeviceSharding(dev0, memory_kind="pinned_host")
    p = t("GPU0 -> pinned host: device_put(g, pinned_host)", lambda: jax.device_put(g, ph), ref)
    t("pinned host -> numpy: onp.asarray", lambda: onp.asarray(p), ref)
    t("pinned host -> cpu device: device_put(p, cpu)", lambda: jax.device_put(p, cpu), ref)
except Exception as e:
    print("pinned_host failed:", repr(e)[:300])
gh = onp.asarray(g)
t("host numpy -> GPU0: device_put", lambda: jax.device_put(gh, dev0))
