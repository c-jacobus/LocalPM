"""Gate of the sec 19 cooling optimisation (hoisted (Gamma, n_H) interpolation, stacked table, 18 bisections + IFT Newton) against the
original solver (three-table lookup, 36 bisections + IFT Newton): temperatures and gradients on random cell states spanning the table,
float64; plus the GPU time of one cool_step on a 256^3 array, float32. -> results/gate_cooling_opt.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from hyppm.fluid import cooling as cl  # noqa: E402


def cool_ref(rho, T0, g12, cc, n_bisect=36, n_sub=4, t_floor=1.0):
    cs = cc._replace(dt_s=cc.dt_s / n_sub)
    T = T0
    for _ in range(n_sub):
        u0 = cs.u_per_T * T

        def g(lt, u0=u0):
            return cs.u_per_T * 10.0 ** lt - u0 - cs.dt_s * cl.net_rate_ref(rho, 10.0 ** lt, g12, cs)
        rho_s, T_s, g_s = jax.lax.stop_gradient((rho, T, g12))
        lo = jnp.full_like(T, 1.0)
        hi = jnp.maximum(jnp.log10(jnp.maximum(T_s, 10.0)) + 0.5, 9.0)

        def body(_, lh, T_s=T_s):
            l, h = lh
            m = 0.5 * (l + h)
            pos = (cs.u_per_T * 10.0 ** m - cs.u_per_T * T_s - cs.dt_s * cl.net_rate_ref(rho_s, 10.0 ** m, g_s, cs)) > 0
            return jnp.where(pos, l, m), jnp.where(pos, m, h)
        lo, hi = jax.lax.fori_loop(0, n_bisect, body, (lo, hi))
        lt_r = jax.lax.stop_gradient(0.5 * (lo + hi))
        gv, dg = jax.jvp(g, (lt_r,), (jnp.ones_like(lt_r),))
        T = jnp.maximum(10.0 ** (lt_r - gv / jax.lax.stop_gradient(jnp.where(jnp.abs(dg) > 0, dg, 1.0))), t_floor)
    return jnp.maximum(T, cc.tj_coef * rho)


def main():
    rec = {}
    jax.config.update("jax_enable_x64", True)
    rng = onp.random.default_rng(0)
    n = 20000
    for a, dt_yr in ((0.25, 3e8), (1.0, 1e9), (0.1, 5e7)):
        cc = cl.cool_consts(a, dt_yr, 0.049, 0.6711, 0.3, 0.098)
        rho = jnp.asarray(10 ** rng.uniform(-1, 3.5, n))
        T0 = jnp.asarray(10 ** rng.uniform(2, 8, n))
        g12 = jnp.asarray(onp.where(rng.random(n) < 0.3, 0.0, 10 ** rng.uniform(-3, 0.5, n)))
        Tn = cl.cool_step(rho, T0, g12, cc)
        Tr = cool_ref(rho, T0, g12, cc)
        rel = float(jnp.max(jnp.abs(Tn / Tr - 1)))
        fn = lambda r, t, g_: jnp.sum(jnp.log(cl.cool_step(r, t, g_, cc)))
        fr = lambda r, t, g_: jnp.sum(jnp.log(cool_ref(r, t, g_, cc)))
        gn = jax.grad(fn, (0, 1, 2))(rho, T0, g12)
        gr = jax.grad(fr, (0, 1, 2))(rho, T0, g12)
        grel = [float(jnp.linalg.norm(x - y) / jnp.maximum(jnp.linalg.norm(y), 1e-300)) for x, y in zip(gn, gr)]
        rec[f"a{a}"] = dict(max_rel_T=rel, grad_rel_rho_T0_g12=grel)
        print(f"[cool-gate] a {a} dt {dt_yr:.0e} yr: max |T_new / T_ref - 1| = {rel:.2e}; gradient rel. diff (rho, T0, Gamma) "
              + " ".join(f"{x:.2e}" for x in grel), flush=True)
    jax.config.update("jax_enable_x64", False)
    if jax.devices()[0].platform == "gpu":
        cc = cl.cool_consts(0.5, 3e8, 0.049, 0.6711, 0.3, 0.098)
        N = 256 ** 3
        rho = jnp.asarray((10 ** rng.uniform(-1, 3, N)).astype(onp.float32))
        T0 = jnp.asarray((10 ** rng.uniform(2, 7.5, N)).astype(onp.float32))
        g12 = jnp.full(N, 0.3, jnp.float32)
        for name, f in (("new", jax.jit(lambda r, t, g_: cl.cool_step(r, t, g_, cc))), ("ref", jax.jit(lambda r, t, g_: cool_ref(r, t, g_, cc)))):
            f(rho, T0, g12).block_until_ready()
            t0 = time.time()
            for _ in range(3):
                f(rho, T0, g12).block_until_ready()
            rec[f"gpu_{name}_s"] = (time.time() - t0) / 3
            gfn = jax.jit(jax.grad(lambda r, t, g_: jnp.sum(jnp.log(f(r, t, g_)))))
            gfn(rho, T0, g12).block_until_ready()
            t0 = time.time(); gfn(rho, T0, g12).block_until_ready(); rec[f"gpu_{name}_grad_s"] = time.time() - t0
        print(f"[cool-gate] 256^3 float32 GPU: cool_step new {rec['gpu_new_s'] * 1e3:.0f} ms vs ref {rec['gpu_ref_s'] * 1e3:.0f} ms "
              f"(x{rec['gpu_ref_s'] / rec['gpu_new_s']:.2f}); with gradient {rec['gpu_new_grad_s'] * 1e3:.0f} vs {rec['gpu_ref_grad_s'] * 1e3:.0f} ms", flush=True)
    json.dump(rec, open(os.path.join(ROOT, "results", "gate_cooling_opt.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
