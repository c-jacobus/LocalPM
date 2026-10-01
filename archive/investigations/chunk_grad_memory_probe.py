"""What is the 16.33 GiB allocation that kills the chunked MAP at RES=512, `N_P=8`?

Both RES=512 / `k_max=0.6` arms died with the same message -- `Failed to allocate request for
16.33GiB` -- and the annealed arm localizes it: it ran `N_P = 1`, `2` and `4` cleanly and died on
entering the `N_P = 8` rung. So the cost scales with the BullFrog step count even though every
step is wrapped in `jax.checkpoint`, which is the opposite of what checkpointing is for and worth
measuring rather than guessing.

Compile-only, via this project's established `jax.jit(f).lower(*args).compile().memory_analysis()`
technique plus a scan of the compiled HLO for the largest buffers -- nothing is executed, so this
runs alongside a busy GPU and answers the question without needing the memory it is about.

Usage: MP_RES=512 MP_BUF=24 python3 chunk_grad_memory_probe.py
"""
import os

import numpy as onp

RES_G = int(os.environ.get("MP_RES", 512))
BUF = int(os.environ.get("MP_BUF", 24))
os.environ.setdefault("CA_RES", str(RES_G))
os.environ.setdefault("CA_BUF", str(BUF))
os.environ.setdefault("CA_F32", "1")
os.environ.setdefault("CA_CHUNK", os.environ.get("MP_CHUNK", "100000"))
os.environ.setdefault("CA_STEP_LOOP", os.environ.get("MP_LOOP", "loop"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_anneal as CA
from discodj import DiscoDJ

GIB = 1024 ** 3


def probe(cosmo, n_p):
    fwd = CA.make_patch_dynamics(cosmo, n_p)
    NL, NC = CA.NL, CA.NC
    psi1 = jnp.zeros((NL, NL, NL, 3), dtype=CA.PDT)
    W = jnp.zeros((NL, NL, NL), dtype=CA.PDT)
    cot = jnp.zeros((NC, NC, NC))

    def core_dot(p, w, c):
        return jnp.sum(fwd(p, w) * c)

    g = jax.jit(jax.grad(core_dot, argnums=(0, 1)))
    comp = g.lower(psi1, W, cot).compile()
    m = comp.memory_analysis()
    txt = comp.as_text()
    # largest distinct buffer shapes in the compiled module
    import re
    shapes = {}
    for mt in re.finditer(r"(f32|f64|s32|u32)\[([0-9,]+)\]", txt):
        dt, dims = mt.group(1), [int(v) for v in mt.group(2).split(",") if v]
        nb = (4 if dt in ("f32", "s32", "u32") else 8) * int(onp.prod(dims))
        key = f"{dt}[{mt.group(2)}]"
        shapes[key] = max(shapes.get(key, 0), nb)
    top = sorted(shapes.items(), key=lambda kv: -kv[1])[:5]
    return m, top


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=CA.BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    n = CA.NL ** 3
    print(f"=== per-chunk gradient memory, RES={RES_G}, buf={BUF} -> {CA.NL}^3 patch "
          f"({n/1e6:.1f}M particles), chunk_size={CA.CHUNK}, "
          f"step_loop={CA.STEP_LOOP} ===", flush=True)
    print(f"{'N_P':>4} {'temp':>10} {'args':>10} {'out':>10} {'total':>10}   largest buffers",
          flush=True)
    prev = None
    for n_p in (1, 2, 4, 8):
        m, top = probe(cosmo, n_p)
        tmp = getattr(m, "temp_size_in_bytes", 0) / GIB
        arg = getattr(m, "argument_size_in_bytes", 0) / GIB
        out = getattr(m, "output_size_in_bytes", 0) / GIB
        tot = tmp + arg + out
        lead = ", ".join(f"{k}={v/GIB:.2f}G" for k, v in top[:3])
        print(f"{n_p:4d} {tmp:9.2f}G {arg:9.2f}G {out:9.2f}G {tot:9.2f}G   {lead}", flush=True)
        if prev is not None:
            print(f"       -> temp grew {tmp - prev:+.2f} GiB from N_P={n_p//2} to {n_p}",
                  flush=True)
        prev = tmp


if __name__ == "__main__":
    main()
