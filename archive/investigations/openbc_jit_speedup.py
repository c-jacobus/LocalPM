"""How much of the open-BC chunk's `13.6x` penalty does making `run_chunk` jit-traceable recover?

`openbc_cost_probe.py` measured one open-BC chunk forward at `6.95 s` against the buffered-periodic
patch's `0.51 s` at the same resolution, and attributed essentially all of the gap to a structural
remainder: float64 throughout, DISCO-DJ `scatter`/`gather` instead of the fused scanned primitives,
a whole-box 2LPT-ghost scatter plus FFT Poisson solve every step, and -- gating all the others --
`run_chunk` not being `jax.jit`-traceable, so nothing fuses and `pmap` is unavailable.

That last one is now fixed: `hyppm.bullfrog.resolve` produces a `BullFrogSchedule` of Python
scalars and `run_chunk(schedule=...)` takes it, which is what lets the whole function cross a
`jit` boundary (`tests/test_v_run_chunk_jit.py`). So the attribution is directly testable rather
than a hypothesis: jit the SAME function, change nothing else, and see what moves.

Measures forward and gradient, eager vs jitted, against the periodic patch at the same resolution.
The gradient is the number that matters -- an inference loop is gradient-dominated.

Usage: OJ_RES=128 OJ_BUF=16 python3 openbc_jit_speedup.py
"""
import os
import time

import numpy as onp

RES_G = int(os.environ.get("OJ_RES", 128))
BUF = int(os.environ.get("OJ_BUF", 16))
os.environ.setdefault("CO_RES", str(RES_G))
os.environ.setdefault("CO_BUF", str(BUF))
os.environ.setdefault("CO_NP", os.environ.get("OJ_NP", "8"))
os.environ.setdefault("CA_RES", str(RES_G))
os.environ.setdefault("CA_BUF", str(BUF))
os.environ.setdefault("CA_F32", "1")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_openbc as OB
import chunk_infer_anneal as CA
from hyppm import bullfrog, chunked
from hyppm.paint_gather import scatter_multi_scan
from discodj import DiscoDJ

N_P = int(os.environ.get("OJ_NP", 8))


def timeit(fn, *args, n=2):
    jax.block_until_ready(fn(*args))          # compile / warm up, not timed
    t0 = time.time()
    for _ in range(n):
        jax.block_until_ready(fn(*args))
    return (time.time() - t0) / n


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=OB.BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    _d = onp.load(OB.CACHE / f"dL_true_{RES_G}.npy")
    dL = jnp.asarray(_d * (0.05 / onp.std(_d)))
    del _d
    o = OB.chunk_origins()[0]
    q_loc, q_gh = OB.q_local_flat(), OB.q_ghost_flat()
    P, W, G = OB.global_pieces(dL)
    p_patch, w_patch, g_ghost = OB.extract(P, o), OB.extract(W, o), G
    lo_x, lo_y, lo_z = (v - OB.BUF for v in o)
    n = OB.NL ** 3
    sched = bullfrog.resolve(cosmo, OB.A_INI, 1.0, N_P, OB.DX, OB.CS)

    print(f"=== open-BC chunk, jit vs eager: {RES_G}^3 / 1 Gpc, {OB.NL}^3 patch "
          f"({n/1e6:.2f}M particles), ghost {OB.RES_GH}^3, N_P={N_P} ===", flush=True)
    print(f"    schedule resolved outside the trace; uniform_m cost if scanned = "
          f"{sched.uniform_m_cost:.2f}x", flush=True)

    def core(psi1_patch, W_patch, gp_ghost, schedule):
        x, _a, _b, _c = chunked.run_chunk(
            cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((OB.RES_GH ** 3, 3)),
            OB.NL, OB.BOX_L, OB.DX, OB.RES_GH, OB.BOX, OB.DX_GH,
            lo_x, lo_x + OB.NL, lo_y, lo_y + OB.NL, lo_z, lo_z + OB.NL,
            OB.A_INI, 1.0, N_P, cs=OB.CS, shell_width=OB.SHELL,
            chunk_size_local=OB.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=False, warmstart_step0=OB.WS0, warmstart_per_step=0,
            use_checkpoint=True, schedule=schedule)
        mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1), OB.NL, OB.BOX_L, OB.CHUNK_LOCAL)[0]
        return (mesh / (n / OB.NL ** 3))[OB.BUF:OB.BUF + OB.NC,
                                         OB.BUF:OB.BUF + OB.NC, OB.BUF:OB.BUF + OB.NC]

    rng = onp.random.default_rng(5)
    cot = jnp.asarray(rng.normal(size=(OB.NC,) * 3))

    def dot_eager(p, w, g):
        return jnp.sum(core(p, w, g, None) * cot)

    def dot_jit(p, w, g):
        return jnp.sum(core(p, w, g, sched) * cot)

    rows = []
    # eager: `schedule=None` resolves internally, exactly the pre-fix path
    t_f_eager = timeit(lambda p, w, g: core(p, w, g, None), p_patch, w_patch, g_ghost)
    t_g_eager = timeit(jax.grad(dot_eager, argnums=(0, 1, 2)), p_patch, w_patch, g_ghost)
    rows.append(("open-BC, eager (schedule=None)", t_f_eager, t_g_eager))

    # jitted: only possible because the schedule is resolved outside the trace
    f_j = jax.jit(lambda p, w, g: core(p, w, g, sched))
    g_j = jax.jit(jax.grad(dot_jit, argnums=(0, 1, 2)))
    t_f_jit = timeit(f_j, p_patch, w_patch, g_ghost)
    t_g_jit = timeit(g_j, p_patch, w_patch, g_ghost)
    rows.append(("open-BC, jitted (schedule=)", t_f_jit, t_g_jit))

    # correctness: the jit path must agree with eager
    a = onp.asarray(core(p_patch, w_patch, g_ghost, None))
    b = onp.asarray(f_j(p_patch, w_patch, g_ghost))
    rel = float(onp.max(onp.abs(a - b)) / max(onp.max(onp.abs(a)), 1e-30))

    # the buffered-periodic patch at the same resolution, for scale
    CA.N_CHUNK, CA.BUF, CA.NC = OB.N_CHUNK, BUF, OB.NC
    CA.NL, CA.BOX_L = OB.NL, OB.BOX_L
    CA.STEP_LOOP = "scan"
    fwd_p = CA.make_patch_dynamics(cosmo, N_P)
    Pg, Wg = CA.global_pieces(dL)
    pp, ww = CA.extract(Pg, o), CA.extract(Wg, o)

    def dot_p(p, w):
        return jnp.sum(fwd_p(p, w) * cot)

    t_f_per = timeit(jax.jit(fwd_p), pp, ww, n=3)
    t_g_per = timeit(jax.jit(jax.grad(dot_p, argnums=(0, 1))), pp, ww, n=3)
    rows.append(("buffered-periodic patch (scan, fp32)", t_f_per, t_g_per))

    print(f"\n    jit vs eager agreement: {rel:.3e} max relative\n", flush=True)
    print(f"{'configuration':38} {'forward':>9} {'gradient':>10}", flush=True)
    for label, tf, tg in rows:
        print(f"{label:38} {tf:8.2f}s {tg:9.2f}s", flush=True)
    print(f"\n    jit speedup over eager:   forward {t_f_eager/max(t_f_jit,1e-9):.2f}x   "
          f"gradient {t_g_eager/max(t_g_jit,1e-9):.2f}x", flush=True)
    print(f"    remaining open-BC penalty vs periodic: forward "
          f"{t_f_jit/max(t_f_per,1e-9):.1f}x   gradient {t_g_jit/max(t_g_per,1e-9):.1f}x",
          flush=True)
    print(f"    (pre-fix penalty was forward {t_f_eager/max(t_f_per,1e-9):.1f}x   "
          f"gradient {t_g_eager/max(t_g_per,1e-9):.1f}x)", flush=True)


if __name__ == "__main__":
    main()
