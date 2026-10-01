"""Compiled memory for ONE chunk's forward and gradient at a given (BOX, RES, BUF).

Compile-only (`.lower().compile().memory_analysis()`), no execution -- the technique CLAUDE.md
endorses for exactly this decision, so a multi-hour launch is never spent on a memory guess.
Inputs are synthetic: peak memory depends on shapes, not values.

Mirrors `chunk_infer_rsd_smooth.make_core` exactly (run_chunk + the LOS fused-scan deposit), so
what it reports is the real per-chunk cost, not `run_chunk` alone.
"""
import os
import numpy as onp
import jax, jax.numpy as jnp

import chunk_infer_openbc as CO
from hyppm import bullfrog, chunked, hyperbolic
from hyppm.paint import build_los_svd_basis
from hyppm.paint_fused_scan import deposit_los_fused_scan
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

BOX, RES, NC, NL, BUF, DX = CO.BOX, CO.RES_G, CO.NC, CO.NL, CO.BUF, CO.DX
BOX_L, RES_GH, DX_GH = CO.BOX_L, CO.RES_GH, CO.DX_GH
A_INI, A_END = 1.0 / (1.0 + hc.Z_INIT), 1.0
# `chunk_size` must EXACTLY divide `n_part_local` (CLAUDE.md, RES_SUB_CORE=512 capacity work).
# `NL**3 // 16` happens to be exact at NL=180 but is NOT at NL=462 -- use `NL**2`, which divides
# `NL**3` by construction at any NL.
CHUNK_LOCAL = NL ** 2
N_CELLS = max(6, int(round(24 * 1.953125 / DX)))
EFOLDS = float(os.environ.get("CR_EFOLDS", 5.0))
GIB = 1024 ** 3


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    tau = float(hyperbolic.critical_damping(CO.CS, k_min))
    deta = float(hyperbolic.max_stable_deta(DX, CO.CS, safety=0.9))
    m_fix = int(onp.ceil(2.0 * EFOLDS / (tau * deta)))
    print(f"  BOX={BOX:.0f} RES={RES} BUF={BUF} NL={NL} n_part={NL**3:,} "
          f"RES_GH={RES_GH} n_ghost={RES_GH**3:,}", flush=True)
    print(f"  Option A: tau={tau:.6f} deta={deta:.4f} m={m_fix}/step", flush=True)

    # reuse the runner's own schedule builder rather than reconstructing the dataclass
    from hyppm.inference import smooth_step_schedule as SS
    sd = SS.bullfrog_schedule_smooth(cosmo, A_INI, A_END, 8.0, dtype_num=64, n_max=8)
    n = sd["n_steps"]
    sched = bullfrog.BullFrogSchedule(
        alpha=tuple(float(v) for v in sd["alpha"]), beta=tuple(float(v) for v in sd["beta"]),
        ddrift1=tuple(float(v) for v in sd["ddrift1"]),
        ddrift2=tuple(float(v) for v in sd["ddrift2"]),
        m_n=tuple(int(m_fix) for _ in range(n)), deta_n=tuple(float(deta) for _ in range(n)),
        all_a=tuple(float(v) for v in sd["all_a"]), all_D=tuple(float(v) for v in sd["all_D"]))

    q_loc = CO.q_local_flat()
    q_gh = CO.q_ghost_flat()
    gidx = chunked.build_ghost_idx(-BUF, -BUF + NL, -BUF, -BUF + NL, -BUF, -BUF + NL,
                                   CO.GF, RES_GH)
    sig_pop = onp.abs(onp.random.default_rng(0).normal(2.8, 1.0, 5000)) * (1.953125 / DX)
    basis = build_los_svd_basis(sig_pop, DX, n_cells=N_CELLS, n_modes=5)
    LOS = jnp.array([0.0, 0.0, 1.0])

    def core(psi1, W, sig, gp_ghost):
        x, _a, _b, _c, pi = chunked.run_chunk(
            cosmo, q_loc, psi1.reshape(-1, 3), jnp.zeros((NL ** 3, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, BOX_L, DX, RES_GH, BOX, DX_GH, 0, NL, 0, NL, 0, NL,
            A_INI, A_END, sched.n_steps, cs=CO.CS, shell_width=CO.SHELL,
            chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=CO.WS0, warmstart_per_step=0, use_checkpoint=True,
            schedule=sched, tau=tau, return_momentum=True, ghost_idx=gidx)
        w = W.reshape(-1, 1)
        pos_s = x + jnp.sum(pi * LOS, axis=-1, keepdims=True) * 0.5295 * LOS
        d = deposit_los_fused_scan(pos_s, w, sig.reshape(-1), NL, BOX_L, basis,
                                   axis=2, chunk=CHUNK_LOCAL)
        return d[(slice(BUF, BUF + NC),) * 3]

    sh = jax.ShapeDtypeStruct((NL, NL, NL, 3), jnp.float64)
    shw = jax.ShapeDtypeStruct((NL, NL, NL), jnp.float64)
    shg = jax.ShapeDtypeStruct((RES_GH, RES_GH, RES_GH, 3), jnp.float64)
    shc = jax.ShapeDtypeStruct((NC, NC, NC), jnp.float64)

    for label, fn, args in (
            ("forward", jax.jit(core), (sh, shw, shw, shg)),
            ("gradient", jax.jit(jax.grad(lambda p, W, s, g, c: jnp.sum(core(p, W, s, g) * c),
                                          argnums=(0, 1, 2, 3))), (sh, shw, shw, shg, shc))):
        try:
            ma = fn.lower(*args).compile().memory_analysis()
            tot = (ma.temp_size_in_bytes + ma.argument_size_in_bytes +
                   ma.output_size_in_bytes + ma.generated_code_size_in_bytes)
            print(f"  {label:9s} temp={ma.temp_size_in_bytes/GIB:7.2f}  "
                  f"args={ma.argument_size_in_bytes/GIB:6.2f}  "
                  f"out={ma.output_size_in_bytes/GIB:6.2f}  "
                  f"TOTAL={tot/GIB:7.2f} GiB   {'FITS' if tot/GIB < 36 else 'TOO BIG (40GB A100)'}",
                  flush=True)
        except Exception as e:
            print(f"  {label:9s} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)

    if int(os.environ.get("PROBE_RUN", "0")):
        import time
        rng = onp.random.default_rng(1)
        p0 = jnp.asarray(rng.normal(0, 1, (NL, NL, NL, 3)) * 0.1)
        w0 = jnp.asarray(rng.normal(1, 0.1, (NL, NL, NL)))
        s0 = jnp.asarray(onp.abs(rng.normal(2.8, 1.0, (NL, NL, NL))))
        g0 = jnp.asarray(rng.normal(0, 1, (RES_GH, RES_GH, RES_GH, 3)) * 0.1)
        c0 = jnp.ones((NC, NC, NC))
        gfn = jax.jit(jax.grad(lambda p, W, s_, g, c: jnp.sum(core(p, W, s_, g) * c),
                               argnums=(0, 1, 2, 3)))
        t0 = time.time(); r = gfn(p0, w0, s0, g0, c0); jax.block_until_ready(r)
        t_cold = time.time() - t0
        t0 = time.time(); r = gfn(p0, w0, s0, g0, c0); jax.block_until_ready(r)
        t_warm = time.time() - t0
        print(f"  RUN: gradient cold={t_cold:.1f}s (incl compile)  warm={t_warm:.2f}s "
              f"per chunk", flush=True)


if __name__ == "__main__":
    main()
