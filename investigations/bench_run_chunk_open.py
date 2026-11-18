"""run_chunk at the production OPEN geometry and its memory (2026-10-20, user: a 512^3 chunk with a 24 / 32-cell buffer must fit
one 80 GB A100, forward + gradient): local chunk NL = C + 2 B at dx = 1.953 Mpc/h, the 2LPT ghost deposit on a decoupled coarse
mesh over a padded super-box (ghost_factor GF, RES_G^3 cells), pre-resolved schedule and ghost indices (jit-able, as the
sampling harness runs it), TSC by default, float32. Prints the COMPILED memory (temp / args / out) of forward + gradient before
running it, then warm timings. Synthetic but physical ICs (DISCO-DJ 2LPT for the chunk and for the ghost super-box).
    BRO_C=512 BRO_B=32 BRO_GF=2 BRO_RESG=576 BRO_WORDER=3 python bench_run_chunk_open.py  -> appends results/bench_run_chunk_open.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp
from discodj import DiscoDJ

from hyppm import chunked, bullfrog

C, B = int(os.environ.get("BRO_C", 512)), int(os.environ.get("BRO_B", 32))
GF, RESG = int(os.environ.get("BRO_GF", 2)), int(os.environ.get("BRO_RESG", 576))
WO, NP = int(os.environ.get("BRO_WORDER", 3)), int(os.environ.get("BRO_NP", 12))
A_INI = float(os.environ.get("BRO_AINI", 0.1))
DX = 1000.0 / 512; NL = C + 2 * B; BOX_L = NL * DX
from hyppm.paint_gather import _chunk_step                    # DISCO-DJ's chunked scatter needs an EXACT divisor of n
CL = _chunk_step(NL ** 3, int(os.environ.get("BRO_CHUNK_LOCAL", 2 ** 21)))
CG = _chunk_step(int(os.environ.get("BRO_RESG", 576)) ** 3, int(os.environ.get("BRO_CHUNK_GHOST", 2 ** 21)))
DXG = GF * DX; BOXG = RESG * DXG
assert RESG * GF >= NL + 2 * 16, "the ghost super-box must contain the chunk with a margin"
CK = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736, n_s=0.9649, sigma8=0.8079)


def ics(res, box, seed):
    dj = (DiscoDJ(dim=3, res=res, boxsize=box, cosmo=CK, precision="single").with_timetables()
          .with_linear_ps(transfer_function="Eisenstein-Hu").with_ics(white_noise_space="real", seed=seed)
          .with_lpt(n_order=2, exact_growth=True))
    f = lambda a: jnp.asarray(onp.asarray(a), dtype=jnp.float32).reshape(-1, 3)
    return dj.cosmo, f(dj.q), f(dj._lpt.psi["psi_1"]), f(dj._lpt.psi["psi_2_ex"])


cosmo, q_l, gp_l, gm_l = ics(NL, BOX_L, 0)
_, q_g, gp_g, gm_g = ics(RESG, BOXG, 1)
lo = (RESG * GF - NL) // 2                                     # the chunk centred in the super-box (fine cells)
sched = bullfrog.resolve(cosmo, A_INI, 1.0, NP, DX, 1.0, dtype_num=32)
gidx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, GF, RESG)
print(f"chunk C {C} + B {B} = NL {NL} ({NL ** 3 / 1e6:.0f} M particles), ghost {RESG}^3 at dx {DXG:.2f} over {BOXG:.0f} Mpc/h; "
      f"worder {WO}; {NP} steps from a = {A_INI}; substeps {sched.m_n}", flush=True)
w_ = jax.random.normal(jax.random.PRNGKey(8), gp_l.shape, jnp.float32)


def loss(gp_l_, gp_g_, gm_l, gm_g):                      # big arrays as ARGUMENTS: a closure would embed them as constants
    w_ = jax.random.normal(jax.random.PRNGKey(8), gp_l_.shape, jnp.float32)   # the loss weights, in-graph (no 2.3 GB argument)
    x, _n, _b, _r, pi = chunked.run_chunk(
        cosmo, None, gp_l_, gm_l, None, gp_g_, gm_g, NL, BOX_L, DX, RESG, BOXG, DXG, lo, lo + NL, lo, lo + NL, lo, lo + NL,
        A_INI, 1.0, NP, cs=1.0, shell_width=10, chunk_size_local=CL, chunk_size_ghost=CG, n_chunks_ghost=1,
        apply_correction=False, warmstart_step0=int(os.environ.get("BRO_WS0", 1000)), warmstart_per_step=0, use_checkpoint=True,
        schedule=sched, return_momentum=True, ghost_idx=gidx, dtype_num=32, worder=WO)
    return jnp.sum(w_ * jnp.sin(2 * onp.pi * x / BOX_L)) + 1e-3 * jnp.sum(w_ * pi)


ARGS = (gp_l, gp_g, gm_l, gm_g)                              # the lattices are generated inside run_chunk (q = None)
del q_l, q_g
fwd = jax.jit(loss)
vg = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
rec = dict(C=C, B=B, NL=NL, GF=GF, RESG=RESG, worder=WO, n_p=NP)
for name, f_ in ((("forward", fwd),) if os.environ.get("BRO_ONLY_FWD_MEM") == "1" else (("forward", fwd), ("forward_and_gradient", vg))):
    ma = f_.lower(*ARGS).compile().memory_analysis()
    rec[f"{name}_compiled_gib"] = dict(temp=ma.temp_size_in_bytes / 2 ** 30, args=ma.argument_size_in_bytes / 2 ** 30,
                                       out=ma.output_size_in_bytes / 2 ** 30)
    print(f"[mem] {name}: temp {ma.temp_size_in_bytes / 2 ** 30:.2f} GiB  args {ma.argument_size_in_bytes / 2 ** 30:.2f}  "
          f"out {ma.output_size_in_bytes / 2 ** 30:.2f}", flush=True)
if os.environ.get("BRO_MEM_ONLY") != "1":
    tf, tg = [], []
    for rep in range(int(os.environ.get("BRO_REPS", 2))):
        t0 = time.time(); jax.block_until_ready(fwd(*ARGS)); t1 = time.time()
        jax.block_until_ready(vg(*ARGS)); t2 = time.time()
        tf.append(t1 - t0); tg.append(t2 - t1)
        print(f"rep {rep}: forward {t1 - t0:.2f} s, forward + gradient {t2 - t1:.2f} s", flush=True)
    rec.update(t_forward=min(tf[1:] or tf), t_value_and_grad=min(tg[1:] or tg),
               gpu_peak_gib=max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 2 ** 30)
print(json.dumps(rec), flush=True)
p = Path(__file__).resolve().parents[1] / "results" / "bench_run_chunk_open.json"
allr = json.loads(p.read_text()) if p.exists() else []
allr.append(dict(rec, tag=os.environ.get("BRO_TAG", ""), fused=os.environ.get("HYPPM_FUSED_GATHER", "1")))
p.write_text(json.dumps(allr, indent=1))
