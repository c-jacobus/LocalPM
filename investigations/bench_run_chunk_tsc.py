"""run_chunk (the omega / sampling N-body) with CIC vs TSC, and TSC with the fused 3-channel block gather (HYPPM_FUSED_GATHER),
on a periodic box: warm forward and forward + gradient (of a scalar of the final positions wrt the 2LPT displacement), float32,
one GPU. The periodic geometry of SAMPLING_RESULTS 9.13 (192^3 at dx = 1.953 Mpc/h).
    HYPPM_FUSED_GATHER=0|1 BRC_WORDER=2|3 BRC_RES=192 BRC_NP=8 python bench_run_chunk_tsc.py -> appends results/bench_run_chunk_tsc.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp
from discodj import DiscoDJ

from hyppm.chunked import run_chunk

RES = int(os.environ.get("BRC_RES", 192)); NP = int(os.environ.get("BRC_NP", 8)); WO = int(os.environ.get("BRC_WORDER", 3))
DX = 1000.0 / 512; BOX = RES * DX
CK = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736, n_s=0.9649, sigma8=0.8079)
dj = (DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=CK, precision="single").with_timetables()
      .with_linear_ps(transfer_function="Eisenstein-Hu").with_ics(white_noise_space="real", seed=0)
      .with_lpt(n_order=2, exact_growth=True))
f = lambda a: jnp.asarray(onp.asarray(a), dtype=jnp.float32).reshape(-1, 3)
cosmo, q, gp, gm = dj.cosmo, f(dj.q), f(dj._lpt.psi["psi_1"]), f(dj._lpt.psi["psi_2_ex"])
kw = dict(res_local=RES, boxsize_local=BOX, dx_local=DX, res_ghost=RES, boxsize_ghost=BOX, dx_ghost=DX, lo_x=0, hi_x=RES, lo_y=0,
          hi_y=RES, lo_z=0, hi_z=RES, a_ini=0.02, a_end=1.0, n_p=NP, cs=1.0, shell_width=0, apply_correction=True,
          warm_start_predictor="growth_scaled", warmstart_step0=200, warmstart_per_step=0, use_checkpoint=True,
          return_last_force=False, worder=WO, dtype_num=32,
          chunk_size_local=int(os.environ.get("BRC_CHUNK", 2 ** 21)))
w_ = jax.random.normal(jax.random.PRNGKey(8), gp.shape, jnp.float32)
loss = lambda g_: jnp.sum(w_ * jnp.sin(2 * onp.pi * run_chunk(cosmo, q, g_, gm, q, g_, gm, **kw)[0] / BOX))
fwd = loss; vg = jax.value_and_grad(loss)                  # run_chunk resolves its schedule outside any trace (eager, as its gate)
tf, tg = [], []
for rep in range(int(os.environ.get("BRC_REPS", 3))):               # rep 0 compiles
    t0 = time.time(); jax.block_until_ready(fwd(gp)); t1 = time.time()
    if os.environ.get("BRC_FWD_ONLY") != "1":
        jax.block_until_ready(vg(gp))
    t2 = time.time()
    tf.append(t1 - t0); tg.append(t2 - t1)
    print(f"rep {rep}: forward {t1 - t0:.2f} s, forward + gradient {t2 - t1:.2f} s", flush=True)
peak = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 2 ** 30
rec = dict(res=RES, n_p=NP, worder=WO, fused_gather=os.environ.get("HYPPM_FUSED_GATHER", "0"), t_forward=min(tf[1:]),
           t_value_and_grad=min(tg[1:]), gpu_peak_gib=peak)
print(json.dumps(rec), flush=True)
p = Path(__file__).resolve().parents[1] / "results" / "bench_run_chunk_tsc.json"
allr = json.loads(p.read_text()) if p.exists() else []
allr = [r for r in allr if not (r["res"] == RES and r["worder"] == WO and r["fused_gather"] == rec["fused_gather"])] + [rec]
p.write_text(json.dumps(allr, indent=1))
