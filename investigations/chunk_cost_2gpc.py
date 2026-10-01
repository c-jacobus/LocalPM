"""Cost of tiling a 2 Gpc/h box at 512/Gpc (dx = 1.953125 Mpc/h) with the APERIODIC solver.

The question: what does one `hyppm.chunked.run_chunk` cost, and which configuration minimises the
total for the whole volume? The arithmetic that governs everything:

    N_chunks = (2000/L_core)^3 = (1024/res_core)^3
    t_total  = N_chunks * t_chunk          ->   t_per_Gpc3 = (512/res_core)^3 * t_chunk

so the CORE size enters cubically. Equivalently, at fixed dx the total work is
`(cells in the volume) x overhead`, `overhead = (res_local/res_core)^3 = (1 + 2b/L_core)^3` -- the
buffer is pure redundant volume, and a big chunk amortises it. Two consequences worth stating
before any measurement: a 128-cell core can NEVER reach a 60 s/Gpc^3 target (it would need
`t_chunk < 1 s`), and halving the buffer is worth as much as a large constant-factor speedup.

The substep count does NOT depend on chunk size: `m_n = Delta_eta_n / max_stable_deta` with
`max_stable_deta ~ dx/cs`, so at fixed dx every chunk pays the same per-cell substep budget
whatever its extent. That is why `res_core` is the dominant lever and why the substep BUDGET
(sec 26's Option A) is the other one.

Synthetic inputs (shapes and flop counts are what set cost; accuracy is validated elsewhere).
Timing is WARM -- the first call compiles, the second is what a production sweep would pay per
chunk after the first.

usage: python chunk_cost_2gpc.py RES_CORE BUF_CELLS [N_P] [LEVERS]
   LEVERS: comma-separated among  f32, nocheck, unroll<N>, budget<E>, ghost<F>, taumin
"""
import json
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.chunked import run_chunk
from hyppm import driver

COSMO_KWARGS = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736,
                    n_s=0.9649, sigma8=0.8079)
DX = 2000.0 / 1024.0           # 512 cells per Gpc/h -- the resolution floor the question sets
A_INI, A_END = 1.0 / 100.0, 1.0
OUT = "/pscratch/sd/c/cjacobus/hyppm_runs/chunk_cost"


def peak_gib():
    st = jax.devices()[0].memory_stats()
    if st and st.get("peak_bytes_in_use"):
        return st["peak_bytes_in_use"] / 1024 ** 3
    import subprocess
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        o = subprocess.check_output(["nvidia-smi", f"--id={idx}", "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"])
        return float(o.decode().strip()) / 1024
    except Exception:
        return None


def main():
    res_core = int(sys.argv[1])
    buf = int(sys.argv[2])
    n_p = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    levers = sys.argv[4].split(",") if len(sys.argv) > 4 else []
    res_local = res_core + 2 * buf
    ghost_factor = next((int(l[5:]) for l in levers if l.startswith("ghost")), 2)
    unroll = next((int(l[6:]) for l in levers if l.startswith("unroll")), None)
    budget = next((float(l[6:]) for l in levers if l.startswith("budget")), None)
    f32 = "f32" in levers
    nocheck = "nocheck" in levers
    taumin = "taumin" in levers
    ws0 = next((int(l[2:]) for l in levers if l.startswith("ws")), 1000)

    # the ghost mesh covers the chunk plus its surroundings at a coarser spacing (the already
    # validated decoupling): its resolution is what memory cares about, not the volume it spans.
    res_ghost = next((int(l[3:]) for l in levers if l.startswith("rg")), 288)
    dx_ghost = DX * ghost_factor
    boxsize_local = res_local * DX
    boxsize_ghost = res_ghost * dx_ghost

    tag = f"c{res_core}_b{buf}_np{n_p}" + ("_" + "_".join(levers) if levers else "")
    res = dict(tag=tag, res_core=res_core, buf=buf, res_local=res_local, n_p=n_p, dx=DX,
               levers=levers, ghost_factor=ghost_factor, res_ghost=res_ghost,
               overhead=(res_local / res_core) ** 3,
               n_chunks_2gpc=(1024 / res_core) ** 3)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=2000.0, cosmo=COSMO_KWARGS, precision="double")
             .with_timetables().cosmo)
    dt = jnp.float32 if f32 else jnp.float64
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    q_local = jnp.asarray(onp.asarray(DiscoDJ(dim=3, res=res_local, boxsize=boxsize_local,
                                              cosmo=COSMO_KWARGS, precision="double").q),
                          dtype=dt).reshape(-1, 3)
    gp_local = (jax.random.normal(k1, q_local.shape, dtype=dt) * 0.05)
    gm_local = jnp.zeros_like(gp_local)
    q_ghost = jnp.asarray(onp.asarray(DiscoDJ(dim=3, res=res_ghost, boxsize=boxsize_ghost,
                                              cosmo=COSMO_KWARGS, precision="double").q),
                          dtype=dt).reshape(-1, 3)
    gp_ghost = jax.random.normal(k2, q_ghost.shape, dtype=dt) * 0.05
    gm_ghost = jnp.zeros_like(gp_ghost)

    kw = dict(res_local=res_local, boxsize_local=boxsize_local, dx_local=DX,
              res_ghost=res_ghost, boxsize_ghost=boxsize_ghost, dx_ghost=dx_ghost,
              lo_x=-buf, hi_x=res_core + buf, lo_y=-buf, hi_y=res_core + buf,
              lo_z=-buf, hi_z=res_core + buf,
              a_ini=A_INI, a_end=A_END, n_p=n_p, cs=1.0, shell_width=10,
              chunk_size_local=res_local ** 2, chunk_size_ghost=None, n_chunks_ghost=1,
              apply_correction=True, warm_start_predictor="growth_scaled",
              warmstart_step0=ws0, warmstart_per_step=0,
              use_checkpoint=not nocheck, dtype_num=(32 if f32 else 64))

    # substep budget (sec 26 Option A): damp at the OPEN chunk's own lowest Dirichlet mode and
    # spend a fixed number of e-folds per step instead of integrating the full elapsed time.
    sched = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p)
    m_full, _deta = driver.subcycle_counts(cosmo, sched["all_a"], DX, 1.0)
    res["warmstart_step0"] = ws0
    res["m_total_full"] = int(onp.sum(onp.asarray(m_full)))
    res["m_per_step"] = [int(v) for v in m_full]
    if taumin or budget:
        k_min = onp.sqrt(3.0) * onp.pi / ((res_local + 1) * DX)
        kw["tau"] = float(2.0 * 1.0 * k_min)          # critical damping at the chunk's own k_min
        res["tau_kmin"] = kw["tau"]
    if budget:
        # Option A (PHASE_RESULTS sec 26): an OPEN chunk's transients relax at its own lowest
        # Dirichlet mode, so a FIXED number of e-folds per step suffices -- the field solve becomes
        # a fixed-depth relaxation rather than a true-time integration. m = e-folds / (tau*deta/2).
        from hyppm.bullfrog import BullFrogSchedule
        s = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p, dtype_num=64)
        _, deta_n = driver.subcycle_counts(cosmo, s["all_a"], DX, 1.0)
        m_b = [max(4, int(onp.ceil(budget / (kw["tau"] * float(d) / 2.0)))) for d in deta_n]
        m_b = [min(mb, int(mf)) for mb, mf in zip(m_b, m_full)]   # never MORE than the CFL count
        res["m_total_budget"] = int(sum(m_b))
        res["m_per_step_budget"] = m_b
        kw["schedule"] = BullFrogSchedule(
            alpha=tuple(float(v) for v in s["alpha"]), beta=tuple(float(v) for v in s["beta"]),
            ddrift1=tuple(float(v) for v in s["ddrift1"]),
            ddrift2=tuple(float(v) for v in s["ddrift2"]),
            m_n=tuple(int(v) for v in m_b), deta_n=tuple(float(v) for v in deta_n),
            all_a=tuple(float(v) for v in s["all_a"]),
            all_D=tuple(float(v) for v in s["all_D"]))

    if unroll:
        kw["substep_unroll"] = unroll      # the chunk's own scan had none (driver's default is 8)
        res["unroll"] = unroll

    try:
        t0 = time.time()
        out = run_chunk(cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost, **kw)
        out[0].block_until_ready()
        res["cold_s"] = time.time() - t0
        t0 = time.time()
        out = run_chunk(cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost, **kw)
        out[0].block_until_ready()
        res["warm_s"] = time.time() - t0
        res["out_dtype"] = str(out[0].dtype)   # did float32 actually survive, or get promoted?
        res["ok"] = True
    except Exception as e:
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    res["peak_gib"] = peak_gib()
    if res.get("ok"):
        res["s_per_gpc3"] = (512.0 / res_core) ** 3 * res["warm_s"]
        res["s_2gpc_box"] = 8.0 * res["s_per_gpc3"]
        m_exec = res.get("m_total_budget", res["m_total_full"]) + 1000   # + warm-start relaxation
        res["cell_substeps_per_s"] = res_local ** 3 * m_exec / res["warm_s"]
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
