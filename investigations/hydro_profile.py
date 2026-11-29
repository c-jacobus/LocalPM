"""Cost profile of the differentiable hydro forward (FLUID_RESULTS sec 19): forward / gradient wall time (warm) and peak device memory,
plus XLA's compiled memory analysis, for one configuration per process (peak memory is per process).

usage: python hydro_profile.py N STEPS [LABEL]    env knobs are the model's own (cosmo_gas.CHUNK via HP_CHUNK, cooling via HP_NSUB /
       HP_NBIS, PAIR_REMAT via HP_PAIR_REMAT, HP_FB=0 for gas without sub-grid physics) -> results/gate_hydro_profile.json (key LABEL)
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_hydro_profile.json")


def main(n, steps, label):
    import camels_fit_subgrid as cf
    from hyppm.fluid import subgrid_model as sm, cosmo_gas as cg, cooling as cl
    if os.environ.get("HP_CHUNK"):
        cg.CHUNK = int(os.environ["HP_CHUNK"])
    if os.environ.get("HP_STEP_REMAT"):
        cg.STEP_REMAT = os.environ["HP_STEP_REMAT"] == "1"
    if os.environ.get("HP_SAVE_ROOT"):
        cg.SAVE_COOL_ROOT = os.environ["HP_SAVE_ROOT"] == "1"
    if os.environ.get("HP_PAIR_REMAT"):
        cg.PAIR_REMAT = os.environ["HP_PAIR_REMAT"] == "1"
    fits = json.load(open(cf.OUT))
    u = {k: jnp.asarray(v, jnp.float32) for k, v in fits["TNG_s96"]["best_u"].items()}
    th = sm.to_theta(u)
    fp = cf.fiducial() if os.environ.get("HP_FB", "1") == "1" else None
    t0 = time.time()
    m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=jnp.float32, cfl=0.45, theta0=th if fp is not None else None)
    t_sched = time.time() - t0
    e = m.band_edges()

    def loss(u, x0):
        o = m.forward(sm.to_theta(u) if fp is not None else None, x0=x0, U0=m.gas_from_particles(x0, m.p0))
        tot = (1 - m.fbar) * o["dm"] + m.fbar * o["gas"]
        return jnp.sum(jnp.log(m.band_power(tot, e))) + jnp.sum(jnp.log(m.band_power(o["gas"], e))) + jnp.sum(jnp.log(m.band_power(o["P"], e)))
    f = jax.jit(loss)
    g = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
    rec = dict(n=n, steps=steps, n_sub=list(m.sched.n_sub), t_schedule_s=t_sched, chunk=cg.CHUNK, pair_remat=cg.PAIR_REMAT,
               step_remat=cg.STEP_REMAT, fb=fp is not None)
    for name, fn in (("forward", f), ("gradient", g)):
        t0 = time.time()
        lo = fn.lower(u, m.x0)
        co = lo.compile()
        rec[f"{name}_compile_s"] = time.time() - t0
        try:
            ma = co.memory_analysis()
            rec[f"{name}_xla_temp_GiB"] = ma.temp_size_in_bytes / 2 ** 30
            rec[f"{name}_xla_args_out_GiB"] = (ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2 ** 30
        except Exception as ex:                                       # noqa
            rec[f"{name}_xla_temp_GiB"] = None
        r = co(u, m.x0); jax.block_until_ready(r)
        ts = []
        for _ in range(2):
            t0 = time.time(); r = co(u, m.x0); jax.block_until_ready(r); ts.append(time.time() - t0)
        rec[f"{name}_s"] = min(ts)
    st = jax.devices()[0].memory_stats() or {}
    rec["peak_GiB"] = st.get("peak_bytes_in_use", 0) / 2 ** 30
    print(f"[profile {label}] n {n} steps {steps} chunk {cg.CHUNK}: forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s "
          f"(ratio {rec['gradient_s'] / rec['forward_s']:.2f}); XLA temp fwd {rec['forward_xla_temp_GiB']:.1f} / grad "
          f"{rec['gradient_xla_temp_GiB']:.1f} GiB; peak {rec['peak_GiB']:.1f} GiB; compile {rec['forward_compile_s']:.0f} / "
          f"{rec['gradient_compile_s']:.0f} s; schedule {t_sched:.0f} s; n_sub sum {sum(m.sched.n_sub)}", flush=True)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[label] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else f"n{sys.argv[1]}_s{sys.argv[2]}")
