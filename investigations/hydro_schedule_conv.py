"""Does the field likelihood converge with the gas schedule? (FLUID_RESULTS sec 20.13)

At ONE fixed theta (a recorded MAP), build the model with the Strang-pair schedule resolved at several Courant factors (and optionally
more BullFrog steps), evaluate U and the per-field chi^2 of hydro_theta_hmc's likelihood. Sec 20.12 found U moving by ~40 between the
MAP and envelope schedules at the same theta -- far more than the posterior's own scale -- so a posterior is only meaningful on a schedule
whose U has stopped changing.

usage: python hydro_schedule_conv.py SUITE LIK RECORD [CFL ...]    env HC_STEPS (comma list of BullFrog step counts, default 96)
-> results/gate_hydro_schedule_conv.json (key RECORD)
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
import hydro_theta_hmc as ht  # noqa: E402

OUT = os.path.join(ht.ROOT, "results", "gate_hydro_schedule_conv.json")


def main(suite, lik, rec_key, cfls, steps_list):
    r = json.load(open(ht.OUT))[rec_key]
    q = onp.asarray(r["q_map"], float)
    ht.log(f"[conv] {suite} {lik} at the MAP of {rec_key}: " + " ".join(f"{k}={v:.3g}" for k, v in ht.theta_phys(q).items()))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rows = res.get(rec_key, [])
    for steps in steps_list:
        for cfl in cfls:
            t0 = time.time()
            m, vg, info = ht.build(suite, lik, 256, steps, q, cfl)
            (U, (chi2, cour)), g = vg(jnp.asarray(q, jnp.float32))
            row = dict(steps=steps, cfl=cfl, pairs=int(sum(m.sched.n_sub)), max_pairs=int(max(m.sched.n_sub)), U=float(U),
                       chi2={k: float(v) for k, v in chi2.items()}, courant=float(cour), grad_norm=float(jnp.linalg.norm(g)),
                       t_s=time.time() - t0)
            rows.append(row)
            ht.log(f"[conv] steps {steps} cfl {cfl}: pairs {row['pairs']} (max {row['max_pairs']}), U {row['U']:.2f}, chi2 "
                   + " ".join(f"{k} {v:.1f}" for k, v in row["chi2"].items()) + f", courant {row['courant']:.2f}, |g| {row['grad_norm']:.1f}"
                   + f" ({row['t_s']:.0f} s)")
            res[rec_key] = rows
            json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
            del m, vg
            jax.clear_caches()


if __name__ == "__main__":
    a = sys.argv[1:]
    steps = [int(x) for x in os.environ.get("HC_STEPS", "96").split(",")]
    main(a[0], a[1], a[2], [float(x) for x in a[3:]] or [0.6, 0.45, 0.3, 0.2, 0.15], steps)
