"""Lean pmwd timing reference for the SUMMARY.md sec-14 speed comparison.

Times pmwd's own stages separately at the 1 Gpc/h / 512^3-particle configuration, so its
`nbody` stage can be compared like-for-like against `run_no_split`'s own `t_dyn` (which likewise
excludes IC construction). Strips the particle save and P(k) from `run_pmwd_1gpc.py` -- timing
only.

Note, and it is itself a finding: pmwd's `Configuration.__post_init__` REFUSES a mesh coarser
than the particle grid (`if any(sm < sp ...)`, configuration.py:157), so there is no pmwd
equivalent of our `res_pm=320` at 512^3 particles. pmwd's design assumes an oversampled force
mesh; this architecture treats mesh and particle resolution as independent knobs.

Usage: python3 pmwd_timing_compare.py [--mesh-ratio R | --mesh N] [--nsteps N]
"""
import os
import sys
import json
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
sys.path.insert(0, "/global/homes/c/cjacobus/pmwd")

import jax
from pmwd import (Configuration, Planck18, boltzmann, white_noise, linear_modes, lpt, nbody)

BOX_MPC_H = 1000.0
N_SIDE = 512
PTCL_SPACING = BOX_MPC_H / N_SIDE
SEED = 42

argv = sys.argv[1:]
mesh = 2
if "--mesh-ratio" in argv:
    mesh = float(argv[argv.index("--mesh-ratio") + 1])
if "--mesh" in argv:
    n = int(argv[argv.index("--mesh") + 1])
    mesh = (n, n, n)
kw = {}
if "--nsteps" in argv:
    nsteps = int(argv[argv.index("--nsteps") + 1])
    kw["a_nbody_maxstep"] = (1.0 - 1 / 64) / nsteps

conf = Configuration(ptcl_spacing=PTCL_SPACING, ptcl_grid_shape=(N_SIDE,) * 3,
                     mesh_shape=mesh, lpt_order=2, **kw)
print(f"pmwd: box={BOX_MPC_H} Mpc/h, particles={conf.ptcl_num:,}, mesh={conf.mesh_shape}, "
      f"a: {conf.a_start:.5f} -> {conf.a_stop}, nbody steps={conf.a_nbody_num}", flush=True)
print(f"JAX {jax.__version__}, devices={jax.devices()}", flush=True)

metrics = {"box": BOX_MPC_H, "n_side": N_SIDE, "mesh_shape": list(conf.mesh_shape),
           "a_start": float(conf.a_start), "a_stop": float(conf.a_stop),
           "nbody_steps": int(conf.a_nbody_num)}
t = time.perf_counter()
cosmo = jax.block_until_ready(boltzmann(Planck18(conf), conf))
metrics["t_boltzmann_s"] = time.perf_counter() - t

t = time.perf_counter()
modes = jax.block_until_ready(linear_modes(white_noise(SEED, conf), cosmo, conf))
metrics["t_linear_modes_s"] = time.perf_counter() - t

t = time.perf_counter()
ptcl, obsvbl = jax.block_until_ready(lpt(modes, cosmo, conf))
metrics["t_lpt_s"] = time.perf_counter() - t

t = time.perf_counter()
ptcl, obsvbl = jax.block_until_ready(nbody(ptcl, obsvbl, cosmo, conf))
metrics["t_nbody_s"] = time.perf_counter() - t

metrics["t_total_s"] = sum(v for k, v in metrics.items() if k.startswith("t_"))
for k, v in metrics.items():
    if k.startswith("t_"):
        print(f"  {k:22s} {v:8.2f} s", flush=True)
tag = "x".join(str(s) for s in conf.mesh_shape) + f"_n{conf.a_nbody_num}"
out = f"/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed/pmwd_timing_{tag}.json"
with open(out, "w") as f:
    json.dump(metrics, f, indent=1)
print(f"saved {out}", flush=True)
print("DONE", flush=True)
