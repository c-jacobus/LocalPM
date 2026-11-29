"""What a DISCO-DJ LIGHTCONE costs (2026-11-18, user: "what are our most and least favorable configs over theirs for lightcones"). DISCO-DJ has
no lightcone builder: the nearest is run_nbody(..., collect_all=True), every step's particle positions, from which the crossings would be found
afterwards (ours finds them inside the step loop, Hermite in the step). Times the forward with all steps returned and the gradient of a sum over
ALL steps' positions (the cotangent a lightcone loss puts on every step), on the matched 512^3 box, 1x / NSTEP. Memory = BFC peak.
    python bench_discodj_allsteps.py NSTEP [TILE]   -> results/bench_discodj_allsteps_n<NSTEP>_t<TILE>.json"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path.home() / "DISCO-DJ" / "src"))
from discodj import DiscoDJ  # noqa: E402

NSTEP = int(sys.argv[1]); RES = int(sys.argv[2]) if len(sys.argv) > 2 else 512
REPO = Path(__file__).resolve().parents[1]
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
COSMO = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
dj = DiscoDJ(dim=3, res=RES, boxsize=RES * 1000.0 / 512, cosmo=COSMO).with_timetables().with_linear_ps().with_ics(seed=0)
fphi = dj._ics["fphi"]


def fwd(fp):
    d = dj
    d._ics = dict(d._ics, fphi=fp)
    d = d.with_lpt(n_order=2, exact_growth=True)
    out = d.run_nbody(a_ini=0.1, a_end=1.0, n_steps=NSTEP, time_var="D", stepper="bullfrog", method="pm", res_pm=RES, worder=2,
                      grad_kernel_order=4, deconvolve=False, nlpt_order_ics=2, exact_growth=True, collect_all=True)
    return out[0]                                              # positions at every step (collect_all: DISCO-DJ then turns its adjoint OFF)


peak = lambda: max(((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()), default=0) / 2 ** 30
rec = dict(code="DISCO-DJ collect_all (every step returned; its adjoint method is disabled by DISCO-DJ in this mode)", res=RES, nstep=NSTEP)
f = jax.jit(fwd)
X = jax.block_until_ready(f(fphi)); rec["out_shape"] = list(X.shape)
t = time.time(); X = jax.block_until_ready(f(fphi)); rec["t_forward"] = time.time() - t
rec["peak_fwd_gib"] = peak()
del X
g = jax.jit(lambda fp: jax.grad(lambda q: jnp.sum(fwd(q) * 1e-3))(fp))     # a loss on every step's positions
try:
    jax.block_until_ready(g(fphi))
    t = time.time(); jax.block_until_ready(g(fphi)); rec["t_grad"] = time.time() - t
except Exception as e:                                          # noqa: BLE001
    rec["t_grad"], rec["grad_error"] = None, f"{type(e).__name__}: {str(e)[:200]}"
rec["peak_gib"] = peak()
print(json.dumps(rec), flush=True)
(REPO / "results" / f"bench_discodj_allsteps_n{NSTEP}_t{RES}.json").write_text(json.dumps(rec, indent=1))
