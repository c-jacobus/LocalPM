"""JaxPM weak scaling on its OWN distributed mode (2026-11-26, user: "queue jobs to measure these times for all codes"; code-comp/codes_scaling_volume).
512^3 particles per GPU: N = 512 P^(1/3) per side in a (1000 P^(1/3) Mpc/h)^3 box, P = number of GPUs (1, 8, 64), one process per GPU
(jax.distributed), the mesh sharded as JaxPM's README does (NamedSharding over a 2-D pencil grid, jaxdecomp's distributed FFT and halo exchange).
JaxPM's own linear_field + 2LPT at a = 0.1 (timed separately: IC generation is excluded from the comparison), 64 LeapfrogMidpoint steps
(diffrax, as the 1 Gpc^3 record "JaxPM (64)"), 1x mesh. Warm times (pass 0 compiles). Gradient = d<ct, x_final>/d(linear field), JaxPM's autodiff.
    srun -n P --gpus-per-task=1 python weak_scaling_jaxpm.py   -> results/weak_scaling_jaxpm_P<P>.json
"""
import json
import os
import sys
import time
from pathlib import Path

import jax
if int(os.environ.get("SLURM_NTASKS", "1")) > 1:
    jax.distributed.initialize()
import jax.numpy as jnp
import numpy as onp
import jax_cosmo as jc
from jax.sharding import NamedSharding, PartitionSpec as PS
from diffrax import ConstantStepSize, LeapfrogMidpoint, ODETerm, SaveAt, diffeqsolve
import jaxpm.distributed as _JD


def _autoshmap(f, gpu_mesh, in_specs, out_specs, check_rep=False, auto=frozenset()):
    """JaxPM 0.1.6's autoshmap passes check_rep / auto POSITIONALLY to shard_map, which JAX 0.9 made keyword-only (check_vma): the same call
    with keywords (no arithmetic change). Installed before jaxpm.painting / kernels / pm import it."""
    if gpu_mesh is None or gpu_mesh.empty:
        return f
    return jax.shard_map(f, mesh=gpu_mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)


_JD.autoshmap = _autoshmap
from jaxpm.pm import linear_field, lpt, make_diffrax_ode

REPO = Path(__file__).resolve().parents[1]
P = jax.device_count()
rank = jax.process_index()
side = round(P ** (1 / 3))
assert side ** 3 == P, P
N = 512 * side
BOX = 1000.0 * side
NSTEP = int(os.environ.get("JW_NSTEP", 64))
A0, A1 = 0.1, 1.0
HALO = int(os.environ.get("JW_HALO", 32))
pd = {1: (1, 1), 8: (2, 4), 64: (8, 8)}.get(P, (1, P))
mesh = jax.make_mesh(pd, ("x", "y"))
sharding = NamedSharding(mesh, PS("x", "y"))
halo = HALO if P > 1 else 0
cosmo = jc.Planck15(Omega_c=0.3175 - 0.049, Omega_b=0.049, h=0.6711, n_s=0.9624, sigma8=0.834)
kt = jnp.logspace(-4, 1, 256)
pkt = jc.power.linear_matter_power(cosmo, kt)
pk_fn = lambda x: jnp.interp(x.reshape([-1]), kt, pkt).reshape(x.shape)
shape = (N, N, N)
log = lambda *a: print(f"[jaxpm-ws P{P} r{rank}]", *a, flush=True) if rank == 0 else None


@jax.jit
def ics(seed):
    lin = linear_field(shape, [BOX] * 3, pk_fn, seed=seed, sharding=sharding)
    dx, p, _ = lpt(cosmo, lin, a=A0, order=2, halo_size=halo, sharding=sharding)
    return lin, dx, p


term = ODETerm(make_diffrax_ode(shape, paint_absolute_pos=False, halo_size=halo, sharding=sharding))


def evolve(dx, p):
    sol = diffeqsolve(term, LeapfrogMidpoint(), t0=A0, t1=A1, dt0=(A1 - A0) / NSTEP, y0=jnp.stack([dx, p]), args=cosmo,
                      saveat=SaveAt(t1=True), stepsize_controller=ConstantStepSize(), max_steps=NSTEP + 2)
    return sol.ys[-1, 0]


fwd = jax.jit(evolve)


def full(lin, ct):
    dx, p, _ = lpt(cosmo, lin, a=A0, order=2, halo_size=halo, sharding=sharding)
    return jnp.sum(evolve(dx, p) * ct)


grad = jax.jit(jax.grad(full))
rec = dict(code="JaxPM 0.1.6 (jaxdecomp distributed FFT)", P=P, N=N, box=BOX, nstep=NSTEP, pdims=list(pd), halo=halo, passes=[],
           gpu=jax.devices()[0].device_kind, nproc=jax.process_count())
DO_GRAD = os.environ.get("JW_GRAD", "1") == "1"
for it in range(int(os.environ.get("JW_PASSES", 3))):
    t0 = time.time(); lin, dx, p = ics(jax.random.PRNGKey(0)); jax.block_until_ready(dx); t1 = time.time()
    xf = fwd(dx, p); jax.block_until_ready(xf); t2 = time.time()
    tg = None
    if DO_GRAD:
        ct = jnp.ones_like(xf) * 1e-3
        try:
            g = grad(lin, ct); jax.block_until_ready(g); tg = time.time() - t2
        except Exception as e:                                    # an OOM of the gradient must not lose the forward timing
            log(f"gradient failed: {type(e).__name__}: {str(e)[:200]}"); DO_GRAD = False
    disp = float(jnp.sqrt(jnp.mean(jnp.sum(xf ** 2, -1)))) * BOX / N
    rec["passes"].append(dict(t_ic=t1 - t0, t_forward=t2 - t1, t_gradient=tg, rms_disp_mpc=disp))
    log(f"pass {it}: ICs {t1 - t0:.2f} s, forward (64-step evolution) {t2 - t1:.2f} s, gradient {tg}, rms displacement {disp:.2f} Mpc/h "
        f"(ABSOLUTE check: ~10 Mpc/h at z = 0 for this cosmology)")
    if rank == 0:
        (REPO / "results" / f"weak_scaling_jaxpm_P{P}.json").write_text(json.dumps(rec, indent=1))
