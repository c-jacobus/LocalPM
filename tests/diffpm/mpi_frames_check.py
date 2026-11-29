"""Gate of LH_TRANSPORT=mpi under the existing frames (DIFFPM_DESIGN.md section 14 step 4a). Unlike multiproc_primitives_check.py (device
path vs host path, both on the same transport), every check here is against the KNOWN answer:
  1. Slab / Block frame `pre` and `pre_dev`: a global field that is a function of the global index; each rank's extended block must equal
     the periodic global field on its extended box                                                                   -- exact
  2. `post` / `post_dev`: the adjoint identity  sum_ranks <pre(x), y> = sum_ranks <x, post(y)>                        -- 1e-6 (float32)
  3. dist.allreduce of a rank-dependent array against the closed-form sum                                             -- exact
    LH_DIST=1 LH_TRANSPORT=mpi srun -n 8 --gpus-per-task=1 --gpu-bind=per_task:1 python tests/diffpm/mpi_frames_check.py
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402

P, R = DI.NPROC, DI.RANK
say = lambda *a: print(f"[mpif r{R}/{P}]", *a, flush=True)
d0 = jax.local_devices()[0]
ok = True
rec = dict(nproc=P, transport=DI.TRANSPORT, mpi=bool(DI.MPI_ON), local_devices=jax.local_device_count())


def gfield(shape, lo, n):
    """the periodic global field (2 channels) on the box [lo, lo + n): an integer hash of the global index, exact in float32."""
    ix = [(lo[a] + onp.arange(n[a])) % shape[a] for a in range(3)]
    g = (ix[0][:, None, None] * 7919 + ix[1][None, :, None] * 104729 + ix[2][None, None, :] * 1299709) % 65521
    return onp.stack([g, (g * 31 + 17) % 65521]).astype(onp.float32)


def check(name, fr, shape, own_lo, own_n, ext_lo, ext_n):
    global ok
    x = gfield(shape, own_lo, own_n)
    want = gfield(shape, ext_lo, ext_n)
    e_h = float(abs(fr.pre(x) - want).max())
    e_d = float(abs(onp.asarray(fr.pre_dev(jax.device_put(jnp.asarray(x), d0))) - want).max())
    rng = onp.random.default_rng(100 + R)
    xr = rng.standard_normal(x.shape).astype(onp.float32)
    y = rng.standard_normal(want.shape).astype(onp.float32)
    lhs = DI.allreduce_scalar(float(onp.vdot(fr.pre(xr).astype(onp.float64), y)))
    rhs_h = DI.allreduce_scalar(float(onp.vdot(xr.astype(onp.float64), fr.post(y))))
    rhs_d = DI.allreduce_scalar(float(onp.vdot(xr.astype(onp.float64), onp.asarray(fr.post_dev(jax.device_put(jnp.asarray(y), d0))))))
    a_h, a_d = abs(lhs - rhs_h) / abs(lhs), abs(lhs - rhs_d) / abs(lhs)
    rec[name] = dict(pre_host=e_h, pre_dev=e_d, adjoint_host=a_h, adjoint_dev=a_d)
    ok &= e_h == 0.0 and e_d == 0.0 and a_h < 1e-6 and a_d < 1e-6
    say(f"{name}: pre vs the global field host {e_h:.1e} / device {e_d:.1e}; adjoint identity host {a_h:.1e} / device {a_d:.1e}")


H = 9
shape = (16 * P, 40, 24)
check("slab", SH.SlabFrame(shape, R * 16, 16, H), shape, (R * 16, 0, 0), (16, 40, 24), (R * 16 - H, 0, 0), (16 + 2 * H, 40, 24))
grid = SH.block_grid((max(P, 2), 2, 2), P) if P > 1 else None
if grid is not None:
    bshape = tuple(24 * g for g in grid)
    coord = (R // (grid[1] * grid[2]), (R // grid[2]) % grid[1], R % grid[2])
    bf = SH.BlockFrame(bshape, grid, coord, 8)
    lo = tuple(c * 24 for c in coord)
    elo = tuple(l - (8 if e else 0) for l, e in zip(lo, bf.ext))
    check(f"block{grid}", bf, bshape, lo, bf.oshape, elo, bf.lshape)
v = onp.arange(1000, dtype=onp.float64) * (R + 1)
s = DI.allreduce(v)
e = float(abs(s - onp.arange(1000) * (P * (P + 1) / 2)).max())
rec["allreduce"] = e
ok &= e == 0.0
say(f"allreduce vs the closed form {e:.1e}")
rec["passed"] = bool(DI.allreduce_scalar(0.0 if ok else 1.0) == 0.0)
if R == 0:
    (REPO / "results" / f"gate_mpi_frames_p{P}_{DI.TRANSPORT}.json").write_text(json.dumps(rec, indent=1))
say("PASS" if ok else "FAIL")
