"""Gate of hyppm/ic/wavelet_params.py (DIFFPM_DESIGN.md section 14 step 2): the wavelet parameter layer on a sharded frame, float64.
Every rank's coefficient blocks are cut from ONE global coefficient set that is a function of the global lattice index, so
  1. to_eps on each rank == the periodic global synthesis restricted to the rank's owned block                    (<= 1e-12)
  2. the adjoint identity, summed over ranks: <to_eps(p), y> = <p, to_coef_grad(y)>                                 (<= 1e-12)
  3. a level passed as None (a coarser tier) == zero details
One process (the frame wraps onto itself) or several (LH_DIST=1, either transport):
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python tests/diffpm/wavelet_params_check.py
    LH_DIST=1 LH_TRANSPORT=mpi JAX_ENABLE_X64=1 srun -n 8 ... python tests/diffpm/wavelet_params_check.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402
from hyppm.ic import wavelet as wv, wavelet_params as WP  # noqa: E402

P, R = DI.NPROC, DI.RANK
L = 2
say = lambda *a: print(f"[wvp r{R}/{P}]", *a, flush=True)
ok = True
rec = dict(nproc=P, transport=DI.TRANSPORT, levels=L)


def gcoef(shape, lo, n, salt):
    """global coefficients as a function of the global lattice index: unit-variance pseudo-noise, float64."""
    ix = [(lo[a] + onp.arange(n[a])) % shape[a] for a in range(3)]
    h = (ix[0][:, None, None] * 73856093) ^ (ix[1][None, :, None] * 19349663) ^ (ix[2][None, None, :] * 83492791) ^ (salt * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177 % 4294967291
    return (h / 4294967291.0 - 0.5) * onp.sqrt(12.0)


def check(name, frame, shape, own_o, own_n):
    global ok
    wp = WP.WaveletParams(frame, L, dtype=jnp.float64)
    lev = lambda l: 2 ** l
    blk = lambda l, salt: gcoef(tuple(s // lev(l) for s in shape), tuple(o // lev(l) for o in own_o), tuple(n // lev(l) for n in own_n), salt)
    c = blk(L, 1)
    det = [onp.stack([blk(l, 10 * l + b) for b in range(7)]) for l in range(1, L + 1)]
    eps = wp.to_eps(c, det)
    # the reference: the same global coefficient set, synthesised periodically on the whole box (every rank computes it: small)
    full = lambda l, salt: gcoef(tuple(s // lev(l) for s in shape), (0, 0, 0), tuple(s // lev(l) for s in shape), salt)
    ref = onp.asarray(wv.synthesize(jnp.asarray(full(L, 1)), [jnp.asarray(onp.stack([full(l, 10 * l + b) for b in range(7)])) for l in range(1, L + 1)]))
    sl = tuple(slice(o, o + n) for o, n in zip(own_o, own_n))
    e1 = float(abs(eps - ref[sl]).max() / abs(ref).max())
    ref0 = onp.asarray(wv.synthesize(jnp.asarray(full(L, 1)), [None] + [jnp.asarray(onp.stack([full(l, 10 * l + b) for b in range(7)])) for l in range(2, L + 1)]))
    e3 = float(abs(wp.to_eps(c, [None] + det[1:]) - ref0[sl]).max() / abs(ref0).max())
    y = onp.random.default_rng(7 + R).standard_normal(eps.shape)
    gc, gd = wp.to_coef_grad(y)
    lhs = DI.allreduce_scalar(float(onp.vdot(eps, y)))
    rhs = DI.allreduce_scalar(float(onp.vdot(c, gc) + sum(onp.vdot(d, g) for d, g in zip(det, gd))))
    e2 = abs(lhs - rhs) / abs(lhs)
    rec[name] = dict(vs_global=e1, adjoint=e2, coarser_tier=e3)
    ok &= e1 < 1e-12 and e2 < 1e-12 and e3 < 1e-12
    say(f"{name}: to_eps vs the global synthesis {e1:.1e}; adjoint identity {e2:.1e}; a level dropped (coarser tier) {e3:.1e}")


n0 = 64
shape = (n0 * P, 40, 24)
check("slab", SH.SlabFrame(shape, R * n0, n0, 16), shape, (R * n0, 0, 0), (n0, 40, 24))
grid = SH.block_grid((max(P, 2), 2, 2), P) if P > 1 else (1, 1, 1)
if grid is not None:
    bshape = tuple(64 * g for g in grid)
    coord = (R // (grid[1] * grid[2]), (R // grid[2]) % grid[1], R % grid[2])
    bf = SH.BlockFrame(bshape, grid, coord, 16)
    check(f"block{grid}", bf, bshape, tuple(c_ * 64 for c_ in coord), bf.oshape)
rec["passed"] = bool(DI.allreduce_scalar(0.0 if ok else 1.0) == 0.0)
if R == 0:
    (REPO / "results" / f"gate_wavelet_params_p{P}_{DI.TRANSPORT}.json").write_text(json.dumps(rec, indent=1))
say("PASS" if ok else "FAIL")
