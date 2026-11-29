"""A REAL 5 Gpc/h cube with our production mosaic, end to end (2026-11-14, user: "actually run timings on the 5 Gpc cube for ours and DISCO-DJ,
see how much our mosaic helps us").

LH_NCH = LH_NZ = 5 tiles of C = 512 (dx 1.953 Mpc/h: 2560^3 particles, 5 Gpc/h), B = 16 (production default), the full production model
(FFT-free ICs + convf N-body, 8 BullFrog steps from 2LPT at a = 0.1, Hermite crossing, HEFT potential-FoG painting), observer at the cube centre
(full-sky lightcone to R = 2.5 Gpc/h at the faces, 4.3 Gpc/h at the corners). Multi-node: one rank per x-column of tiles (LH_DIST=1, P = 5,
shard.SlabFrame exactly as lightcone_map_sharded.main builds it). LH_LC_STOP=1 (production) or 0 (every tile runs all 8 steps = the cost of a
z = 0 snapshot cube at the same model). Two passes of forward + gradient (pass 0 includes compilation); per-rank wall, then the max over ranks.
    srun ... python bench_5gpc_mosaic.py TAG     -> results/bench_5gpc_mosaic_<TAG>.json

2026-11-14 (user: "build out the multi-host harness"): LH_FRAME=block shards the mosaic in 3-D (shard.BlockFrame, one process per GPU:
srun --ntasks-per-node=4 --gpus-per-task=1 with LH_LOCAL_GPUS=1 LH_NDEV=1), process grid LH_PGRID="px,py,pz" or the most cubic one that
divides the chunk grid (shard.block_grid). LH_FRAME=slab (default) = the old whole-x-column SlabFrame. BENCH_GATE=1: the noise and the
cotangent are drawn GLOBALLY (seeded) and each rank takes its owned block, and every rank saves its owned galaxy / matter / gradient
blocks (OUTD/gate_<TAG>_r<rank>.npz) for `python bench_5gpc_mosaic.py --compare TAG_A TAG_B` (assembled global fields, rel rms / max)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ["LH_IC"] = "fftfree"
os.environ.setdefault("LH_RECOMPUTE", "1")
os.environ.setdefault("CH_GHOST", "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import prof as PF  # noqa: E402,F401  (jax.distributed if LH_DIST=1)
from hyppm.lightcone import dist as DI  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402
from hyppm.ic import fftfree_ic_chunked as FIC  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

if sys.argv[1] == "--compare":
    D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic")

    def assemble(tag):
        fs = sorted(D.glob(f"gate_{tag}_r*.npz"))
        z = [onp.load(f) for f in fs]
        shp = tuple(int(v) for v in z[0]["shape"])
        out = {}
        for k in ("g", "m", "ge"):
            lead = z[0][k].shape[:-3]
            A = onp.zeros(lead + shp)
            for zz in z:
                o, n = zz["origin"], zz[k].shape[-3:]
                A[(...,) + tuple(slice(int(o[a]), int(o[a]) + n[a]) for a in range(3))] = zz[k]
            out[k] = A
        return out, len(fs)
    a, na = assemble(sys.argv[2]); b, nb = assemble(sys.argv[3])
    rec = dict(a=sys.argv[2], b=sys.argv[3], nproc=(na, nb))
    for k in ("g", "m", "ge"):
        d = a[k] - b[k]
        rec[k] = dict(rel_rms=float(onp.sqrt((d ** 2).sum() / max((b[k] ** 2).sum(), 1e-300))), max_abs=float(abs(d).max()),
                      ref_rms=float(onp.sqrt((b[k] ** 2).mean())))
    print(json.dumps(rec, indent=1))
    (Path(__file__).resolve().parents[1] / "results" / f"gate_block_frame_{sys.argv[2]}_vs_{sys.argv[3]}.json").write_text(json.dumps(rec, indent=1))
    sys.exit()
TAG = sys.argv[1]
GATE = os.environ.get("BENCH_GATE", "0") == "1"
C, B = int(os.environ.get("BENCH_C", 512)), int(os.environ.get("BENCH_B", 16))
NPASS = int(os.environ.get("BENCH_NPASS", 2))
GRAD = os.environ.get("BENCH_GRAD", "1") == "1"
# BENCH_NOIC=1 (2026-11-26, weak-scaling benchmark vs the untiled codes, IC generation excluded for every code): the IC stage is computed
# once per pass OUTSIDE the timer (Mdl["ic_stage"]) and handed to forward(ic=); the gradient skips the IC adjoint (ic_adjoint=False)
NOIC = os.environ.get("BENCH_NOIC", "0") == "1"     # 0: forward only, no caches kept (the full 5^3 cube: 25 tiles' caches exceed a node's host RAM)
REPO = Path(__file__).resolve().parents[1]
OUTD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic"); OUTD.mkdir(parents=True, exist_ok=True)
P, rank = DI.NPROC, DI.RANK
t_start = time.time()
shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
H = FIC.e1_for(B, LH.M.GHOST) + FIC.HF
FRAME = os.environ.get("LH_FRAME", "slab")
if FRAME == "block":
    nch = (LH.NCH, LH.NCH, LH.NZA)
    grid = tuple(int(v) for v in os.environ["LH_PGRID"].split(",")) if os.environ.get("LH_PGRID") else SH.block_grid(nch, P)
    assert grid is not None and int(onp.prod(grid)) == P, (nch, P, grid)
    coord = (rank // (grid[1] * grid[2]), (rank // grid[2]) % grid[1], rank % grid[2])
    frame = SH.BlockFrame(shape, grid, coord, H)
else:
    assert LH.NCH % P == 0
    grid = (P, 1, 1)
    frame = SH.SlabFrame(shape, rank * (shape[0] // P), shape[0] // P, H)
OSH = frame.oshape
ORIG = (frame.x0, frame.y0, getattr(frame, "z0", 0))
Mdl = LH.build(C, B, 0, frame=frame)
Mdl["G"]["K"] = Mdl["G"]["kvb"] = None
jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])   # as lightcone_map_sharded.main: driver fields on the host
t_build = time.time() - t_start
rng = onp.random.default_rng(1000 + rank)
own = tuple(slice(o_, o_ + n_) for o_, n_ in zip(ORIG, OSH))
BN = os.environ.get("BENCH_BN", "0")                       # 2026-11-28 (DIFFPM_DESIGN.md 21.4): 1 = block-owned on-demand noise, every rank the same
if BN == "1":                                             # global provider (no owned slice: each rank's view is built by unfold); arr = the same
    from hyppm.ic.block_noise import BlockNoise           # noise as an owned ARRAY (the reference path)
    eps = BlockNoise(shape, block=int(os.environ.get("BN_BLOCK", 128)), seed=7, stream=0)
elif BN == "arr":
    from hyppm.ic.block_noise import BlockNoise
    eps = jnp.asarray(BlockNoise(shape, block=int(os.environ.get("BN_BLOCK", 128)), seed=7, stream=0).full()[own], LH.DT)
elif GATE:                                                # one global draw, every rank its owned block (frame-independent inputs)
    eps = jnp.asarray(onp.random.default_rng(7).standard_normal(shape, onp.float32)[own], LH.DT)
else:
    eps = jnp.asarray(rng.standard_normal(OSH, onp.float32), LH.DT)
print(f"[5gpc r{rank}/{P}] box {[s * LH.DX for s in shape]} Mpc/h, frame {FRAME} grid {grid}, owned {ORIG} + {OSH}, local {frame.lshape}, "
      f"chunks here {sum(frame.owns((i, j, k), C) for i in range(LH.NCH) for j in range(LH.NCH) for k in range(LH.NZA))}, tiles C {C} B {B}, NP {LH.NP}, stop {LH.LC_STOP}, "
      f"observer {onp.asarray(Mdl['obs']).round(0).tolist()}; build {t_build:.0f} s", flush=True)
rec = dict(frame=FRAME, grid=list(grid), owned=[list(ORIG), list(OSH)], grad=GRAD, obsz=LH.OBSZ, nz=LH.NZA, tag=TAG, rank=rank, nproc=P, C=C, B=B, NP=LH.NP, stop=bool(LH.LC_STOP), crossing=LH.LC_CROSS, ndev=LH.NDEV,
           box=[s * LH.DX for s in shape], t_build=t_build, passes=[], gpu=jax.devices()[0].device_kind)
for p in range(NPASS):
    if P > 1:
        DI.allreduce_scalar(0.0)                          # line the ranks up before each timed pass
    ic_ = None
    if NOIC:
        ic_ = Mdl["ic_stage"](eps)
        jax.block_until_ready(jax.tree_util.tree_leaves(ic_[1]) if isinstance(ic_[1], dict) else ic_)
        if P > 1:
            DI.allreduce_scalar(0.0)
    t0 = time.time()
    _o = Mdl["forward"](eps, keep=GRAD, ic=ic_) if NOIC else Mdl["forward"](eps, keep=GRAD)
    g, m, cache = _o[0], _o[1], (_o[2] if GRAD else None)
    del _o
    jax.block_until_ready(g)
    t1 = time.time()
    print(f"[5gpc r{rank}] pass {p}: forward {t1 - t0:.1f} s", flush=True)
    if PF.ON and rank in (0, P // 2) and p == NPASS - 1:
        PF.report(log=lambda *a: print(f"[r{rank}]", *a, flush=True), title=f"forward pass {p}")
    PF.clear()
    ge = None
    if GRAD:
        if p == 0:
            if GATE:
                gsh = onp.shape(g)[:-3] + shape
                ct = jnp.asarray(onp.random.default_rng(8).standard_normal(gsh, onp.float32)[(...,) + own] * 1e-3, LH.DT)
            else:
                ct = jnp.asarray(rng.standard_normal(onp.shape(g), onp.float32) * 1e-3, LH.DT)
        ge = Mdl["grad_through"](eps, ct, cache, ic_adjoint=False) if NOIC else Mdl["grad_through"](eps, ct, cache)
        jax.block_until_ready(jax.tree_util.tree_leaves(ge))
        if NOIC:
            ge = jnp.zeros(OSH, LH.DT)                    # the IC-free gradient returns window cotangents: not a field to save
    t2 = time.time()
    if GRAD and PF.ON and rank in (0, P // 2) and p == NPASS - 1:
        PF.report(log=lambda *a: print(f"[r{rank}]", *a, flush=True), title=f"gradient pass {p}")
    PF.clear()
    del cache
    gh = onp.asarray(g, onp.float64)
    del ic_
    rec["passes"].append(dict(noic=NOIC, t_forward=t1 - t0, t_gradient=(t2 - t1) if GRAD else None, galaxy_std=float(gh.std()),
                              grad_std=float(onp.asarray(ge).std()) if GRAD else None,
                              finite=bool(onp.isfinite(gh).all() and (not GRAD or onp.isfinite(onp.asarray(ge)).all()))))
    print(f"[5gpc r{rank}] pass {p}: forward {t1 - t0:.1f} s, gradient {(t2 - t1) if GRAD else float('nan'):.1f} s; galaxy std {gh.std():.4f}, finite {rec['passes'][-1]['finite']}",
          flush=True)
    mh = onp.asarray(m, onp.float64)
    sm = mh.std()
    rec["passes"][-1]["matter"] = dict(std=float(sm), skew=float(((mh - mh.mean()) ** 3).mean() / max(sm, 1e-30) ** 3), max=float(mh.max()))
    print(f"[5gpc r{rank}] matter field (lightcone): {rec['passes'][-1]['matter']}", flush=True)
    if GATE and p == NPASS - 1:
        onp.savez(OUTD / f"gate_{TAG}_r{rank}.npz", g=onp.asarray(g, onp.float64), m=onp.asarray(m, onp.float64),
                  ge=onp.asarray(ge, onp.float64) if GRAD else onp.zeros(OSH), origin=onp.asarray(ORIG), shape=onp.asarray(shape))
    del gh, mh
    rec["t_total"] = time.time() - t_start
    (OUTD / f"{TAG}_r{rank}.json").write_text(json.dumps(rec, indent=1))      # after every pass (a debug-queue limit keeps pass 0)
if rank == 0:
    print(f"[5gpc] rank 0 done in {rec['t_total']:.0f} s", flush=True)
