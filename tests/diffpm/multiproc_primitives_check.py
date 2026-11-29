"""Multi-process gate of the 2026-11-18 host-overhead primitives, each against its host (previously used) version, run under srun with
LH_DIST=1 (slurm/gate_multiproc_primitives.sbatch):
  1. shard.SlabFrame / BlockFrame pre_dev / post_dev (device halo exchange) vs pre / post (host numpy)  -- exact
  2. shard.DistFFT(keep_gpu=True) rf / irf vs the host DistFFT                                             -- float32 roundoff
  3. hyppm/ic/coarse_dist.py over every GPU of the job vs the single-device operators (run by tests/diffpm/coarse_dist_check.py)
Every step prints before it starts, so a crash is located by the last line. -> results/gate_multiproc_primitives_<layout>.json"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "investigations"))
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402

P, R = DI.NPROC, DI.RANK
say = lambda *a: print(f"[mp r{R}/{P}]", *a, flush=True)
rec = dict(nproc=P, ndev=jax.device_count(), local=jax.local_device_count())
d0 = jax.local_devices()[0]
H = 9
ok = True

# ---- 1a. slab frame, 2 channels
shape = (16 * P, 40, 24)
say("1a slab pre/post: start")
fr = SH.SlabFrame(shape, R * 16, 16, H)
x = onp.random.default_rng(10 + R).standard_normal((2,) + fr.oshape).astype(onp.float32)
pre_h = fr.pre(x)
pre_d = onp.asarray(fr.pre_dev(jax.device_put(jnp.asarray(x), d0)))
xe = onp.random.default_rng(20 + R).standard_normal((2,) + fr.lshape).astype(onp.float32)
post_h = fr.post(xe)
post_d = onp.asarray(fr.post_dev(jax.device_put(jnp.asarray(xe), d0)))
e1 = float(abs(pre_h - pre_d).max()); e2 = float(abs(post_h - post_d).max())
rec["slab"] = dict(pre=e1, post=e2); ok &= e1 == 0.0 and e2 < 1e-5
say(f"1a slab pre/post: max diff {e1:.1e} / {e2:.1e}")

# ---- 1b. block frame over the most cubic grid of P processes (only when P > 1 and a grid exists)
grid = SH.block_grid((max(P, 2), 2, 2), P) if P > 1 else None
if grid is not None:
    say(f"1b block pre/post grid {grid}: start")
    bshape = tuple(24 * g for g in grid)
    coord = (R // (grid[1] * grid[2]), (R // grid[2]) % grid[1], R % grid[2])
    bf = SH.BlockFrame(bshape, grid, coord, 8)
    x = onp.random.default_rng(30 + R).standard_normal(bf.oshape).astype(onp.float32)
    xe = onp.random.default_rng(40 + R).standard_normal(bf.lshape).astype(onp.float32)
    e1 = float(abs(bf.pre(x) - onp.asarray(bf.pre_dev(jax.device_put(jnp.asarray(x), d0)))).max())
    e2 = float(abs(bf.post(xe) - onp.asarray(bf.post_dev(jax.device_put(jnp.asarray(xe), d0)))).max())
    rec["block"] = dict(grid=list(grid), pre=e1, post=e2); ok &= e1 == 0.0 and e2 < 1e-5
    say(f"1b block pre/post: max diff {e1:.1e} / {e2:.1e}")

# ---- 2. DistFFT on the device vs on the host
say("2 DistFFT keep_gpu: start")
fshape = (16 * P, 16 * P, 32)
Fh = SH.DistFFT(fshape, 16, keep_gpu=False)
Fd = SH.DistFFT(fshape, 16, keep_gpu=True)
x = onp.random.default_rng(50 + R).standard_normal((16,) + fshape[1:]).astype(onp.float32)
Xh, Xd = onp.asarray(Fh.rf(x)), Fd.rf(x)
on0 = Xd.devices() == {d0} if P > 1 else True
e1 = float(abs(Xh - onp.asarray(Xd)).max() / abs(Xh).max())
e2 = float(abs(onp.asarray(Fh.irf(Xh)) - onp.asarray(Fd.irf(Xd))).max())
rec["dist_fft"] = dict(rf=e1, irf=e2, output_on_gpu0=bool(on0)); ok &= e1 < 1e-5 and e2 < 1e-4 and on0
say(f"2 DistFFT keep_gpu: rf {e1:.1e}, irf {e2:.1e}, output on GPU 0 {on0}")
rec["pass_frames_fft"] = bool(ok)
if R == 0:
    (REPO / "results" / f"gate_multiproc_primitives_p{P}_d{jax.local_device_count()}.json").write_text(json.dumps(rec, indent=1))
say("frames + FFT", "PASS" if ok else "FAIL")
