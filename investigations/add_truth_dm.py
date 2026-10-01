"""Add the true lightcone-matter panel (six_truth_dm) to a sharded MAP run's movie frames (runs made before the
driver saved it). One rank; recomputes the block-keyed truth noise exactly as lightcone_map_sharded.main.
    python add_truth_dm.py C B TAG   (env as the run: LH_NCH, LH_NZ, LH_NP, ...)"""
import os
import sys

import numpy as onp

os.environ["LH_IC"] = "fftfree"
os.environ.setdefault("LH_RECOMPUTE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402
from hyppm.ic import fftfree_ic_chunked as FIC  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
DT = LH.DT
shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
frame = SH.SlabFrame(shape, 0, shape[0], FIC.E1 + FIC.HF)
Mdl = LH.build(C, B, 0, frame=frame)
jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
base = jax.random.PRNGKey(0)                                   # the truth: seed 0, block-keyed per chunk core
eps = onp.empty(shape, onp.float32)
for cx in range(shape[0] // C):
    for cy in range(shape[1] // C):
        for cz in range(shape[2] // C):
            k_ = jax.random.fold_in(base, (cx * 4096 + cy) * 64 + cz)
            eps[cx * C:(cx + 1) * C, cy * C:(cy + 1) * C, cz * C:(cz + 1) * C] = onp.asarray(jax.random.normal(k_, (C, C, C), DT))
g, m = Mdl["forward"](jnp.asarray(eps))
m = onp.asarray(m)
iz = shape[2] // 2
dm = m[:, :, iz - 2:iz + 3].mean(-1).reshape(shape[0] // 2, 2, shape[1] // 2, 2).mean((1, 3)).astype(onp.float32)
mdir = LH.M.RUNS / f"ms_msl_movie_{tag}"
z = dict(onp.load(mdir / "frames.npz"))
z["six_truth_dm"] = dm
onp.savez_compressed(mdir / "frames.tmp.npz", **z)
os.replace(mdir / "frames.tmp.npz", mdir / "frames.npz")
print("added six_truth_dm", dm.shape, float(dm.mean()), float(dm.std()))
