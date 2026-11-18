"""Tile / warp sweep of the fused stencil kernel at L = 560 (C = 512 + 24), w = 3 and 4 (2026-11-02). Values are identical by
construction (same arithmetic per pair; summation order within a program unchanged); only the time moves.
    cd investigations && python pp_pallas_block_sweep.py -> results/pp_pallas_block_sweep.json
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp

from hyppm.gravity import pp as PPM
from hyppm.gravity import pp_pallas as PPK

REPO = Path(__file__).resolve().parents[1]
DX = 1000.0 / 512
r_ext, dF_ext, r_cut, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx1.9531.json", 0.6, r_cut=2.0 * DX)
L = 560
x = jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(L, dtype=onp.float32) * DX] * 3, indexing="ij"), -1)) \
    + jax.random.normal(jax.random.PRNGKey(0), (L, L, L, 3), jnp.float32) * 1.5
w = jax.random.uniform(jax.random.PRNGKey(1), (L, L, L), jnp.float32)
rec = {}
for W in (3, 4):
    OFFS = PPM.offsets_for_width(W)
    for blk in ((4, 8, 32), (8, 8, 32), (4, 16, 32), (2, 8, 64), (4, 8, 64), (8, 8, 16), (2, 16, 32)):
        for nw in (4, 8):
            F = PPK.make_stencil(OFFS, r_ext, dF_ext, r_cut, block=blk)
            # patch the warp count through the module constant used at call time
            PPK_call = jax.jit(F)
            try:
                import hyppm.gravity.pp_pallas as mod
                mod._NUM_WARPS = nw
                o = PPK_call(x, w); jax.block_until_ready(o)
                ts = []
                for _ in range(3):
                    t0 = time.time(); o = PPK_call(x, w); jax.block_until_ready(o); ts.append(time.time() - t0)
                rec[f"w{W}_b{blk}_nw{nw}"] = min(ts)
                print(f"W={W} block={blk} warps={nw}: {min(ts):.3f} s", flush=True)
            except Exception as e:                              # noqa: BLE001
                rec[f"w{W}_b{blk}_nw{nw}"] = None
                print(f"W={W} block={blk} warps={nw}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
# the best tile on the model's own z = 0 state with the halo window (dense and sparse), w = 3 and 4, forward and VJP
best = min((v, k) for k, v in rec.items() if v is not None and k.startswith("w3_"))
print("best w3 setting:", best, flush=True)
import os
ST = Path(os.environ.get("PP_STATE", "/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/state_fid512_base.npy"))
if ST.exists():
    st = onp.load(ST, mmap_mode="r"); xg = onp.asarray(st[..., :3], onp.float32); Lp = xg.shape[0]
    xg = xg - onp.floor(xg.reshape(-1, 3).min(0)); box = int(onp.ceil(xg.max() / DX)) * DX; Lm = int(round(box / DX))
    from hyppm.lightcone import chunk_hmc_mosaic as M
    xx = jnp.asarray(onp.clip(xg.reshape(-1, 3), 0, box - 1e-3))
    cnt = M.scatter_multi_scan(xx, jnp.ones((xx.shape[0], 1), jnp.float32), Lm, box, 2 ** 21, 2)[0].reshape((Lm,) * 3)
    dens = M.gather_multi(cnt[None], xx, Lm, box, 2 ** 21, 2)[:, 0] * (Lm ** 3 / xx.shape[0]) - 1.0
    w = PPM.density_window(dens, 3.0, 10.0).reshape(Lp, Lp, Lp); xg = xx.reshape(Lp, Lp, Lp, 3)
    import re
    blk = tuple(int(v) for v in re.search(r"b\((\d+), (\d+), (\d+)\)", best[1]).groups()); nw = int(best[1].split("nw")[1])
    import hyppm.gravity.pp_pallas as mod
    mod._NUM_WARPS = nw
    rec["state"] = dict(L=Lp, active_frac=float((w > 0).mean()), block=blk, warps=nw)
    for W in (3, 4):
        OFFS = PPM.offsets_for_width(W)
        for name, sp in (("dense", False), ("sparse", True)):
            F = jax.jit(PPK.make_stencil(OFFS, r_ext, dF_ext, r_cut, block=blk, sparse=sp))
            o = F(xg, w); jax.block_until_ready(o); ts = []
            for _ in range(3):
                t0 = time.time(); o = F(xg, w); jax.block_until_ready(o); ts.append(time.time() - t0)
            rec["state"][f"w{W}_{name}_forward"] = min(ts)
            print(f"state L={Lp} (active {rec['state']['active_frac']:.2f}): w={W} {name} forward {min(ts):.3f} s", flush=True)
        Fv = jax.jit(lambda a, b_, c: jax.vjp(PPK.make_stencil(OFFS, r_ext, dF_ext, r_cut, block=blk), a, b_)[1](c))
        gg = jax.random.normal(jax.random.PRNGKey(2), xg.shape, jnp.float32) * 1e-3
        o = Fv(xg, w, gg); jax.block_until_ready(o); t0 = time.time(); o = Fv(xg, w, gg); jax.block_until_ready(o)
        rec["state"][f"w{W}_vjp"] = time.time() - t0
        print(f"  w={W} VJP {rec['state'][f'w{W}_vjp']:.3f} s", flush=True)
json.dump(rec, open(REPO / "results" / "pp_pallas_block_sweep.json", "w"), indent=1)
