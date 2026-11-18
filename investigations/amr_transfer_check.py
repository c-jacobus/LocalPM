"""Corrected 1x vs 2x short-range force transfer (2026-11-10): the first check (amr_sym_background_check.py) sampled the fine mesh at index 2i, a
quarter coarse cell off coarse cell i -- its ratios were cos(k h / 4), an artifact. Here each mesh's force on a plane wave cos(k x) is projected onto
sin(k x) at that mesh's OWN cell centres over the same physical interior interval; the ratio is the true transfer ratio SR_2 / SR_1.
    JAX_PLATFORMS=cpu python amr_transfer_check.py -> results/amr_transfer_check.json"""
import json
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
from hyppm.lightcone import chunk_hmc_mosaic as M

REPO = Path(__file__).resolve().parents[1]
DX, Lp = 1000.0 / 512, 128
SR = {}
for r in (1, 2, 4):
    sd, _ = M.sg.fit_kernel_potential(1.8 * r, DX / r)
    _, inf = M.sg.make_open_multilevel(sd, Lp * r, s_ratio_lo=2.5)
    SR[r] = (inf["potential"], inf["deriv"])
BOXL = Lp * DX
lo, hi = 40 * DX, (Lp - 40) * DX
rec = {}
for n in (1, 2, 4, 8, 12, 16, 24, 32, 48):
    kq = 2 * onp.pi * n / BOXL
    amp = {}
    for r in (1, 2, 4):
        x = (onp.arange(Lp * r) + 0.5) * DX / r
        f = jnp.asarray(onp.broadcast_to(onp.cos(kq * x)[:, None, None], (Lp * r,) * 3).copy(), jnp.float64)
        F = onp.asarray(jax.jit(lambda w: SR[r][1](SR[r][0](w), 0))(f), onp.float64)
        mid = Lp * r // 2
        sel = (x >= lo) & (x < hi)
        line = F[:, mid, mid][sel]
        amp[r] = float((line * onp.sin(kq * x[sel])).sum() / (onp.sin(kq * x[sel]) ** 2).sum())
    target = None
    rec[f"{kq:.3f}"] = dict(a1=amp[1], a2=amp[2], a4=amp[4], r21=amp[2] / amp[1], r41=amp[4] / amp[1])
    print(f"k {kq:.3f}: SR force amplitude 1x {amp[1]:+.5e}  2x/1x {amp[2] / amp[1]:.5f}  4x/1x {amp[4] / amp[1]:.5f}", flush=True)
(REPO / "results" / "amr_transfer_check.json").write_text(json.dumps(rec, indent=1))
