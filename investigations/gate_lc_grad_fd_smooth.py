"""Directional-derivative check of the mosaic gradient along SMOOTH large-scale directions, where the long range carries
the response (2026-10-15, for LH_LR=lptbc; run once per LH_LR for the control). The forward is deterministic to ~1e-8 rel,
so float32 central differences resolve ~1e-4 here (the white-noise check, gate_lc_grad_fd.py, sat at a few % floor).
L = <ct, g(eps)>, ct and v Gaussian-smoothed (R_S Mpc/h) random fields; FD at several h vs <grad L, v>.
    LH_LR=lptbc python gate_lc_grad_fd_smooth.py -> results/gate_lc_grad_fd_smooth_{LH_LR}.json
"""
import json
import os
from pathlib import Path

import numpy as onp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C = int(os.environ.get("GATE_C", 256))
R_S = float(os.environ.get("R_S", 30.0))
B = int(os.environ.get("GATE_B", 32))                 # 2026-10-22: the production buffer of the layout under test
Mdl = LH.build(C, B)
shape = Mdl["shape"]
DX = LH.DX


def smooth(seed, natural=False):
    x = onp.random.default_rng(seed).standard_normal(shape)
    k = [2 * onp.pi * onp.fft.fftfreq(n, DX) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], DX)]
    K2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
    y = onp.fft.irfftn(onp.fft.rfftn(x) * onp.exp(-0.5 * K2 * R_S ** 2), s=shape)
    # natural=True: the smoothed white noise AS IS -- the amplitude such modes actually have in eps (unit rms per cell
    # would be ~300x that at R_S = 30 Mpc/h: a hugely nonlinear kick; the first version of this check did that)
    return (y if natural else y / onp.sqrt((y ** 2).sum())).astype(onp.float32)


eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jnp.asarray((smooth(1) * onp.sqrt(onp.prod(shape)) * 1e-3).astype(onp.float32))     # float32: a numpy float64 scalar promotes
L = lambda e: float(jnp.sum(Mdl["forward"](e)[0].astype(jnp.float64) * ct))
g, m, cache = Mdl["forward"](eps, keep=True)
ge = onp.asarray(Mdl["grad_through"](eps, ct, cache), onp.float64)
del cache
rows = []
for j in range(2):
    v = smooth(10 + j, natural=True)                                                   # a natural-amplitude large-scale perturbation
    an = float((ge * v).sum())
    vj = jnp.asarray(v, LH.DT)
    for h in (1.0, 0.3, 0.1):
        fd = (L(eps + h * vj) - L(eps - h * vj)) / (2 * h)
        rows.append(dict(dir=j, h=h, analytic=an, fd=fd, rel=abs(fd - an) / abs(an)))
        print(f"dir {j} h {h:.0e}: analytic {an:+.8e} fd {fd:+.8e} rel {rows[-1]['rel']:.2e}", flush=True)
best = [min(r["rel"] for r in rows if r["dir"] == j) for j in range(2)]
rec = dict(lr=LH.LR_MODE, force=LH.FORCE, C=C, R_S=R_S, rows=rows, best_rel_per_dir=best)
rec.update(C=C, B=B, NCH=LH.NCH, NZ=LH.NZA, ghost=LH.M.GHOST)
SUF = ("" if (C == 256 and B == 32 and LH.NCH == 2 and LH.NZA == 2) else f"_C{C}B{B}_{LH.NCH}x{LH.NCH}x{LH.NZA}") \
    + (f"_G{LH.M.GHOST}" if LH.M.GHOST else "")   # the 2026-10-15 record keeps its name; the open tile (CH_GHOST) is suffixed
SUF += "_convf" if LH.FORCE == "convf" else ""     # 2026-10-23: the convolution-shaped force (LH_FORCE=convf)
SUF += (f"_mf{LH.MF}" if LH.MF != 1 else "") + ("_pyr" if LH.FORCE == "pyr" else "")   # 2026-11-04: the 2x mesh / the pyramid force
SUF += "_srpallas" if os.environ.get("HYPPM_SR_PALLAS") == "1" else ""   # 2026-10-24: the hand-written short-range kernels
SUF += "_icpallas" if os.environ.get("SEPCONV_PALLAS") == "1" else ""   # 2026-10-24: the hand-written IC synthesis passes
SUF += f"_cross{LH.LC_CROSS}" if LH.LC_CROSS != "linear" else ""   # 2026-11-10: the lightcone crossing rule (LH_LC_CROSS)
SUF += f"_obsz{os.environ['LH_OBSZ']}" if os.environ.get("LH_OBSZ") else ""   # 2026-11-10: an off-box observer (exercises the chunk-wise stop)
SUF += f"_pp{os.environ['LH_PP']}_np{LH.NP}" if os.environ.get("LH_PP") else ""   # 2026-11-21: the P3M option (LH_PP), with its step count
SUF += os.environ.get("GATE_SUF", "")                    # 2026-11-26: a free tag (e.g. LH_LP_COARSE arms)
(Path(__file__).resolve().parents[1] / "results" / f"gate_lc_grad_fd_smooth_{LH.LR_MODE}{SUF}.json").write_text(json.dumps(rec, indent=1))
print("LR", LH.LR_MODE, "best rel per direction", ["%.1e" % b for b in best], flush=True)
