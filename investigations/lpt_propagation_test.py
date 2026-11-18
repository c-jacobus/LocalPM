"""How far does NONLINEAR information propagate in the PM? (2026-10-15: LPT as the baseline for a propagation bound.)

The exact gradient of a small target's output -- the galaxy field summed over a TARGET cube (default 32 cells = 62.5 Mpc/h)
at the box centre -- with respect to the IC noise everywhere: d L / d eps(x). In linear theory (and to leading order in
LPT) this is the target smoothed by the sqrt(P) kernel (the noise -> delta_L map is symmetric), so its spatial reach is
the linear kernel's. The excess reach of the full gradient over that linear reference is how far the N-body (and the
tracer) actually carries information beyond LPT -- a measured lower bound on the chunk buffer, independent of the
buffer sweep. Model: the production mosaic as ONE periodic C = 512 chunk (no chunk boundaries), HEFT, CIC, LH_LR=global.
Profiles: fraction of the gradient's squared norm beyond Chebyshev distance d from the target, full vs linear.
    LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_IC=fftfree python lpt_propagation_test.py
        -> results/lpt_propagation_test.json
"""
import json
import os
from pathlib import Path

import numpy as onp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C = int(os.environ.get("GATE_C", 512))
T = int(os.environ.get("TARGET_CELLS", 32))
Mdl = LH.build(C, 32)
shape = Mdl["shape"]
DX = LH.DX
n0 = shape[0]
lo = n0 // 2 - T // 2
mask = onp.zeros(shape, onp.float32)
mask[lo:lo + T, lo:lo + T, lo:lo + T] = 1.0
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
g, m, cache = Mdl["forward"](eps, keep=True)
ge = onp.asarray(Mdl["grad_through"](eps, jnp.asarray(mask), cache), onp.float64)
del cache
# linear reference: the target through the sqrt(P) kernel (TEST ONLY spectral)
k = [2 * onp.pi * onp.fft.fftfreq(n, DX) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], DX)]
K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
pk = LH.M.gf.load_pk()
lin = onp.fft.irfftn(onp.fft.rfftn(mask) * onp.where(K > 0, onp.sqrt(pk(onp.where(K > 0, K, 1.0))), 0.0), s=shape)
# Chebyshev distance (cells) from the target cube
ax = onp.arange(n0)
dax = onp.maximum(onp.maximum(lo - ax, ax - (lo + T - 1)), 0)
dist = onp.maximum(onp.maximum(dax[:, None, None], dax[None, :, None]), dax[None, None, :])
rows = []
tot_f, tot_l = (ge ** 2).sum(), (lin ** 2).sum()
for d in (0, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128):
    s = dist > d
    rows.append(dict(d_cells=d, d_mpc=d * DX, frac_full=float((ge ** 2)[s].sum() / tot_f), frac_linear=float((lin ** 2)[s].sum() / tot_l)))
    print(f"beyond {d:3d} cells ({d * DX:6.1f} Mpc/h): full gradient {rows[-1]['frac_full']:.3e} | linear kernel {rows[-1]['frac_linear']:.3e}", flush=True)
rec = dict(C=C, target_cells=T, rows=rows)
(Path(__file__).resolve().parents[1] / "results" / "lpt_propagation_test.json").write_text(json.dumps(rec, indent=1))
