"""Where one lightcone chunk's forward and backward spend their time (2026-10-23, the convf default): the chunk's own pieces from
make_lc_chunk's raw dict, compiled, on ONE chunk with a real lightcone crossing state produced by its own dynamics (observer at
the chunk's centre: every particle crosses). Synthetic but physical-amplitude psi windows (FFT-free IC not needed for timing).
    LH_FORCE=convf CH_GHOST=8 LH_TRACER=heft PC_C=256 PC_B=24 python profile_lc_chunk_parts.py -> results/profile_lc_chunk_parts_C{C}_{force}.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("CH_GHOST", "8")
os.environ.setdefault("LH_TRACER", "heft")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(os.environ.get("PC_C", 256)), int(os.environ.get("PC_B", 24))
cosmo = LH.M.hc.build_cosmo()
Gl = LH.light_global(C, cosmo, 1, 1)
T = LH.LM.tables(cosmo, LH.M)
LC = LH.make_lc_chunk(C, B, cosmo, Gl["sched"], Gl["src"], T)
RW, R = LC["raw"], LC["CH"]["raw"]
L, Lp, nwin = LC["L"], LC["Lp"], LC["nwin"]
DT, DX = LH.DT, LH.DX
rng = onp.random.default_rng(0)
p1 = jnp.asarray(rng.standard_normal((Lp ** 3, 3)) * 3.0, DT)
p2 = jnp.asarray(rng.standard_normal((Lp ** 3, 3)) * 0.3, DT)
dL = jnp.asarray(rng.standard_normal((L,) * 3) * 0.5, DT)
FL = jnp.asarray(rng.standard_normal((LH.NP,) + (nwin,) * 3) * 10.0, DT)
q = jnp.asarray(LC["CH"]["q_host"])
own = jnp.asarray(LC["CH"]["own_host"])
obs = jnp.asarray([0.5 * L * DX] * 3, DT)
key = jax.random.PRNGKey(777)
fog = jnp.asarray(LH.HEFT_FOG, DT)
rec = dict(C=C, B=B, L=L, Lp=Lp, force=LH.FORCE, convf=bool(LC["convf"]), tracer=LH.TRACER_KIND)


def t(name, f, *a, n=3):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o)
    best = 1e9
    for _ in range(n):
        t0 = time.time(); o = jf(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
    rec[name] = best
    print(f"  {name:40s} {best:8.3f} s", flush=True)
    return o


print(f"C {C} + {B}: L {L}, Lp {Lp}; force {'convf' if LC['convf'] else 'split'}; tracer {LH.TRACER_KIND}", flush=True)
fwd = lambda *a: RW["chunk_fwd"](*a, fog)
out = t("chunk forward (whole)", fwd, p1, p2, dL, FL, q, own, obs, key)
t("  dynamics_lc", lambda a, b, c, d: RW["dynamics_lc"](a, b, c, d, obs), p1, p2, FL, q)
g, m, x, pi, xl, pl, Dl, tt, bb = out[:9]
p1i = R["psi_split"](p1)[0]
t("  paint (HEFT)", lambda xl, pl, Dl, dL, p: RW["paint_heft"](xl, pl, Dl, dL, p, own, obs, fog), xl, pl, Dl, dL, p1i)
FLb = out[10] if LC["convf"] else FL
gct = jnp.asarray(rng.standard_normal((L,) * 3), DT)
_, p1g = R["psi_split"](p1); _, p2g = R["psi_split"](p2)
gxl = jnp.asarray(rng.standard_normal(xl.shape), DT); gpl = jnp.asarray(rng.standard_normal(pl.shape), DT) * 0.1
gDl = jnp.zeros(Dl.shape, DT)
t("  back_lc (reverse N-body scan)", lambda x, pi, F, a, b, c: RW["back_lc"](x, pi, F, (a, b, c, xl, Dl, tt, bb), obs, p1g, p2g),
  x, pi, FLb, gxl, gpl, gDl)
t("chunk backward (whole)", lambda *a: RW["chunk_bwd"](*a, gct, q, own, obs, key, None, fog), p1, p2, dL, FLb, x, pi, xl, pl, Dl, tt, bb)
(Path(__file__).resolve().parents[1] / "results" / f"profile_lc_chunk_parts_C{C}_{'convf' if LC['convf'] else 'split'}.json").write_text(json.dumps(rec, indent=1))
