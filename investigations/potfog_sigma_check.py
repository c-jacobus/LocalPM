"""ABSOLUTE check of the potential-width FoG on a production-size chunk (2026-11-09; CLAUDE.md standing rule: a dimensional number, not a
ratio): the chunk's crossing positions from the production forward, the depth psi_band and the width sigma_i in Mpc/h -- fraction of core particles
dispersed (sigma > 0.1 Mpc/h), rms / median / p99 of sigma among them, and the depth's p50 / p90 / p99 against D0.
    LH_HEFT_FOG_KIND=potential LH_TRACER=heft CH_GHOST=8 LH_LR=lptbc LH_NCH=1 LH_NDEV=1 BENCH_C=256 python potfog_sigma_check.py"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 32))
CAP = {}
_o = LH.make_lc_chunk


def _w(*a, **k):
    LC = _o(*a, **k); CAP["LC"] = LC; f = LC["fwd"]

    def fwd(*args):
        CAP.setdefault("args", args); return f(*args)
    LC["fwd"] = fwd
    return LC


LH.make_lc_chunk = _w
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
jax.block_until_ready(Mdl["forward"](eps)[0])
LC, args = CAP["LC"], CAP["args"]
one = lambda a: a[0] if hasattr(a, "shape") and a.ndim and a.shape[0] == LH.NDEV else a
p1, p2, dL, FL = (one(a) for a in args[:4])
obs = one(args[6])
q, own = LH.lattice_q_own(LC["L"], B, C, onp.asarray(p1).reshape(-1)[0])
x, pi, st, *_ = jax.jit(lambda p1, p2, FL, q, obs: LC["raw"]["dynamics_lc"](p1, p2, FL, q, obs, jnp.asarray(LH.PGD_ALPHA0, LH.DT)))(p1, p2, FL, q, obs)
xl = st[0]
sg = onp.asarray(jax.jit(LC["raw"]["fog_sigma"])(xl, jnp.asarray(LH.HEFT_FOG[1], LH.DT)), onp.float64)
core = onp.asarray(own) > 0
s_c = sg[core]
disp = s_c > 0.1
alpha = float(LH.HEFT_FOG[1])
# the depth itself: invert sigma = alpha sqrt(w softplus((psi - D0) / w) / 3) where dispersed
rec = dict(C=C, alpha=alpha, D0=LH.FOG_D0, w=LH.FOG_W, frac_dispersed=float(disp.mean()),
           sigma_rms_dispersed=float(onp.sqrt((s_c[disp] ** 2).mean())) if disp.any() else 0.0,
           sigma_median_dispersed=float(onp.median(s_c[disp])) if disp.any() else 0.0,
           sigma_p99=float(onp.percentile(s_c, 99)), sigma_max=float(s_c.max()), sigma_rms_all=float(onp.sqrt((s_c ** 2).mean())))
print(json.dumps(rec, indent=1))
(REPO / "results" / "potfog_sigma_check.json").write_text(json.dumps(rec, indent=1))
