"""Per-step cost of the lightcone chunk's N-body force, split vs convf (2026-10-23, LH_FORCE; PM_CONVOLUTION_DESIGN.md), on ONE
chunk of the mosaic's own make_lc_chunk: the acceleration, its VJP (what the reverse scan runs per step), and the convf pieces
(deposit, field, field transpose, gather, the B_k precompute). Synthetic but physical-amplitude state: lattice + 2LPT-like
displacements of a few Mpc/h. Compiled, best of 5.
    LH_FORCE=convf CH_GHOST=8 PC_C=256 PC_B=24 python profile_lc_convf_step.py   -> results/profile_lc_convf_step_C{C}.json
"""
import json
import os
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("CH_GHOST", "8")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(os.environ.get("PC_C", 256)), int(os.environ.get("PC_B", 24))
cosmo = LH.M.hc.build_cosmo()
Gl = LH.light_global(C, cosmo, 1, 1)
T = LH.LM.tables(cosmo, LH.M)
LC = LH.make_lc_chunk(C, B, cosmo, Gl["sched"], Gl["src"], T)
R = LC["CH"]["raw"]
L, Lp, G, nwin = LC["L"], LC["Lp"], LC["G"], LC["nwin"]
DT, DX = LH.DT, LH.DX
rng = onp.random.default_rng(0)
p1w = jnp.asarray(rng.standard_normal((Lp ** 3, 3)) * 3.0, DT)
p2w = jnp.asarray(rng.standard_normal((Lp ** 3, 3)) * 0.3, DT)
(p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
q = jnp.asarray(LC["CH"]["q_host"])
x = (q + 0.5 * p1).astype(DT)
gpos = R["ghost_pos"](p1g, p2g, 5)
w = jnp.asarray(rng.standard_normal((nwin,) * 3) * 10.0, DT)
ct = jnp.asarray(rng.standard_normal((L ** 3, 3)), DT)
rec = dict(C=C, B=B, G=G, L=L, Lp=Lp, nwin=nwin, force=LH.FORCE, pm_order=LH.M.PM_ORDER)


def t(name, f, *a, n=5):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o)
    best = 1e9
    for _ in range(n):
        t0 = time.time(); o = jf(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
    rec[name] = best * 1e3
    print(f"  {name:44s} {best * 1e3:9.1f} ms", flush=True)
    del o


fwin = LC["raw"]["fwin"]
print(f"C {C} + {B}, G {G}: L {L}, Lp {Lp}, nwin {nwin}; force {LH.FORCE}", flush=True)
t("split: acc", lambda x, w, g: R["acc"](x, fwin(w), g), x, w, gpos)
t("split: acc + VJP", lambda x, w, g, c: jax.vjp(lambda a, b, d: R["acc"](a, fwin(b), d), x, w, g)[1](c), x, w, gpos, ct)
cf = LC["raw"]["convf"]
if cf is not None:
    t("convf: accel", cf["accel"], x, gpos, w)
    t("convf: accel + VJP", lambda x, g, w, c: jax.vjp(cf["accel"], x, g, w)[1](c), x, gpos, w, ct)
    m = jax.jit(cf["dep_nf"])(x, gpos)
    t("convf: deposit (NF^3)", cf["dep_nf"], x, gpos)
    t("convf: field (lin)", cf["field_lin"], m, w)
    Gc = jax.jit(cf["field_lin"])(m, w)
    t("convf: field transpose", cf["field_lin_T"], Gc)
    t("convf: RS_raw (anti-alias + restrict)", cf["RS_raw"], m)
    t("convf: far", cf["far"], jax.jit(cf["RS_raw"])(m))
    BOXL = Lp * DX
    t("convf: 3-channel gather", lambda F, x: LH.M.gather_multi(F, x + G * DX, Lp, BOXL, 2 ** 21, LH.M.PM_ORDER), Gc, x)
    FL = jnp.broadcast_to(w, (LH.NP,) + w.shape)
    t("convf: B_k precompute (12 epochs)", lambda a, b, c, d, e: cf["prep"](a, b, c, d, e, q), p1, p2, p1g, p2g, FL, n=3)
    gB = jnp.asarray(rng.standard_normal(FL.shape), DT)
    t("convf: B_k precompute + VJP", lambda a, b, c, d, e, g: jax.vjp(lambda *z: cf["prep"](*z, q), a, b, c, d, e)[1](g), p1, p2, p1g, p2g, FL, gB, n=3)
rec["prep_T"] = os.environ.get("LH_CONVF_PREP_T", "1")
(Path(__file__).resolve().parents[1] / "results" / f"profile_lc_convf_step_C{C}_prepT{os.environ.get('LH_CONVF_PREP_T', '1')}.json").write_text(json.dumps(rec, indent=1))
