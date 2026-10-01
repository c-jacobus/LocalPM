"""Compile-time memory of the per-chunk lightcone kernels (one device, abstract inputs): which piece owns the
~20 GiB temporary of the chunk backward?  python memscan_lc.py C B"""
import os
import sys

import numpy as onp

os.environ.setdefault("LH_IC", "fftfree")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(sys.argv[1]), int(sys.argv[2])
M, DT = LH.M, LH.DT
cosmo = M.hc.build_cosmo()
G = LH.light_global(C, cosmo, 2, 1)
T = LH.LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R = LC["raw"]
L, nwin, NP = LC["L"], LC["nwin"], LH.NP
n = L ** 3
S = lambda *s, dt=DT: jax.ShapeDtypeStruct(s, dt)
v3, v1, grid = S(n, 3), S(n), S(L, L, L)
FL, key, obs = S(NP, nwin, nwin, nwin), jax.random.PRNGKey(0), S(3)
gi = lambda f, *a: f  # noqa


def rep(name, f, *args):
    try:
        ma = jax.jit(f).lower(*args).compile().memory_analysis()
        print(f"{name:28s} temp {ma.temp_size_in_bytes / 2 ** 30:7.2f} GiB  args {ma.argument_size_in_bytes / 2 ** 30:6.2f}  "
              f"out {ma.output_size_in_bytes / 2 ** 30:6.2f}", flush=True)
    except Exception as ex:                                  # noqa
        print(f"{name}: {type(ex).__name__} {str(ex)[:200]}", flush=True)


which = sys.argv[3].split(",") if len(sys.argv) > 3 else ["all"]
if "all" in which or "bwd" in which:
    rep("chunk_bwd", R["chunk_bwd"], v3, v3, grid, FL, v3, v3, v3, v3, v1, v1, S(n, dt=jnp.int32), grid, v3, v1, obs, key)
if "all" in which or "paint_vjp" in which:
    rep("paint_vjp", R["paint_vjp"], v3, v3, v1, grid, v1, obs, key, grid)
if "all" in which or "back_lc" in which:
    rep("back_lc", lambda x, pi, FL, a, b, c, d, e, f, g, o: R["back_lc"](x, pi, FL, (a, b, c, d, e, f, g), o),
        v3, v3, FL, v3, v3, v1, v3, v1, v1, S(n, dt=jnp.int32), obs)
if "all" in which or "fwd" in which:
    rep("chunk_fwd", R["chunk_fwd"], v3, v3, grid, FL, v3, v1, obs, key)
if "all" in which or "parts" in which:
    CHR = LC["CH"]["raw"]
    O_s, SA_s = jax.eval_shape(CHR["prefix"], grid)
    print("levels", {l: (O_s[l].shape, SA_s[l].shape) for l in O_s}, flush=True)
    rep("prefix fwd", CHR["prefix"], grid)
    rep("prefix vjp", lambda d, gO, gS: jax.vjp(CHR["prefix"], d)[1]((gO, gS)), grid, O_s, SA_s)
    lvl = LC["lvl"] if "lvl" in LC else None
    for l in list(O_s)[:2]:
        def one(o, sa, s, rh, own, nz, ct, _l=l):
            f = lambda o, sa, s, rh: CHR["level_weight"](o, sa, own, _l).sum() * 0 + \
                LH.M.scatter_multi_scan(s + nz[:, None] * rh, CHR["level_weight"](o, sa, own, _l).reshape(-1, 1),
                                        L, L * LH.DX, min(n, 2 ** 21))[0].reshape((L,) * 3)
            return jax.vjp(jax.checkpoint(f), o, sa, s, rh)[1](ct)
        rep(f"level {l} vjp (no smear)", one, O_s[l], SA_s[l], v3, v3, v1, v1, grid)
if "lvl" in which:
    RR = LC["raw"]
    CHR = LC["CH"]["raw"]
    O_s, SA_s = jax.eval_shape(CHR["prefix"], grid)
    for l in (4, 9):
        rep(f"real level {l} vjp", lambda o, sa, s, rh, own, nz, ct, _l=l:
            jax.vjp(lambda a, b, c, d: RR["lvl"][_l](a, b, c, d, own, nz), o, sa, s, rh)[1](ct),
            O_s[l], SA_s[l], v3, v3, v1, v1, grid)
    rep("levels loop only (no prefix/pos vjp)", lambda O, SA, s, rh, own, nz, ct: [
        jax.vjp(lambda a, b, c, d, _l=l: RR["lvl"][_l](a, b, c, d, own, nz), O[l], SA[l], s, rh)[1](ct) for l in O],
        O_s, SA_s, v3, v3, v1, v1, grid)
    rep("prefix vjp + pos vjp", lambda xl, pl, Dl, dL, obs, gO, gS, gs, grh: (
        jax.vjp(lambda d, D: CHR["prefix"](d * (D / 1.0).reshape((L,) * 3)), dL, Dl)[1]((gO, gS)),
        jax.vjp(lambda a, b, c: RR["pos_rsd"](a, b, c, obs), xl, pl, Dl)[1]((gs, grh))),
        v3, v3, v1, grid, obs, O_s, SA_s, v3, v3)
