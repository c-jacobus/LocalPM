"""Compile-time memory of the chunk backward / forward and their pieces for whatever tracer the LH_* env selects (ladder, S3, HEFT). python memscan_lc_tracer.py C B [bwd,pv,back,fwd,fparts]"""
import os, sys
os.environ.setdefault("LH_IC", "fftfree")
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax, jax.numpy as jnp
C, B = int(sys.argv[1]), int(sys.argv[2])
M, DT = LH.M, LH.DT
cosmo = M.hc.build_cosmo(); G = LH.light_global(C, cosmo, 2, 1); T = LH.LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T); R = LC["raw"]
L, nwin, NP = LC["L"], LC["nwin"], LH.NP; n = L ** 3
S = lambda *s, dt=DT: jax.ShapeDtypeStruct(s, dt)
v3, v1, grid = S(n, 3), S(n), S(L, L, L); FL, key, obs = S(NP, nwin, nwin, nwin), jax.random.PRNGKey(0), S(3)
extra = (S(len(LH.TRACER_C0)),) if LH.NCHAN else (None,)
extra = extra + ((S(2),) if LH.HEFT else ())
def rep(name, f, *a):
    ma = jax.jit(f).lower(*a).compile().memory_analysis()
    print(f"{name:30s} temp {ma.temp_size_in_bytes/2**30:7.2f} GiB  args {ma.argument_size_in_bytes/2**30:6.2f}  out {ma.output_size_in_bytes/2**30:6.2f}", flush=True)
print(f"tracer {LH.TRACER_KIND} split {LH.TRACER_SPLIT} NB {LH.TRACER_NB} NCHAN {LH.NCHAN}", flush=True)
which = sys.argv[3].split(",") if len(sys.argv) > 3 else ["bwd", "pv", "back", "fwd"]
if "bwd" in which:
    rep("chunk_bwd", lambda *a: R["chunk_bwd"](*a[:16], *extra[:1] if extra[0] is None else a[16:]), v3, v3, grid, FL, v3, v3, v3, v3, v1, v1, S(n, dt=jnp.int32), grid, v3, v1, obs, key, *[e for e in extra if e is not None])
if "pv" in which and not LH.HEFT:
    rep("paint_vjp", lambda xl, pl, Dl, dL, own, obs, gct, *cv: R["paint_vjp"](xl, pl, Dl, dL, own, obs, key, gct, *cv),
        v3, v3, v1, grid, v1, obs, grid, *[e for e in extra if e is not None])
if "back" in which:
    rep("back_lc", lambda x, pi, FL, a, b, c, d, e, f, g, o: R["back_lc"](x, pi, FL, (a, b, c, d, e, f, g), o),
        v3, v3, FL, v3, v3, v1, v3, v1, v1, S(n, dt=jnp.int32), obs)
if "fwd" in which:
    rep("chunk_fwd", lambda *a: R["chunk_fwd"](*a, key), v3, v3, grid, FL, v3, v1, obs)
if "fwdc" in which and LH.NCHAN and LH.TRACER_SPLIT and not LH.HEFT:      # S3 combined output (held coefficients)
    rep("chunk_fwd combined", lambda *a: R["chunk_fwd"](*a[:-1], key, None, a[-1]), v3, v3, grid, FL, v3, v1, obs, S(len(LH.TRACER_C0)))
if "fparts" in which:
    rep("dynamics_lc", R["dynamics_lc"], v3, v3, FL, v3, obs)
    if not LH.HEFT:
        rep("paint (fwd)", lambda xl, pl, Dl, dL, own, obs: R["paint"](xl, pl, Dl, dL, own, obs, key), v3, v3, v1, grid, v1, obs)
