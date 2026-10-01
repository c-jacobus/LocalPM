"""Compile time of the mosaic's GLOBAL pieces, and the effect of XLA autotuning on chunk_fwd."""
import os, sys, time
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.inference import heft_common as hc
C, B = int(sys.argv[1]), int(sys.argv[2])
cosmo = hc.build_cosmo()
G = M.make_global(C, M.gf.load_pk(), cosmo)
CH = M.make_chunk(C, B, cosmo, G["sched"], G["src"])
S = jax.ShapeDtypeStruct; DT = M.DT; shape = G["shape"]; NP = M.N_P; R = CH["raw"]; L = CH["L"]
def prof(name, f, *a):
    t0 = time.time(); lo = jax.jit(f).lower(*a); t1 = time.time(); lo.compile(); t2 = time.time()
    print(f"{name:34s} lower {t1-t0:6.1f} s  compile {t2-t1:6.1f} s", flush=True)
prof("ics", G["ics"], S(shape, DT))
prof("ics vjp", lambda e, a, b, c: jax.vjp(G["ics"], e)[1]((a, b, c))[0], S(shape, DT), S(shape, DT), S((3,) + shape, DT), S((3,) + shape, DT))
prof("long_from_density (8 steps)", G["long_from_density"], S((NP,) + shape, DT))
prof("long_from_density vjp", lambda d, g: jax.vjp(G["long_from_density"], d)[1](g)[0], S((NP,) + shape, DT), S((NP, 3) + shape, DT))
prof("lpt_dep (chunk)", R["lpt_dep"], S((L**3, 3), DT), S((L**3, 3), DT))
prof("lpt_dep vjp (chunk)", lambda a, b, g: jax.vjp(R["lpt_dep"], a, b)[1](g), S((L**3, 3), DT), S((L**3, 3), DT), S((NP, L, L, L), DT))
