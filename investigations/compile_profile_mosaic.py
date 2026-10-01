"""Where does the chunked HMC's ~20 min compile go? Times lower() and compile() of each piece of one
chunk at the production local size, on one GPU."""
import os, sys, time, json
import numpy as onp
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.inference import heft_common as hc

C, B = int(sys.argv[1]), int(sys.argv[2])
cosmo = hc.build_cosmo()
G = M.make_global(C, M.gf.load_pk(), cosmo)
CH = M.make_chunk(C, B, cosmo, G["sched"], G["src"])
R = CH["raw"]; L = CH["L"]; n = R["n"]; DT = M.DT; NP = M.N_P
S = jax.ShapeDtypeStruct
P = S((n, 3), DT); F3 = S((3, L, L, L), DT); FL = S((NP, 3, L, L, L), DT); G3 = S((L, L, L), DT)
out = {}
def prof(name, f, *args):
    t0 = time.time(); lo = jax.jit(f).lower(*args); t1 = time.time(); co = lo.compile(); t2 = time.time()
    n_ops = lo.as_text().count("\n")
    out[name] = dict(lower_s=t1 - t0, compile_s=t2 - t1, hlo_lines=n_ops)
    print(f"{name:28s} lower {t1-t0:7.1f} s  compile {t2-t1:7.1f} s  ({n_ops} StableHLO lines)", flush=True)
prof("acc (one force)", R["acc"], P, F3)
prof("dynamics (8 steps)", R["dynamics"], P, P, FL)
prof("back (8 steps, reversible)", lambda x, pi, xb, pib, fl: R["back"](x, pi, xb, pib, jnp.zeros_like(fl), fl), P, P, P, P, FL)
prof("level_out fwd (1 level)", lambda d, p: R["level_out"](d, p, 8), G3, P)
prof("level_out vjp (1 level)", lambda d, p, c: jax.vjp(lambda a, b: R["level_out"](a, b, 8), d, p)[1](c), G3, P, G3)
prof("chunk_fwd", R["chunk_fwd"], P, P, G3, FL)
prof("chunk_bwd", R["chunk_bwd"], P, P, G3, FL, P, P, G3)
json.dump(out, open(f"/global/u1/c/cjacobus/LocalPM/results/compile_profile_L{L}.json", "w"), indent=1)
