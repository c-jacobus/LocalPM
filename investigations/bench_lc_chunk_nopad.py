"""Usage: PATCH=0|1 OUT=path.npy python bench_lc_chunk_nopad.py C B. chunk_fwd / chunk_bwd with the scan chunk set to a divisor of the particle count (no padding). PATCH=0: production."""
import os, sys, time
import numpy as onp
C, B = int(sys.argv[1]), int(sys.argv[2])
os.environ.setdefault("LH_NP", "16")
from hyppm.lightcone import chunk_hmc_mosaic as M
if os.environ.get("PATCH", "1") == "1":
    _s, _g = M.scatter_multi_scan, M.gather_multi
    def best(n, c):
        if c is None or n % c == 0: return c
        k = -(-n // c)
        while n % k: k += 1
        return n // k
    M.scatter_multi_scan = lambda p, w, r, b, c=None: _s(p, w, r, b, best(p.shape[0], c))
    M.gather_multi = lambda m, p, r, b, c=None: _g(m, p, r, b, best(p.shape[0], c))
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import lightcone_mosaic as LM
import jax, jax.numpy as jnp
DT, DX = M.DT, M.DX
cosmo = M.hc.build_cosmo(); NP = LH.NP
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R = LC["raw"]; L = LC["L"]
eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps)
idx = (onp.arange(L) - B) % C
win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
dLw = win(dL); P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3); P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
FL = jnp.zeros((NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT); key = jax.random.PRNGKey(777)
def bench(name, f, *a, rep=3):
    jf = jax.jit(f); o = jf(*a); jax.block_until_ready(o); t = time.time()
    for _ in range(rep): o = jf(*a)
    jax.block_until_ready(o); print(f"  {name:40s} {1e3*(time.time()-t)/rep:8.1f} ms", flush=True); return o
fog = (jnp.asarray(LH.HEFT_FOG, DT),) if LH.HEFT else ()
print(f"PATCH={os.environ.get('PATCH','1')} tracer {LH.TRACER_KIND} L {L}")
out = bench("chunk_fwd", R["chunk_fwd"], P1, P2, dLw, FL, q, own, obs, key, *fog)
g, m, x, pi, xl, pl, Dl, tt, bb = out[:9]
bench("dynamics_lc", R["dynamics_lc"], P1, P2, FL, q, obs)
gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT) * 1e-3
cv = (jnp.asarray(LH.TRACER_C0, DT),) if LH.HEFT else (None,)
gb = bench("chunk_bwd", R["chunk_bwd"], P1, P2, dLw, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, key, *cv, *fog)
onp.save(os.environ["OUT"], onp.asarray(gb[0])[:200000])
onp.save(os.environ["OUT"].replace(".npy", "_g.npy"), onp.asarray(g).ravel()[:2000000])
