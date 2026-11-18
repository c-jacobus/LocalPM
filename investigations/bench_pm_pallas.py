"""Gate + timing of the hand-written CIC particle <-> mesh kernels (hyppm/pm_pallas.py) against the production XLA kernels
(paint_gather.gather_multi / scatter_multi_scan and their VJPs), 2026-11-15. Particles: a lattice of N^3 displaced by a smooth
random field (rms BENCH_DISP cells), lattice order -- the coherence the chunk's particles have. Mesh RES^3, periodic.
    BENCH_N=288 BENCH_RES=304 python bench_pm_pallas.py -> results/bench_pm_pallas_n{N}_r{RES}{BENCH_TAG}.json"""
import json, os, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
from hyppm import paint_gather as PGm, pm_pallas as PP

N, RES = int(os.environ.get("BENCH_N", 288)), int(os.environ.get("BENCH_RES", 304))
BLK = int(os.environ.get("BENCH_BLOCK", PP.BLOCK)); PP._NUM_WARPS = int(os.environ.get("BENCH_WARPS", PP._NUM_WARPS))
DISP = float(os.environ.get("BENCH_DISP", 4.0))
n, box, chs = N ** 3, float(RES), 2 ** 21
k = jax.random.split(jax.random.PRNGKey(0), 6)
sm = lambda f: sum(jnp.roll(f, s, a) for a in range(3) for s in (-2, -1, 0, 1, 2)) / 15.0
dsp = jnp.stack([sm(sm(sm(jax.random.normal(k[i], (N,) * 3, jnp.float32)))) for i in range(3)], -1)
dsp = dsp * (DISP / jnp.std(dsp))
q = jnp.stack(jnp.meshgrid(*[jnp.arange(N, dtype=jnp.float32) * (RES / N)] * 3, indexing="ij"), -1)
pos = jnp.mod(q + dsp, box).reshape(-1, 3)
pos = jnp.where(pos >= box, 0.0, pos)
del q, dsp
F = jax.random.normal(k[3], (3, RES, RES, RES), jnp.float32)
ct = jax.random.normal(k[4], (n, 3), jnp.float32)
w = jax.random.uniform(k[5], (n,), jnp.float32)
posT, ctT, Fil = pos.T.copy(), ct.T.copy(), jnp.moveaxis(F, 0, -1).reshape(-1)
REC = dict(N=N, RES=RES, block=BLK, warps=PP._NUM_WARPS, disp_cells=DISP)


def tm(name, f, *a, rep=5):
    r = f(*a); jax.block_until_ready(r)
    best = 1e30
    for _ in range(rep):
        t = time.time(); r = f(*a); jax.block_until_ready(r); best = min(best, time.time() - t)
    print(f"[t] {name:36s} {1e3 * best:8.2f} ms", flush=True)
    REC[name] = best
    return r


rel = lambda a, b: float(jnp.linalg.norm((a - b).astype(jnp.float64)) / jnp.linalg.norm(b.astype(jnp.float64)))
x_g = tm("xla gather (3 ch)", jax.jit(lambda F_, p: PGm.gather_multi(F_, p, RES, box, chs, 2)), F, pos)
p_g = tm("pallas gather (3 ch)", jax.jit(lambda m, p: PP.gather(m, p, RES, 1.0, BLK)), Fil, posT)
REC["rel gather"] = rel(p_g.T, x_g)
x_v = tm("xla gather VJP", jax.jit(lambda F_, p, c: jax.vjp(lambda a, b: PGm.gather_multi(a, b, RES, box, chs, 2), F_, p)[1](c)), F, pos, ct)
p_v = tm("pallas gather VJP (fused)", jax.jit(lambda m, p, c: PP.gather_vjp(m, p, c, RES, 1.0, BLK)), Fil, posT, ctT)
REC["rel gather VJP mesh"] = rel(jnp.moveaxis(p_v[0].reshape(RES, RES, RES, 3), -1, 0), x_v[0])
REC["rel gather VJP pos"] = rel(p_v[1].T, x_v[1])
del x_v, p_v, x_g, p_g
x_s = tm("xla deposit (1 ch)", jax.jit(lambda p, w_: PGm.scatter_multi_scan(p, w_[:, None], RES, box, chs, 2)[0]), pos, w)
p_s = tm("pallas deposit (1 ch)", jax.jit(lambda p, w_: PP.scatter(p, w_, RES, 1.0, BLK)), posT, w)
REC["rel deposit"] = rel(p_s.reshape(x_s.shape), x_s)
cm = F[0]
x_d = tm("xla deposit VJP (pos)", jax.jit(lambda p, w_, c: jax.vjp(lambda a: PGm.scatter_multi_scan(a, w_[:, None], RES, box, chs, 2)[0], p)[1](c)[0]), pos, w, cm)
p_d = tm("pallas deposit VJP (pos)", jax.jit(lambda c, p, w_: PP.scatter_vjp_pos(c, p, w_, RES, 1.0, BLK)), cm.reshape(-1), posT, w)
REC["rel deposit VJP pos"] = rel(p_d.T, x_d)
for od in (2, 3):
    x1 = tm(f"xla gather 1 ch order {od}", jax.jit(lambda F_, p: PGm.gather_multi(F_, p, RES, box, chs, od)), F[:1], pos)
    p1 = tm(f"pallas gather 1 ch order {od}", jax.jit(lambda m, p: PP.gather1_o(m, p, RES, 1.0, od, BLK)), F[0].reshape(-1), posT)
    REC[f"rel gather1 order {od}"] = rel(p1, x1[:, 0])
    xv = tm(f"xla deposit VJP order {od}", jax.jit(lambda p, w_, c: jax.vjp(lambda a, b: PGm.scatter_multi_scan(a, b[:, None], RES, box, chs, od)[0], p, w_)[1](c)), pos, w, cm)
    pv = tm(f"pallas deposit VJP order {od}", jax.jit(lambda c, p, w_: PP.scatter_vjp_o(c, p, w_, RES, 1.0, od, BLK)), cm.reshape(-1), posT, w)
    REC[f"rel deposit VJP pos order {od}"] = rel(pv[0].T, xv[0]); REC[f"rel deposit VJP w order {od}"] = rel(pv[1], xv[1])
print(json.dumps(REC), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"bench_pm_pallas_n{N}_r{RES}{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(REC, indent=1))
