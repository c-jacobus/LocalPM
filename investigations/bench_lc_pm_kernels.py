"""Backward split + PM-kernel alternatives (CIC vs TSC, interleaved gather, shared stencil) at one chunk shape."""
import os, sys, time
import numpy as onp
C, B = int(sys.argv[1]), int(sys.argv[2])
os.environ.setdefault("LH_NP", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.lightcone import lightcone_mosaic as LM
from hyppm import paint_fused as PFU
import jax, jax.numpy as jnp

DT, DX = M.DT, M.DX
cosmo = M.hc.build_cosmo()
NP = LH.NP
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R, RR = LC["raw"], LC["CH"]["raw"]
L, n = LC["L"], LC["L"] ** 3
BOXL = L * DX
ch = min(n, 2 ** 21)
print(f"C {C} B {B} L {L} tracer {LH.TRACER_KIND} {getattr(LH, 'HEFT_MODE', '')}", flush=True)
eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps)
idx = (onp.arange(L) - B) % C
win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
dLw = win(dL)
P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3)
P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
FL = jnp.zeros((NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
key = jax.random.PRNGKey(777)


def bench(name, f, *a, rep=5):
    jf = jax.jit(f)
    out = jf(*a); jax.block_until_ready(out)
    t = time.time()
    for _ in range(rep):
        out = jf(*a)
    jax.block_until_ready(out)
    dt = (time.time() - t) / rep
    print(f"  {name:48s} {1e3 * dt:9.1f} ms", flush=True)
    return out, dt


fog = (jnp.asarray(LH.HEFT_FOG, DT),) if LH.HEFT else ()
out, _ = bench("chunk_fwd", R["chunk_fwd"], P1, P2, dLw, FL, q, own, obs, key, *fog, rep=2)
g, m, x, pi, xl, pl, Dl, tt, bb = out[:9]
gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT) * 1e-3
cv = (jnp.asarray(LH.TRACER_C0, DT),) if LH.HEFT else (None,)
bench("chunk_bwd (paint VJP + reversible dynamics)", R["chunk_bwd"], P1, P2, dLw, FL, x, pi, xl, pl, Dl, tt, bb, gct, q,
      own, obs, key, *cv, *fog, rep=2)
inj = (jnp.ones_like(xl) * 1e-3, jnp.ones_like(pl) * 1e-3, jnp.ones_like(Dl) * 1e-3, xl, Dl, tt, bb)
bench("  back_lc only (reversible dynamics adjoint)", R["back_lc"], x, pi, FL, inj, obs, rep=2)
if LH.HEFT:
    bench("  paint_heft forward", R["paint_heft"], xl, pl, Dl, dLw, P1, own, obs, fog[0])

print("PM kernels at the z=0 state:")
x = x.astype(DT)
ones = jnp.ones((n, 1), DT)
_, t_tsc_s = bench("TSC scatter (production)", lambda x: M.scatter_multi_scan(x, ones, L, BOXL, ch), x)
F3 = jax.random.normal(jax.random.PRNGKey(5), (3, L, L, L), DT)
_, t_tsc_g = bench("TSC gather 3ch (production, (3, L^3) layout)", lambda F, x: M.gather_multi(F, x, L, BOXL, ch), F3, x)

OFF2 = jnp.asarray([0, 1], jnp.int32)


def cic_stencil(p):
    g = p * (L / BOXL)
    i0 = jnp.floor(g)
    d = g - i0
    W = jnp.stack([1.0 - d, d], -1)                                     # (m, 3, 2)
    b = i0.astype(jnp.int32)
    ix = jnp.mod(b[:, 0, None] + OFF2, L); iy = jnp.mod(b[:, 1, None] + OFF2, L); iz = jnp.mod(b[:, 2, None] + OFF2, L)
    flat = ((ix[:, :, None, None] * L + iy[:, None, :, None]) * L + iz[:, None, None, :]).reshape(-1, 8)
    w = (W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]).reshape(-1, 8)
    return flat, w


def chunked(f, x, *rest):
    nc = -(-n // ch)
    pad = nc * ch - n
    xs = jnp.pad(x, ((0, pad), (0, 0))).reshape(nc, ch, 3)
    return f(xs, *rest)


def cic_scatter(x):
    def body(out, p):
        flat, w = cic_stencil(p)
        return out.at[flat.reshape(-1)].add(w.reshape(-1)), None
    return chunked(lambda xs: jax.lax.scan(body, jnp.zeros(L ** 3, DT), xs)[0], x)


def cic_gather(F, x):
    Ff = F.reshape(3, -1)
    def body(c, p):
        flat, w = cic_stencil(p)
        return c, jnp.stack([jnp.sum(w * Ff[a][flat], 1) for a in range(3)], -1)
    return chunked(lambda xs: jax.lax.scan(body, None, xs)[1], x)


def cic_gather_il(Fi, x):
    def body(c, p):
        flat, w = cic_stencil(p)
        return c, jnp.einsum("mt,mtc->mc", w, Fi[flat])
    return chunked(lambda xs: jax.lax.scan(body, None, xs)[1], x)


def tsc_gather_il(Fi, x):
    def body(c, p):
        _d, W, flat = PFU._stencil(p, L, BOXL)
        return c, jnp.einsum("mt,mtc->mc", PFU._outer27(W), Fi[flat])
    return chunked(lambda xs: jax.lax.scan(body, None, xs)[1], x)


Fi = jnp.moveaxis(F3, 0, -1).reshape(-1, 3)
Fi4 = jnp.concatenate([Fi, jnp.zeros((Fi.shape[0], 1), DT)], 1)
_, t_cic_s = bench("CIC scatter", cic_scatter, x)
_, t_cic_g = bench("CIC gather 3ch, (3, L^3) layout", cic_gather, F3, x)
_, t_cic_gi = bench("CIC gather, interleaved (L^3, 4) layout", cic_gather_il, Fi4, x)
_, t_tsc_gi = bench("TSC gather, interleaved (L^3, 4) layout", tsc_gather_il, Fi4, x)
# particle order: sort by cell (what a Morton/cell sort buys the random accesses)
cell = jnp.floor(x * (L / BOXL)).astype(jnp.int32)
order = jnp.argsort((cell[:, 0] * L + cell[:, 1]) * L + cell[:, 2])
xs_ = x[order]
_, t_tsc_s_sorted = bench("TSC scatter, particles sorted by cell", lambda x: M.scatter_multi_scan(x, ones, L, BOXL, ch), xs_)
_, t_tsc_g_sorted = bench("TSC gather 3ch, particles sorted by cell", lambda F, x: M.gather_multi(F, x, L, BOXL, ch), F3, xs_)
_, t_sort = bench("  (argsort by cell itself)", lambda x: jnp.argsort(jnp.floor(x[:, 0] * (L / BOXL)).astype(jnp.int32) * L * L
                                                                 + jnp.floor(x[:, 1] * (L / BOXL)).astype(jnp.int32) * L
                                                                 + jnp.floor(x[:, 2] * (L / BOXL)).astype(jnp.int32)), x)
print(f"SUMMARY: TSC s+g {1e3*(t_tsc_s+t_tsc_g):.1f} ms; CIC s+g {1e3*(t_cic_s+t_cic_g):.1f} ms; "
      f"CIC s + interleaved g {1e3*(t_cic_s+t_cic_gi):.1f} ms; TSC sorted s+g {1e3*(t_tsc_s_sorted+t_tsc_g_sorted):.1f} ms", flush=True)
