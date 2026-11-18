"""TSC particle-mesh kernels at the production chunk shape (2026-10-19): the 3-channel force gather, the 1-channel deposit and
the gather's mesh VJP (a 3-channel scatter), production (27 wrapped element gathers / scatters per particle, paint_gather) vs
BLOCK kernels on a periodically padded mesh -- one (3, 3, 3, C) slice gather or slice scatter-add per particle, the padding
folded back after a scatter -- with CIC production as the reference cost. Positions: the z = 0 state of one production chunk
(clustered, so atomic contention is realistic).  python bench_tsc_kernels.py C B   -> results/bench_tsc_kernels_C{C}.json
"""
import json
import os
import sys
import time
from pathlib import Path

C, B = int(sys.argv[1]), int(sys.argv[2])
os.environ.setdefault("LH_TRACER", "heft")
os.environ.setdefault("LH_NDEV", "1")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm.lightcone import lightcone_mosaic as LM  # noqa: E402
from hyppm import paint_gather as PG  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

DT, DX = M.DT, M.DX
cosmo = M.hc.build_cosmo()
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R = LC["raw"]
L = LC["L"]; n = L ** 3; BOXL = L * DX
ch = min(n, 2 ** 21)
eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps)
import numpy as onp  # noqa: E402
idx = (onp.arange(L) - B) % C
win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
dLw = win(dL); P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3); P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
del dL, p1, p2
q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
FL = jnp.zeros((LH.NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
fog = (jnp.asarray(LH.HEFT_FOG, DT),) if LH.HEFT else ()
out = jax.jit(R["chunk_fwd"])(P1, P2, dLw, FL, q, own, obs, jax.random.PRNGKey(7), *fog)
x = jnp.asarray(out[2], DT)                                     # the z = 0 positions
del out, P1, P2, dLw
print(f"C {C} B {B} L {L} n {n} chunk rows {PG._chunk_step(n, ch)}", flush=True)


def bench(name, f, *a, rep=5):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o)
    t = time.time()
    for _ in range(rep):
        o = jf(*a)
    jax.block_until_ready(o)
    dt = (time.time() - t) / rep
    print(f"  {name:56s} {1e3 * dt:8.1f} ms", flush=True)
    return o, dt


# ---- block kernels
def _base_w(p):
    g = p * (L / BOXL)
    ic = jnp.round(g)
    d = g - ic
    W = PG._tsc_1d(d)                                           # (m, 3, 3): axis, tap
    i0 = jnp.mod(ic.astype(jnp.int32), L)                       # padded start = i0 (taps i0-1..i0+1 -> padded i0..i0+2)
    return i0, W, d


def pad1(F):                                                    # (L, L, L, C) -> (L+2)^3 periodic ghosts
    return jnp.pad(F, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="wrap")


GDN = lax.GatherDimensionNumbers(offset_dims=(1, 2, 3, 4), collapsed_slice_dims=(), start_index_map=(0, 1, 2))


def block_gather(Fi, pos):
    """Fi (L, L, L, C) interleaved -> (n, C)"""
    Fp = pad1(Fi); Cc = Fi.shape[-1]
    step = PG._chunk_step(n, ch); P = PG._pad_to_chunks(pos, n, step)

    def body(c, p):
        i0, W, _ = _base_w(p)
        blk = lax.gather(Fp, i0, GDN, (3, 3, 3, Cc), mode="promise_in_bounds")      # (m, 3, 3, 3, C)
        w = W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]
        return c, jnp.einsum("mabc,mabcC->mC", w, blk)
    return lax.scan(body, None, P)[1].reshape(-1, Cc)[:n]


SDN = lax.ScatterDimensionNumbers(update_window_dims=(1, 2, 3, 4), inserted_window_dims=(), scatter_dims_to_operand_dims=(0, 1, 2))


def fold1(Fp):
    """(L+2)^3 x C padded accumulator -> (L, L, L, C): the ghost layers added back onto their periodic images."""
    for ax in range(3):
        Fp = jnp.moveaxis(Fp, ax, 0)
        core = Fp[1:-1].at[0].add(Fp[-1]).at[-1].add(Fp[0])
        Fp = jnp.moveaxis(core, 0, ax)
    return Fp


def block_scatter(pos, wts):
    """wts (n, C) -> (L, L, L, C) deposited with TSC"""
    Cc = wts.shape[1]
    step = PG._chunk_step(n, ch); P = PG._pad_to_chunks(pos, n, step); Wt = PG._pad_to_chunks(wts, n, step)

    def body(acc, xs):
        p, wc = xs
        i0, W, _ = _base_w(p)
        w = W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]
        upd = w[..., None] * wc[:, None, None, None, :]
        return lax.scatter_add(acc, i0, upd, SDN, mode="promise_in_bounds"), None
    acc, _ = lax.scan(body, jnp.zeros((L + 2,) * 3 + (Cc,), DT), (P, Wt))
    return fold1(acc)


F3 = jax.random.normal(jax.random.PRNGKey(5), (3, L, L, L), DT)
Fi = jnp.moveaxis(F3, 0, -1)
ones = jnp.ones((n, 1), DT)
ct3 = jax.random.normal(jax.random.PRNGKey(9), (n, 3), DT)
res = {}
print("gather, 3 channels (the force):", flush=True)
g_t, res["gather_tsc_prod"] = bench("TSC production (27 element gathers, interleaved)", lambda F, p: PG.gather_multi(F, p, L, BOXL, ch, 3), F3, x)
_, res["gather_cic_prod"] = bench("CIC production (8 taps)", lambda F, p: PG.gather_multi(F, p, L, BOXL, ch, 2), F3, x)
g_b, res["gather_tsc_block"] = bench("TSC block gather (one (3,3,3,3) slice per particle)", block_gather, Fi, x)
print(f"    block vs production max rel {float(jnp.abs(g_b - g_t).max() / jnp.abs(g_t).max()):.2e}", flush=True)
del g_t, g_b
print("deposit, 1 channel (the density):", flush=True)
d_t, res["scatter1_tsc_prod"] = bench("TSC production scatter", lambda p: PG.scatter_multi_scan(p, ones, L, BOXL, ch, 3), x)
_, res["scatter1_cic_prod"] = bench("CIC production scatter", lambda p: PG.scatter_multi_scan(p, ones, L, BOXL, ch, 2), x)
d_b, res["scatter1_tsc_block"] = bench("TSC block scatter-add + ghost fold", block_scatter, x, ones)
print(f"    block vs production max rel {float(jnp.abs(d_b[..., 0] - d_t[0]).max() / jnp.abs(d_t).max()):.2e}", flush=True)
del d_t, d_b
print("gather VJP wrt the mesh (3-channel scatter of the force cotangent):", flush=True)
vt, res["gvjp_mesh_tsc_prod"] = bench("TSC production (gather_multi VJP, mesh part)",
                                       lambda F, p, c: jax.vjp(lambda F_: PG.gather_multi(F_, p, L, BOXL, ch, 3), F)[1](c)[0], F3, x, ct3)
_, res["gvjp_mesh_cic_prod"] = bench("CIC production (gather_multi VJP, mesh part)",
                                      lambda F, p, c: jax.vjp(lambda F_: PG.gather_multi(F_, p, L, BOXL, ch, 2), F)[1](c)[0], F3, x, ct3)
vb, res["gvjp_mesh_tsc_block"] = bench("TSC block scatter of the cotangent (3 ch)", block_scatter, x, ct3)
print(f"    block vs production max rel {float(jnp.abs(jnp.moveaxis(vb, -1, 0) - vt).max() / jnp.abs(vt).max()):.2e}", flush=True)
del vt, vb
print("FULL gather VJP (mesh + positions):", flush=True)
(gm_t, gp_t), res["gvjp_full_tsc_prod"] = bench("TSC production", lambda F, p, c: jax.vjp(lambda F_, p_: PG.gather_multi(F_, p_, L, BOXL, ch, 3), F, p)[1](c), F3, x, ct3)
_, res["gvjp_full_cic_prod"] = bench("CIC production", lambda F, p, c: jax.vjp(lambda F_, p_: PG.gather_multi(F_, p_, L, BOXL, ch, 2), F, p)[1](c), F3, x, ct3)


def block_vjp(Fi, pos, ct, block_scat):
    Fp = pad1(Fi); Cc = Fi.shape[-1]; scale = L / BOXL
    step = PG._chunk_step(n, ch); P = PG._pad_to_chunks(pos, n, step); CT = PG._pad_to_chunks(ct, n, step)
    il_flat = Fi.reshape(-1, Cc)

    def body(acc, xs):
        p, c = xs
        i0, W, d = _base_w(p)
        dW = PG._dtsc_1d(d)
        blk = lax.gather(Fp, i0, GDN, (3, 3, 3, Cc), mode="promise_in_bounds")
        a = jnp.einsum("mabcC,mC->mabc", blk, c)
        gp = jnp.stack([jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], W[:, 1], W[:, 2]),
                        jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], dW[:, 1], W[:, 2]),
                        jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], dW[:, 2])], -1) * scale
        w = W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]
        upd = w[..., None] * c[:, None, None, None, :]
        if block_scat:
            acc = lax.scatter_add(acc, i0, upd, SDN, mode="promise_in_bounds")
        else:
            _d, _W, flat = PG._stencil_o(p, L, BOXL, 3)
            acc = acc.at[flat.reshape(-1)].add(upd.reshape(-1, Cc))
        return acc, gp
    acc0 = jnp.zeros((L + 2,) * 3 + (Cc,), DT) if block_scat else jnp.zeros((n, Cc), DT)
    acc, gp = lax.scan(body, acc0, (P, CT))
    gm = fold1(acc) if block_scat else acc.reshape(L, L, L, Cc)
    return jnp.moveaxis(gm, -1, 0), gp.reshape(-1, 3)[:n]


for bs in (False, True):
    (gm_b, gp_b), res[f"gvjp_full_tsc_block_scat{int(bs)}"] = bench(f"TSC block gather + {'block' if bs else 'element'} scatter", lambda F, p, c, _bs=bs: block_vjp(F, p, c, _bs), Fi, x, ct3)
    print(f"    mesh max rel {float(jnp.abs(gm_b - gm_t).max() / jnp.abs(gm_t).max()):.2e}  positions max rel {float(jnp.abs(gp_b - gp_t).max() / jnp.abs(gp_t).max()):.2e}", flush=True)
    del gm_b, gp_b
del gm_t, gp_t
print("deposit VJP, 1 channel (the paint adjoint: gather of the field cotangent at 27 taps):", flush=True)
gct = jax.random.normal(jax.random.PRNGKey(11), (1, L, L, L), DT)
(sp_t, sw_t), res["svjp1_tsc_prod"] = bench("TSC production (_s_bwd)", lambda p, w, c: jax.vjp(lambda p_, w_: PG.scatter_multi_scan(p_, w_, L, BOXL, ch, 3), p, w)[1](c), x, ones, gct)
_, res["svjp1_cic_prod"] = bench("CIC production (_s_bwd)", lambda p, w, c: jax.vjp(lambda p_, w_: PG.scatter_multi_scan(p_, w_, L, BOXL, ch, 2), p, w)[1](c), x, ones, gct)


def block_svjp(pos, w1, ct):
    Fp = pad1(jnp.moveaxis(ct, 0, -1)); scale = L / BOXL
    step = PG._chunk_step(n, ch); P = PG._pad_to_chunks(pos, n, step); Wt = PG._pad_to_chunks(w1, n, step)

    def body(c, xs):
        p, wc = xs
        i0, W, d = _base_w(p)
        dW = PG._dtsc_1d(d)
        a = lax.gather(Fp, i0, GDN, (3, 3, 3, 1), mode="promise_in_bounds")[..., 0]
        gw = jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], W[:, 2])
        a = a * wc[:, 0, None, None, None]
        gp = jnp.stack([jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], W[:, 1], W[:, 2]),
                        jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], dW[:, 1], W[:, 2]),
                        jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], dW[:, 2])], -1) * scale
        return c, (gp, gw[:, None])
    _, (gp, gw) = lax.scan(body, None, (P, Wt))
    return gp.reshape(-1, 3)[:n], gw.reshape(-1, 1)[:n]


(sp_b, sw_b), res["svjp1_tsc_block"] = bench("TSC block gather of the cotangent", block_svjp, x, ones, gct)
print(f"    positions max rel {float(jnp.abs(sp_b - sp_t).max() / jnp.abs(sp_t).max()):.2e}  weights max rel {float(jnp.abs(sw_b - sw_t).max() / jnp.abs(sw_t).max()):.2e}", flush=True)
rec = dict(C=C, B=B, L=L, n=n, ms={k: 1e3 * v for k, v in res.items()})
(Path(__file__).resolve().parents[1] / "results" / f"bench_tsc_kernels_C{C}.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec), flush=True)
