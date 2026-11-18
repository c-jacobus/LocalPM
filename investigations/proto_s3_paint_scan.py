"""PROTOTYPE, now WIRED INTO THE MODEL (make_lc_chunk: paint_s3 / paint_vjp_split, 2026-10-07; this file keeps the
standalone comparison against the old code path): the S3 painting, forward and adjoint, with the levels and the deposits SEQUENTIAL BY
CONSTRUCTION (lax.scan over the levels of one resolution, lax.scan over the Gauss-Hermite nodes), so XLA reuses one
level's buffers instead of overlapping ~6 levels (optimization_barrier did not stop it at L = 576: 170 GiB).

Same arithmetic as lightcone_hmc_mosaic.make_lc_chunk's paint (NCHAN, TRACER_SPLIT) / paint_vjp_split: the per-level
weight is the production closure itself, picked by lax.switch.

Level inputs and cotangents share one buffer (fori_loop writes level i's cotangent into slot i); the per-level weight
is checkpointed; each deposit is differentiated wrt its position only. GRAVITY_SPLIT_RESULTS, "1 Gpc/h chunks".

    python proto_s3_paint_scan.py check  C B   numbers + timing vs production (C = 64 / 128)
    python proto_s3_paint_scan.py mem    C B   compile-time memory of the painting vs production
    python proto_s3_paint_scan.py membwd C B   compile-time memory of the whole chunk forward / backward
    python proto_s3_paint_scan.py run    C B   one chunk forward + backward on the GPU (platform allocator)
"""
import os
import sys

import numpy as onp

os.environ.setdefault("LH_IC", "fftfree")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

M, DT, DX = LH.M, LH.DT, LH.DX
assert LH.TRACER_SPLIT and LH.NCHAN, "S3 only"


def make(LC, T):
    R, CHR = LC["raw"], LC["CH"]["raw"]
    L = LC["L"]
    n = L ** 3
    BOXL = L * DX
    ch = min(n, 2 ** 21)
    NB, NGAL, NCHAN = LH.TRACER_NB, LH.NGAL, LH.NCHAN
    Bj = jnp.asarray(LH.TRACER_B, DT)
    D1 = float(T["D1"])
    Dt, at_ = jnp.asarray(T["D"], DT), jnp.asarray(T["a"], DT)
    OM = float(M.hc.QUIJOTE_COSMO_KWARGS["Omega_c"] + M.hc.QUIJOTE_COSMO_KWARGS["Omega_b"])
    cfg = M.A.load_collapse_config()
    sadd = {l: float(cfg[4][l]) / float(cfg[5]) for l in M.LEVELS}
    GHX = jnp.asarray([3.0 ** 0.5, -(3.0 ** 0.5)], DT)          # satellite nodes after the central one
    GHW = jnp.asarray([1.0 / 6.0, 1.0 / 6.0], DT)
    GH0W = 2.0 / 3.0
    dep = lambda pos, w: M.scatter_multi_scan(pos, w, L, BOXL, ch)[0].reshape((L,) * 3)
    dep_matter = lambda s, own: M.scatter_multi_scan(s, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
    O_s, _ = jax.eval_shape(CHR["prefix"], jax.ShapeDtypeStruct((L,) * 3, DT))
    groups = {}
    for il, l in enumerate(M.LEVELS):
        groups.setdefault(O_s[l].shape, []).append((il, l))
    groups = list(groups.values())

    def fog_factor(Dl):
        a = jnp.interp(Dl, Dt, at_)
        E = jnp.sqrt(OM / a ** 3 + 1.0 - OM)
        return E ** (0.3361 - 1.0) / a

    def wfun(grp):
        br = [lambda o, sa, own, _l=l: CHR["level_weight"](o, sa, own, _l) for _, l in grp]
        return lambda i, o, sa, own: jax.lax.switch(i, br, o, sa, own)

    def sgk(grp):                                            # FOG_ALPHA sadd_l, rounded as the production product
        return jnp.asarray([LH.FOG_ALPHA * sadd[l] for _, l in grp], DT)

    # ------------------------------------------------------------------ forward
    def paint(xl, pl, Dl, dL, own, obs):
        s, rh = R["pos_rsd"](xl, pl, Dl, obs)
        O, SA = R["prefix"](dL * (Dl / D1).reshape((L,) * 3))
        sf = fog_factor(Dl)
        Gc = jnp.zeros((NCHAN,) + (L,) * 3, DT)
        for grp in groups:
            wf, SG = wfun(grp), sgk(grp)
            xs = (jnp.arange(len(grp)), jnp.stack([O[l] for _, l in grp]), jnp.stack([SA[l] for _, l in grp]),
                  jnp.stack([Bj[:, il] for il, _ in grp]), SG)

            def body(Gc, x):
                i, o, sa, bl, sgl = x
                w = wf(i, o, sa, own).reshape(-1, 1)
                sg = sgl * sf[:, None]
                cen = dep(s, w)
                sat0 = GH0W * dep(s + (0.0 * sg) * rh, w)

                def node(acc, gxw):
                    gx, gw = gxw
                    return acc + gw * dep(s + (gx * sg) * rh, w), None
                sat, _ = jax.lax.scan(node, sat0, (GHX, GHW))
                Gc = Gc.at[:NB].add(bl[:, None, None, None] * cen[None]).at[NB:NGAL].add(bl[:, None, None, None] * sat[None])
                return Gc, None
            Gc, _ = jax.lax.scan(body, Gc, xs)
        if LH.TRACER_MAT:
            Gc = Gc.at[NGAL].set(dep_matter(s, own))
        return Gc

    # ------------------------------------------------------------------ adjoint
    def paint_vjp(xl, pl, Dl, dL, own, obs, gct, cvec):
        cv = jnp.asarray(cvec, DT)
        sc_all = jnp.einsum("j,jl->l", cv[:NB], Bj)
        ss_all = jnp.einsum("j,jl->l", cv[NB:NGAL], Bj)
        cm = cv[NGAL] if LH.TRACER_MAT else None
        (s, rh, sf), vjp_pos = jax.vjp(lambda a, b, c: R["pos_rsd"](a, b, c, obs) + (fog_factor(c),), xl, pl, Dl)
        def pre(d, D):                                        # the prefix, stacked per resolution group INSIDE the
            O, SA = R["prefix"](d * (D / D1).reshape((L,) * 3))  # checkpoint: no dict + stacked copy both live
            return [(jnp.stack([O[l] for _, l in grp]), jnp.stack([SA[l] for _, l in grp])) for grp in groups]
        OS, vjp_pre = jax.vjp(jax.checkpoint(pre), dL, Dl)
        gs, grh, gsf = jnp.zeros_like(s), jnp.zeros_like(rh), jnp.zeros_like(sf)
        gOS = []
        nx = jnp.concatenate([jnp.zeros(2, DT), GHX])        # central, then the 3 GH satellite nodes
        for grp, (Og, SAg) in zip(groups, OS):
            wf, SG = jax.checkpoint(wfun(grp)), sgk(grp)
            SC = jnp.stack([sc_all[il] for il, _ in grp])
            SS = jnp.stack([ss_all[il] for il, _ in grp])

            def body(i, c):
                # level i's prefix outputs are read from slot i and its cotangents written BACK INTO slot i: the
                # stacked inputs and outputs share one buffer (in-place dynamic_update_slice on the loop carry)
                Og, SAg, gs, grh, gsf = c
                o, sa, sgl = Og[i], SAg[i], SG[i]
                w, vjp_w = jax.vjp(lambda a_, b_: wf(i, a_, b_, own), o, sa)
                w = w.reshape(-1, 1)
                nk = jnp.concatenate([SC[i][None], SS[i][None] * GH0W, SS[i] * GHW])

                def node(c2, x2):
                    gs, grh, gsf, gw = c2
                    gx, k = x2
                    off = gx * (sgl * sf[:, None])
                    # the deposit's VJP wrt its POSITION only; d pos / d (s, rh, sf) applied by hand
                    _, vj = jax.vjp(lambda p_, w_: dep(p_, w_), s + off * rh, w)
                    gp, d = vj(gct * k)
                    return (gs + gp, grh + off * gp, gsf + jnp.sum(gp * rh, -1) * (gx * sgl), gw + d), None
                (gs, grh, gsf, gw), _ = jax.lax.scan(node, (gs, grh, gsf, jnp.zeros_like(w)), (nx, nk))
                go, gsa = vjp_w(gw.reshape(-1))
                return Og.at[i].set(go), SAg.at[i].set(gsa), gs, grh, gsf
            Og, SAg, gs, grh, gsf = jax.lax.fori_loop(0, len(grp), body, (Og, SAg, gs, grh, gsf))
            gOS.append((Og, SAg))
        if cm is not None:
            gs = gs + jax.vjp(lambda a: dep_matter(a, own), s)[1](cm * gct)[0]
        gdL, gDl_pre = vjp_pre(gOS)
        gxl, gpl, gDl = vjp_pos((gs, grh, gsf))
        return gxl, gpl, gDl + gDl_pre, gdL

    return paint, paint_vjp


def setup(C, B):
    cosmo = M.hc.build_cosmo()
    G = LH.light_global(C, cosmo, 2, 1)
    T = LH.LM.tables(cosmo, M)
    LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
    return LC, T, cosmo, G


if __name__ == "__main__":
    mode, C, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    LC, T, cosmo, G = setup(C, B)
    paint, paint_vjp = make(LC, T)
    R = LC["raw"]
    L = LC["L"]
    n = L ** 3
    key = jax.random.PRNGKey(777)
    if mode == "mem":
        S = lambda *s: jax.ShapeDtypeStruct(s, DT)
        v3, v1, grid, obs = S(n, 3), S(n), S(L, L, L), S(3)
        cv = S(len(LH.TRACER_C0))

        def rep(name, f, *a):
            ma = jax.jit(f).lower(*a).compile().memory_analysis()
            print(f"{name:34s} temp {ma.temp_size_in_bytes/2**30:7.2f} GiB  args {ma.argument_size_in_bytes/2**30:6.2f}  "
                  f"out {ma.output_size_in_bytes/2**30:6.2f}", flush=True)
        rep("paint fwd, production", lambda *a: R["paint"](*a, key), v3, v3, v1, grid, v1, obs)
        rep("paint fwd, scan prototype", paint, v3, v3, v1, grid, v1, obs)
        rep("paint_vjp, production", lambda xl, pl, Dl, dL, own, obs, g, c: R["paint_vjp"](xl, pl, Dl, dL, own, obs, key, g, c),
            v3, v3, v1, grid, v1, obs, grid, cv)
        rep("paint_vjp, scan prototype", paint_vjp, v3, v3, v1, grid, v1, obs, grid, cv)
    elif mode == "check":
        # realistic inputs: a periodic C^3 FFT 2LPT box windowed to L, the production lightcone dynamics
        Gg = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
        eps = jax.random.normal(jax.random.PRNGKey(0), Gg["shape"], DT)
        dL, p1, p2 = jax.jit(Gg["ics"])(eps)
        idx = (onp.arange(L) - B) % C
        win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
        dLw = win(dL)
        P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3)
        P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
        q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
        FL = jnp.zeros((LH.NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
        obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
        x, pi, st = jax.jit(R["dynamics_lc"])(P1, P2, FL, q, obs)
        xl, pl, Dl = st[0], st[1], st[2]
        g_ref = jax.jit(lambda *a: R["paint"](*a, key))(xl, pl, Dl, dLw, own, obs)
        g_new = jax.jit(paint)(xl, pl, Dl, dLw, own, obs)
        rel = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
        print(f"forward: max rel {rel(g_new, g_ref):.2e} (per channel max {max(rel(g_new[c], g_ref[c]) for c in range(LH.NCHAN)):.2e})")
        gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT)
        cv = jnp.asarray(LH.TRACER_C0, DT)
        a = jax.jit(lambda *z: R["paint_vjp"](*z[:6], key, *z[6:]))(xl, pl, Dl, dLw, own, obs, gct, cv)
        b = jax.jit(paint_vjp)(xl, pl, Dl, dLw, own, obs, gct, cv)
        for nm, u, v in zip(("gxl", "gpl", "gDl", "gdL"), b, a):
            print(f"adjoint {nm}: max rel {rel(u, v):.2e}  rms rel {float(jnp.sqrt(jnp.mean((u - v) ** 2) / jnp.mean(v ** 2))):.2e}")
        import time
        def tm(f, *a, rep=3):
            jax.block_until_ready(f(*a)); t = time.time()
            for _ in range(rep):
                o = f(*a)
            jax.block_until_ready(o); return 1e3 * (time.time() - t) / rep
        fp = jax.jit(lambda *a: R["paint"](*a, key)); fn = jax.jit(paint)
        vp = jax.jit(lambda *z: R["paint_vjp"](*z[:6], key, *z[6:])); vn = jax.jit(paint_vjp)
        print(f"time paint fwd: production {tm(fp, xl, pl, Dl, dLw, own, obs):.0f} ms  prototype {tm(fn, xl, pl, Dl, dLw, own, obs):.0f} ms")
        print(f"time paint vjp: production {tm(vp, xl, pl, Dl, dLw, own, obs, gct, cv):.0f} ms  prototype {tm(vn, xl, pl, Dl, dLw, own, obs, gct, cv):.0f} ms")
        # the noise floor: production against itself
        a2 = jax.jit(lambda *z: R["paint_vjp"](*z[:6], key, *z[6:]))(xl, pl, Dl, dLw, own, obs, gct, cv)
        print("floor (production vs itself):", " ".join(f"{nm} {rel(u, v):.1e}" for nm, u, v in zip(("gxl", "gpl", "gDl", "gdL"), a2, a)))


if __name__ == "__main__" and sys.argv[1] == "membwd":
    S = lambda *s, dt=DT: jax.ShapeDtypeStruct(s, dt)
    v3, v1, grid, obs = S(n, 3), S(n), S(L, L, L), S(3)
    FLs = S(LH.NP, LC["nwin"], LC["nwin"], LC["nwin"])
    cv = S(len(LH.TRACER_C0))
    growth_is = lambda q, a, b: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, q, a, b, M.A_INI))

    def chunk_bwd_proto(p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, cvec):
        gxl, gpl, gDl, gdL = paint_vjp(xl, pl, Dl, dL, own, obs, gct, cvec)
        xb0, pib0, gFL = R["back_lc"](x, pi, FL, (gxl, gpl, gDl, xl, Dl, tt, bb), obs)
        _, vjp_is = jax.vjp(lambda a, b: growth_is(q, a, b), p1, p2)
        gp1, gp2 = vjp_is((xb0, pib0))
        return gp1, gp2, gdL, gFL

    def chunk_fwd_proto(p1, p2, dL, FL, q, own, obs):
        x, pi, st = R["dynamics_lc"](p1, p2, FL, q, obs)
        xl, pl, Dl, tt, bb, found = st
        g = paint(xl, pl, Dl, dL, own, obs)
        m = M.scatter_multi_scan(xl, own.reshape(-1, 1), L, L * DX, min(n, 2 ** 21))[0].reshape((L,) * 3)
        return g, m, x, pi, xl, pl, Dl, tt, bb, jnp.sum(~found)

    def rep(name, f, *a):
        ma = jax.jit(f).lower(*a).compile().memory_analysis()
        tot = (ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2 ** 30
        print(f"{name:34s} temp {ma.temp_size_in_bytes/2**30:7.2f} GiB  args {ma.argument_size_in_bytes/2**30:6.2f}  "
              f"out {ma.output_size_in_bytes/2**30:6.2f}  sum {tot:6.2f}", flush=True)
    rep("chunk_bwd, scan prototype", chunk_bwd_proto, v3, v3, grid, FLs, v3, v3, v3, v3, v1, v1, S(n, dt=jnp.int32), grid, v3, v1, obs, cv)
    rep("chunk_fwd, scan prototype", chunk_fwd_proto, v3, v3, grid, FLs, v3, v1, obs)
    rep("chunk_bwd, production", lambda *a: R["chunk_bwd"](*a[:15], key, a[15]), v3, v3, grid, FLs, v3, v3, v3, v3, v1, v1,
        S(n, dt=jnp.int32), grid, v3, v1, obs, cv)
    rep("chunk_fwd, production", lambda *a: R["chunk_fwd"](*a, key), v3, v3, grid, FLs, v3, v1, obs)


if __name__ == "__main__" and sys.argv[1] == "run":
    import time
    growth_is = lambda q, a, b: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, q, a, b, M.A_INI))
    Gg = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
    eps = jax.random.normal(jax.random.PRNGKey(0), Gg["shape"], DT)
    dLg, p1g, p2g = jax.jit(Gg["ics"])(eps)
    idx = (onp.arange(L) - B) % C
    win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
    dLw = win(dLg)
    P1 = jnp.moveaxis(win(p1g), 0, -1).reshape(-1, 3)
    P2 = jnp.moveaxis(win(p2g), 0, -1).reshape(-1, 3)
    del dLg, p1g, p2g, eps, Gg
    q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
    FL = jnp.zeros((LH.NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
    obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
    cv = jnp.asarray(LH.TRACER_C0, DT)

    @jax.jit
    def fwd(p1, p2, dL, FL, q, own, obs):
        x, pi, st = R["dynamics_lc"](p1, p2, FL, q, obs)
        xl, pl, Dl, tt, bb, found = st
        return paint(xl, pl, Dl, dL, own, obs), x, pi, xl, pl, Dl, tt, bb, jnp.sum(~found)

    @jax.jit
    def bwd(p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, cvec):
        gxl, gpl, gDl, gdL = paint_vjp(xl, pl, Dl, dL, own, obs, gct, cvec)
        xb0, pib0, gFL = R["back_lc"](x, pi, FL, (gxl, gpl, gDl, xl, Dl, tt, bb), obs)
        _, vjp_is = jax.vjp(lambda a, b: growth_is(q, a, b), p1, p2)
        gp1, gp2 = vjp_is((xb0, pib0))
        return gp1, gp2, gdL, gFL

    stat = lambda: (jax.local_devices()[0].memory_stats() or {})
    for rep in range(2):
        t0 = time.time()
        out = fwd(P1, P2, dLw, FL, q, own, obs)
        jax.block_until_ready(out)
        t1 = time.time()
        gal = onp.asarray(out[0])                            # the galaxy channels go to the host, as the driver does
        cache = out[1:8]
        del out
        gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT) * 1e-3
        t2 = time.time()
        gb = bwd(P1, P2, dLw, FL, *cache, gct, q, own, obs, cv)
        jax.block_until_ready(gb)
        t3 = time.time()
        print(f"rep {rep}: forward {t1 - t0:.1f}s  backward {t3 - t2:.1f}s  finite {bool(jnp.all(jnp.isfinite(gb[0])))}  "
              f"peak {stat().get('peak_bytes_in_use', 0) / 2 ** 30:.1f} GiB of {stat().get('bytes_limit', 0) / 2 ** 30:.1f}",
              flush=True)
        del cache, gb
