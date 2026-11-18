"""A 2 Gpc/h-wide LIGHTCONE from the chunked split-gravity model, forward only, with the collapse
tracer, CURVED-SKY (radial) RSD and redshift evolution along the line of sight.

Geometry: a 2x2x1 mosaic of 1 Gpc/h chunks (`chunk_hmc_mosaic`: C = 512 core cells, B = 32 buffer,
dx = 1.953 Mpc/h -- the collapse tracer's calibrated resolution, HALO_SURROGATE sec 59), i.e.
2000 x 2000 x 1000 Mpc/h, observer at the lower-left corner of the x-y plane at mid-depth
(0, 0, 500). The farthest point is ~2870 Mpc/h away (z ~ 1.25).

What each particle carries into the observables:
* its LIGHTCONE state: the epoch at which its comoving distance from the observer equals the light
  shell's radius r(a) = eta(1) - eta(a). Within the bracketing step boundaries the position and
  momentum are interpolated linearly in D (BullFrog's time variable) and the crossing is solved by
  bisection against an exact r(D) table -- not a linearised r;
* RADIAL redshift-space displacement at that epoch, s = x + a D'(a) (pi . rhat) rhat
  (pi = dx/dD, so a D'(a) pi = v / (aH));
* radial Fingers-of-God: each level's velocity dispersion sigma_l as a per-particle Gaussian
  displacement ALONG rhat (a Monte-Carlo radial smear; the mosaic's grid-axis stencil cannot be
  radial);
* the collapse tracer evaluated on delta_L D(a_obs)/D(1): the halo levels cross the barrier with the
  amplitude of the epoch at which the particle is seen, so abundance evolves along the LOS. A
  non-evolved copy (the z = 0 tracer everywhere, what lightcone_hmc_collapse.py does) is painted too.

Commands (each stage caches to OUT):
  ics                     CPU: white noise -> delta_L, psi_1, psi_2 on the 1024x1024x512 grid + calibration
  longrange               GPU: per-step 2LPT densities (from the chunks' core-owned deposits) -> L0 potentials
  chunk CX CY             GPU: dynamics + lightcone selection + painting for one chunk (run 4 in parallel)
  assemble                overlap-add the chunks' local grids into global fields
  validate                RSD / growth / tracer checks -> JSON
  figure                  quarter-disk slices + validation panels
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

C = int(ENV.get("LC_C", 512))
B = int(ENV.get("LC_B", 32))
NP = int(ENV.get("LC_NP", 12))           # default 12 since 2026-10-15; lightcone_hmc_mosaic.pin_run syncs it
SEED = int(ENV.get("LC_SEED", 0))
OBS_ZF = float(ENV.get("LC_OBSZ", 0.5))
OUT = Path(ENV.get("LC_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_mosaic"))
REPO = Path(__file__).resolve().parents[2]
L = C + 2 * B
NCH = int(ENV.get("LC_NCH", 2))                  # chunks per in-plane axis
OBS = ENV.get("LC_OBS", "corner")                # corner (0, 0, z) | center
NX, NY, NZ = NCH * C, NCH * C, C


def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
    from hyppm.lightcone import chunk_hmc_mosaic as M
    M.N_P = NP
    return jax, jnp, M


def _setup(light=False):
    """light: only the step schedule and 2LPT source epochs (what a chunk needs), not make_global's
    global k-space arrays -- those are ~10 GB each on the device at 3072 x 3072 x 512."""
    jax, jnp, M = _jax()
    cosmo = M.hc.build_cosmo()
    if light or ENV.get("LC_LIGHT", "0") == "1":
        sched = M.schedule(cosmo, NP)
        a_tab = onp.geomspace(M.A_INI, M.A_END, 4000)
        D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
        src = []
        for n in range(NP):                         # as make_global: D_src = D_n + ddrift1_n
            Ds = float(sched["all_D"][n] + sched["ddrift1"][n])
            src.append((Ds, float(M.forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
        return jax, jnp, M, cosmo, dict(sched=sched, src=src)
    G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=NCH)
    return jax, jnp, M, cosmo, G


# hooks for other IC / long-range sources (lightcone_big.py): HOOK_LOAD(cx, cy) -> (p1 (L^3, 3),
# p2 (L^3, 3), dL (L, L, L) host); HOOK_FORCE(cx, cy) -> k -> F_L window (3, L, L, L)
HOOK_LOAD = None
HOOK_FORCE = None


def tables(cosmo, M):
    """a, D(a), r(a) = comoving distance light travels from a to 1, a D'(a), f(a)."""
    a = onp.geomspace(M.A_INI, 1.0, 6000)
    D = onp.asarray([float(cosmo.Dplus(v)) for v in a])
    aDp = onp.asarray([float(v * cosmo.Dplusda(v)) for v in a])
    d_eta = onp.asarray(M.driver.conformal_time_increments(cosmo, a))
    r = onp.concatenate([onp.cumsum(d_eta[::-1])[::-1], [0.0]])
    return dict(a=a, D=D, aDp=aDp, f=aDp / D, r=r, D1=float(cosmo.Dplus(1.0)))


def obs_global():
    if OBS == "center":
        return onp.array([0.5 * NX * DX(), 0.5 * NY * DX(), OBS_ZF * NZ * DX()])
    return onp.array([0.0, 0.0, OBS_ZF * NZ * DX()])


def DX():
    return 1000.0 / 512                       # chunk_hmc_mosaic.DX, the tracer's calibrated dx


# ============================================================================= stage 1: ICs (CPU)
def ics():
    ENV.setdefault("JAX_PLATFORMS", "cpu")
    jax, jnp, M, cosmo, G = _setup()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    eps = jax.random.normal(jax.random.PRNGKey(SEED), (NX, NY, NZ), M.DT)
    dL, p1, p2 = jax.jit(G["ics"])(eps)
    dL, p1, p2 = onp.asarray(dL), onp.asarray(p1), onp.asarray(p2)
    print(f"ICs {NX}x{NY}x{NZ} ({time.time()-t0:.0f}s)", flush=True)
    # ABSOLUTE calibration (CLAUDE.md READ FIRST): sigma_8 of the linear field against the SAME grid's
    # band-limited expectation from the cosmology's P(k) -- never a ratio to the mock itself
    pk = M.gf.load_pk()
    kx = 2 * onp.pi * onp.fft.fftfreq(NX, DX())
    kz = 2 * onp.pi * onp.fft.rfftfreq(NZ, DX())
    KX, KY, KZ = onp.meshgrid(kx, kx, kz, indexing="ij", sparse=True)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    wH = onp.full(K.shape, 2.0)
    wH[..., 0] = 1.0
    wH[..., -1] = 1.0
    V = NX * NY * NZ * DX() ** 3
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / V))
    dk = onp.fft.rfftn(dL)
    s8_meas = float(onp.sqrt((wH * onp.abs(dk) ** 2 * W8 ** 2).sum()) / (NX * NY * NZ))
    std, skew = float(dL.std()), float(((dL - dL.mean()) ** 3).mean() / dL.std() ** 3)
    print(f"[calib] sigma_8 measured {s8_meas:.4f}  expected (this grid, cosmology P(k)) {s8_exp:.4f}  "
          f"ratio {s8_meas/s8_exp:.4f}; std(delta_L) {std:.4f}, skew {skew:+.4f}", flush=True)
    assert 0.9 < s8_meas / s8_exp < 1.1 and 0.7 < s8_meas < 0.95, "linear field is miscalibrated"
    onp.save(OUT / "dL.npy", dL.astype(onp.float32))
    onp.save(OUT / "p1.npy", p1.astype(onp.float32))
    onp.save(OUT / "p2.npy", p2.astype(onp.float32))
    json.dump(dict(sigma8=s8_meas, sigma8_expected=s8_exp, std_dL=std, skew_dL=skew, seed=SEED,
                   shape=[NX, NY, NZ], dx=DX()), open(OUT / "ics.json", "w"), indent=1)
    print(f"saved ({time.time()-t0:.0f}s)", flush=True)


# ============================================================================= windows
def chunk_idx(cx, cy):
    ix = (cx * C - B + onp.arange(L)) % NX
    iy = (cy * C - B + onp.arange(L)) % NY
    iz = (-B + onp.arange(L)) % NZ
    return ix, iy, iz


def window(arr, cx, cy):
    """global (..., NX, NY, NZ) memmap -> (..., L, L, L), periodic."""
    ix, iy, iz = chunk_idx(cx, cy)
    a = onp.take(arr, ix, axis=-3)
    a = onp.take(a, iy, axis=-2)
    return onp.take(a, iz, axis=-1)


def fold_add(glob, loc, cx, cy):
    """overlap-ADD a local (L, L, L) grid into the global one (the adjoint of window). z is the
    single-chunk axis, so L > NZ: fold the z images first (no duplicate indices left)."""
    ix, iy, _ = chunk_idx(cx, cy)
    z = loc[:, :, B:B + NZ].copy()
    z[:, :, NZ - B:] += loc[:, :, :B]
    z[:, :, :B] += loc[:, :, B + NZ:]
    for gx, lx in _runs(ix):                  # contiguous runs of the periodic index: slice adds
        for gy, ly in _runs(iy):
            glob[gx, gy, :] += z[lx, ly, :]


def _runs(idx):
    """split a periodic index array (no duplicates) into (global slice, local slice) contiguous runs."""
    cut = onp.nonzero(onp.diff(idx) != 1)[0] + 1
    edges = onp.concatenate([[0], cut, [len(idx)]])
    return [(slice(int(idx[a]), int(idx[b - 1]) + 1), slice(int(a), int(b))) for a, b in zip(edges[:-1], edges[1:])]


def to_particles(p):                         # (3, L, L, L) -> (L^3, 3)
    return onp.ascontiguousarray(onp.moveaxis(p, 0, -1).reshape(-1, 3))


# ============================================================================= stage 2: long range
def longrange():
    jax, jnp, M, cosmo, G = _setup()
    CH = M.make_chunk(C, B, cosmo, G["sched"], G["src"])
    t0 = time.time()
    p1m, p2m = onp.load(OUT / "p1.npy", mmap_mode="r"), onp.load(OUT / "p2.npy", mmap_mode="r")
    W = {}
    for cx in range(NCH):
        for cy in range(NCH):
            W[(cx, cy)] = (to_particles(window(p1m, cx, cy)), to_particles(window(p2m, cx, cy)))
    print(f"windows loaded ({time.time()-t0:.0f}s)", flush=True)
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    BOXL = L * DX()
    ch = min(L ** 3, 2 ** 21)
    dep = jax.jit(lambda a, b, D, E, q, own: M.scatter_multi_scan(q + D * a + E * b, own.reshape(-1, 1), L, BOXL, ch)[0]
                  .reshape((L,) * 3))
    phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, DX(), F=4, alpha=1.8, order=5, n_v=2, n_dc=2))
    phis = []
    for k, (Ds, Es) in enumerate(G["src"]):
        dens = onp.zeros((NX, NY, NZ), onp.float32)
        for (cx, cy), (a, b) in W.items():
            d = onp.asarray(dep(jnp.asarray(a), jnp.asarray(b), Ds, Es, Q, OWN))
            fold_add(dens, d, cx, cy)
        dens -= 1.0
        phis.append(onp.asarray(phi(jnp.asarray(dens))))
        print(f"step {k}: D_src {Ds:.3f}  mean {dens.mean():+.2e} std {dens.std():.3f}  ({time.time()-t0:.0f}s)", flush=True)
    onp.save(OUT / "phi_L0.npy", onp.stack(phis).astype(onp.float32))
    print("saved phi_L0", onp.stack(phis).shape, flush=True)


# ============================================================================= stage 3: one chunk
def chunk(cx, cy):
    jax, jnp, M, cosmo, G = _setup(light=HOOK_LOAD is not None)
    CH = M.make_chunk(C, B, cosmo, G["sched"], G["src"])
    R = CH["raw"]
    T = tables(cosmo, M)
    t0 = time.time()
    if HOOK_LOAD is not None:
        p1, p2, dLw = HOOK_LOAD(cx, cy)
        p1, p2 = jnp.asarray(p1), jnp.asarray(p2)
    else:
        p1 = jnp.asarray(to_particles(window(onp.load(OUT / "p1.npy", mmap_mode="r"), cx, cy)))
        p2 = jnp.asarray(to_particles(window(onp.load(OUT / "p2.npy", mmap_mode="r"), cx, cy)))
        dLw = onp.ascontiguousarray(window(onp.load(OUT / "dL.npy", mmap_mode="r"), cx, cy))
        phis = onp.load(OUT / "phi_L0.npy")
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    off = onp.array([(cx * C - B) * DX(), (cy * C - B) * DX(), -B * DX()])
    obs = jnp.asarray(obs_global() - off, M.DT)             # observer in this chunk's local frame
    print(f"chunk ({cx},{cy}): windows loaded ({time.time()-t0:.0f}s); observer local {onp.asarray(obs)}", flush=True)

    # the long-range force window of step k: prolong the global L0 potential, cut the window with a
    # 2-cell halo, 4th-order gradient locally (the halo absorbs the stencil's wrap)
    ix, iy, iz = chunk_idx(cx, cy)
    H = 2
    ixh = jnp.asarray((cx * C - B - H + onp.arange(L + 2 * H)) % NX)
    iyh = jnp.asarray((cy * C - B - H + onp.arange(L + 2 * H)) % NY)
    izh = jnp.asarray((-B - H + onp.arange(L + 2 * H)) % NZ)

    @jax.jit
    def force_window(ph):
        fine = M.lr.prolong_lagrange(ph, 4, 5)
        w = jnp.take(jnp.take(jnp.take(fine, ixh, axis=0), iyh, axis=1), izh, axis=2)
        return -M.lr.grad4_fine(w, DX())[:, H:-H, H:-H, H:-H]           # = force_from_l0_potential, windowed

    HOOK_FORCE_FN = HOOK_FORCE(cx, cy) if HOOK_FORCE is not None else None
    step = jax.jit(lambda x, pi, F, c: R["step"](x, pi, F.astype(M.DT), c))
    Dt, rt = jnp.asarray(T["D"]), jnp.asarray(T["r"])

    @jax.jit
    def select(x0, p0, x1, p1_, D0, D1, xl, pl, Dl, found):
        """lightcone crossing in the bracket [D0, D1]: bisection on t in f(t) = |x(t)-obs| - r(D(t))."""
        def f(t):
            xt = x0 + (x1 - x0) * t[:, None]
            return jnp.linalg.norm(xt - obs, axis=-1) - jnp.interp(D0 + (D1 - D0) * t, Dt, rt)
        n = x0.shape[0]
        # the bracket's END is evaluated on x1 itself, not x0 + (x1 - x0) * 1: those differ by an ulp,
        # and a particle sitting on the shell at a boundary then read "not yet" at the end of one
        # bracket and "already past" at the start of the next -- never flagged (74 of 191M did).
        # A particle crosses in its FIRST bracket whose end is past the shell; if rounding already put
        # the start past it, the bisection returns t = 0.
        f1 = jnp.linalg.norm(x1 - obs, axis=-1) - jnp.interp(D1 + 0.0 * x1[:, 0], Dt, rt)
        cross = (~found) & (f1 >= 0)
        lo, hi = jnp.zeros(n, M.DT), jnp.ones(n, M.DT)

        def bis(_, lh):
            lo, hi = lh
            mid = 0.5 * (lo + hi)
            neg = f(mid) < 0
            return jnp.where(neg, mid, lo), jnp.where(neg, hi, mid)
        lo, hi = jax.lax.fori_loop(0, 20, bis, (lo, hi))
        t = 0.5 * (lo + hi)
        xl = jnp.where(cross[:, None], x0 + (x1 - x0) * t[:, None], xl)
        pl = jnp.where(cross[:, None], p0 + (p1_ - p0) * t[:, None], pl)
        Dl = jnp.where(cross, D0 + (D1 - D0) * t, Dl)
        return xl, pl, Dl, found | cross, jnp.sum(cross)

    x, pi = M.driver.initial_state(cosmo, Q, p1, p2, M.A_INI)
    x, pi = x.astype(M.DT), pi.astype(M.DT)
    del p1, p2
    n = x.shape[0]
    xl, pl = jnp.zeros_like(x), jnp.zeros_like(pi)
    Dl, found = jnp.zeros(n, M.DT), jnp.zeros(n, bool)
    allD = [float(v) for v in G["sched"]["all_D"]]
    t_dyn = time.time()
    for k in range(NP):
        F = HOOK_FORCE_FN(k) if HOOK_FORCE is not None else force_window(jnp.asarray(phis[k]))
        x_prev, pi_prev = x, pi
        x, pi = step(x, pi, F, tuple(float(v) for v in R["consts"][k]))
        del F
        xl, pl, Dl, found, nc = select(x_prev, pi_prev, x, pi, allD[k], allD[k + 1], xl, pl, Dl, found)
        del x_prev, pi_prev
        print(f"  step {k}: D {allD[k]:.3f}->{allD[k+1]:.3f}  crossed this bracket {int(nc):>10d}  "
              f"({time.time()-t_dyn:.0f}s)", flush=True)
    assert bool(jnp.all(found)), "some particles never crossed the light shell"
    t_dyn = time.time() - t_dyn
    x_final = x
    del pi, x, found

    # ---- observables at each particle's own epoch
    aDp_l = jnp.interp(Dl, Dt, jnp.asarray(T["aDp"]))
    rvec = xl - obs
    rn = jnp.linalg.norm(rvec, axis=-1, keepdims=True)
    rhat = rvec / jnp.clip(rn, 1e-6)
    s = xl + jnp.sum(pl * rhat, axis=-1, keepdims=True) * aDp_l[:, None] * rhat
    del rvec, rn, aDp_l
    BOXL = L * DX()
    ch = min(n, 2 ** 21)
    dep = jax.jit(lambda p, w: M.scatter_multi_scan(p, w.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3))
    grids = {}
    grids["m_lc_real"] = dep(xl, OWN)
    grids["m_lc_rsd"] = dep(s, OWN)
    grids["m_z0"] = dep(x_final, OWN)
    del x_final, Q
    g_evo = jnp.asarray(dLw) * (Dl / T["D1"]).reshape((L,) * 3).astype(M.DT)
    # a 0.5% subsample of owned particles for the per-particle RSD geometry check (taken now: pi is freed next)
    own_np = onp.asarray(OWN) > 0
    rng = onp.random.default_rng(7 + 10 * cx + cy)
    sel = onp.nonzero(own_np)[0]
    sel = onp.sort(rng.choice(sel, size=len(sel) // 200, replace=False))
    sub = {k_: onp.asarray(v)[sel] for k_, v in (("xl", xl), ("s", s), ("pl", pl), ("Dl", Dl))}
    del pl
    # the ladder prefix once, then one small jit per level (all ten weight arrays at once asked 22 GiB)
    pre = jax.jit(R["prefix"])
    lw = {l: jax.jit(lambda o, sa, own, _l=l: R["level_weight"](o, sa, own, _l)) for l in M.LEVELS}
    # radial FoG draw + offset + deposit in ONE jit: the displaced positions are never materialised
    dep_fog = jax.jit(lambda s_, rh, k_, sig, w: M.scatter_multi_scan(
        s_ + jax.random.normal(k_, (s_.shape[0], 1), M.DT) * sig * rh, w.reshape(-1, 1), L, BOXL, ch)[0]
        .reshape((L,) * 3))
    key = jax.random.PRNGKey(1000 + 10 * cx + cy)
    for tag, dLfield in (("evo", g_evo), ("z0", jnp.asarray(dLw))):
        O, SA = pre(dLfield)
        g_r = jnp.zeros((L,) * 3, M.DT)
        g_s = jnp.zeros((L,) * 3, M.DT)
        for l in M.LEVELS:
            w = lw[l](O[l], SA[l], OWN)
            g_r = g_r + dep(xl, w)
            g_s = g_s + dep_fog(s, rhat, jax.random.fold_in(key, l), R["sig_los"][l], w)   # radial FoG, per level
            del w
        grids[f"g_{tag}_real"], grids[f"g_{tag}_rsd"] = g_r, g_s
        del O, SA
    for k_, v in grids.items():
        onp.save(OUT / f"loc_{k_}_{cx}{cy}.npy", onp.asarray(v).astype(onp.float32))
    for k_ in ("xl", "s"):
        sub[k_] = sub[k_] + off                                           # global frame
    onp.savez(OUT / f"sub_{cx}{cy}.npz", **sub)
    Dlo = onp.asarray(Dl)[own_np]
    info = dict(cx=cx, cy=cy, n=int(n), n_owned=int(own_np.sum()), t_dyn=t_dyn, t_total=time.time() - t0,
                D_obs_minmax=[float(Dlo.min()), float(Dlo.max())],
                mass_lc=float(onp.asarray(grids["m_lc_real"]).sum()),
                g_evo_sum=float(onp.asarray(grids["g_evo_real"]).sum()),
                g_z0_sum=float(onp.asarray(grids["g_z0_real"]).sum()))
    json.dump(info, open(OUT / f"chunk_{cx}{cy}.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


# ============================================================================= stage 4: assemble
FIELDS = ["m_lc_real", "m_lc_rsd", "m_z0", "g_evo_real", "g_evo_rsd", "g_z0_real", "g_z0_rsd"]


def assemble():
    for f in FIELDS:
        glob = onp.zeros((NX, NY, NZ), onp.float32)
        for cx in range(NCH):
            for cy in range(NCH):
                fold_add(glob, onp.load(OUT / f"loc_{f}_{cx}{cy}.npy"), cx, cy)
        onp.save(OUT / f"glob_{f}.npy", glob)
        print(f, "sum", float(glob.sum(dtype=onp.float64)), "mean", float(glob.mean()), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ics":
        ics()
    elif cmd == "longrange":
        longrange()
    elif cmd == "chunk":
        chunk(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "assemble":
        assemble()
    else:
        from hyppm.lightcone import lightcone_mosaic_validate as V
        getattr(V, cmd)()
