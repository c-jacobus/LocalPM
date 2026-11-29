"""Time-resolved thin-slab output of the SNAPSHOT forward (opt-in, SN_MOVIE=1; forward only; 2026-11-27, user: "render such an animation
with the forward evolution over cosmic time from a=0.01 to 1").

Installed by snapshot_overrides.apply() on top of its own replacements when SN_MOVIE=1 (default 0: nothing changes). Each tile deposits,
INSIDE its BullFrog step loop, the thin slab through the box centre (the cells n/2 - k .. n/2 + k - 1 along z, k = max(1, round(4 / dx)):
the same slab onion_forward.py saves) at every movie frame time that falls in the step: positions by the Hermite cubic of the light-cone
crossing (cross_weights / cross_comb on the step's end states), TSC in all three axes exactly as the matter paint (cell i centred at i dx,
mod-L window wrap, the window's OWNED = Lagrangian-core particles, weight 1), the z taps restricted to the slab cells. Frames before the
N-body start (a < A_INI) take the start displacement scaled in growth: x = q + (x0 - q) D(a) / D(A_INI). Frame epochs: SN_MOVIE_NF frames
geometric in a from SN_MOVIE_AMIN to the snapshot epoch (A_END).

The windows (frames, L, L) go to the host through jax.debug.callback, one call per tile, and are summed into the accumulator registered in
the shared module `onion_movie_state` (outside hyppm, so every tier's settings scope sees the same one): state.ACC = dict(arr=(NF, n, n)
float32, n=n_global_cells, seen=set(), lock=threading.Lock()). A tile is identified by its observer offset (the observer = box centre).
The last frame (a = A_END) equals the matter field's slab mean (gate: onion_forward.py prints it).
"""
import sys
import threading
import types

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.settings import ENV

STATE = sys.modules.setdefault("onion_movie_state", types.ModuleType("onion_movie_state"))
if not hasattr(STATE, "lock"):
    STATE.lock = threading.Lock()
    STATE.ACC = None

ON = ENV.get("SN_MOVIE", "0") == "1"
AMIN = float(ENV.get("SN_MOVIE_AMIN", 0.01))
NF = int(ENV.get("SN_MOVIE_NF", 600))
# (2026-11-29) SN_MOVIE_RXY = R (h^-1 Mpc, default 0 = everything): only tiles whose CORE meets the square |x|, |y| <= R about the box centre
# deposit frames (the rest skip the frame work AND the host transfer); for a movie of the inner R only. The first full-frame-rate run of the
# 2048 tier (1800 frames, every slab tile) did not finish its tile pass in 22 min (183 s without frames).
RXY = float(ENV.get("SN_MOVIE_RXY", 0.0))

# replacements on the snapshot chunk's source (after snapshot_overrides._REPL)
REPL = [
    ("    allD = jnp.asarray(onp.asarray(sched[\"all_D\"], dtype=onp.float64)[:NP + 1], DT)\n",
     "    allD = jnp.asarray(onp.asarray(sched[\"all_D\"], dtype=onp.float64)[:NP + 1], DT)\n"
     "    _MV = _movie_factory(L=L, B=B, C=C, DX=DX, allD=onp.asarray(sched[\"all_D\"], dtype=onp.float64)[:NP + 1], NP=NP, cosmo=cosmo,\n"
     "                         a_ini=M.A_INI, a_end=M.A_END, cw=cross_weights, cc=cross_comb, DT=DT)\n"),
    ("            return run(), None\n",
     "            _r = run()\n"
     "            return _r, _MV[\"step\"](x, pi, _r[0], _r[1], k, obs)\n"),
    ("        st = (x, pi, allD[NP] * _one, _one, jnp.full(x.shape[0], NP - 1, jnp.int32), jnp.ones(x.shape[0], bool))\n",
     "        st = (x, pi, allD[NP] * _one, _one, jnp.full(x.shape[0], NP - 1, jnp.int32), jnp.ones(x.shape[0], bool))\n"
     "        _MV[\"emit\"](UW, x0, q, obs)\n"
     "        UW = None\n"),
]


def frame_epochs(a_end):
    return onp.geomspace(AMIN, a_end, NF)


def _host_add(frames_steps, frames_pre, obs, inslab, info):
    """host side: sum one tile's slab windows into the accumulator at the tile's place."""
    if not bool(inslab):
        return
    A = STATE.ACC
    assert A is not None, "SN_MOVIE=1 but no accumulator registered (onion_movie_state.ACC)"
    n, L, DX = A["n"], info["L"], info["DX"]
    org = onp.rint(0.5 * n - onp.asarray(obs, onp.float64) / DX).astype(onp.int64)        # the window origin in global cells
    key = tuple(int(v) for v in org)
    with STATE.lock:
        if key in A["seen"]:                                                                 # a padded / repeated tile
            A["dup"] += 1
            return
        A["seen"].add(key)
    ix = (org[0] + onp.arange(L)) % n
    iy = (org[1] + onp.arange(L)) % n
    fs = onp.asarray(frames_steps).reshape(-1, L, L)
    fp = onp.asarray(frames_pre).reshape(-1, L, L)
    idx_s, idx_p = info["idx_steps"].reshape(-1), info["idx_pre"]
    arr = A["arr"]
    with STATE.lock:
        for j, f in enumerate(idx_p):
            arr[f, ix[:, None], iy[None, :]] += fp[j]
        for j, f in enumerate(idx_s):
            if f >= 0:
                arr[f, ix[:, None], iy[None, :]] += fs[j]
        A["tiles"] += 1


def factory(L, B, C, DX, allD, NP, cosmo, a_ini, a_end, cw, cc, DT):
    a_f = frame_epochs(a_end)
    Dp = lambda a: float(onp.asarray(cosmo.Dplus(onp.asarray([a], onp.float64))).reshape(-1)[0])
    scale = allD[NP] / Dp(a_end)
    D_f = onp.array([Dp(a) for a in a_f]) * scale
    D_f[-1] = allD[NP]
    rel0 = abs(Dp(a_ini) * scale / allD[0] - 1)
    assert rel0 < 1e-4, f"movie: D(a_ini) mismatch {rel0:.2e} (the schedule's D normalisation)"
    pre = onp.nonzero(D_f <= allD[0])[0]
    steps = [onp.nonzero((D_f > allD[k]) & (D_f <= allD[k + 1]))[0] for k in range(NP)]
    assert len(pre) + sum(len(s) for s in steps) == NF
    MM = max(1, max(len(s) for s in steps))
    idx = -onp.ones((NP, MM), onp.int64)
    tt = onp.zeros((NP, MM))
    for k, s in enumerate(steps):
        idx[k, :len(s)] = s
        tt[k, :len(s)] = (D_f[s] - allD[k]) / (allD[k + 1] - allD[k])
    kz = max(1, int(round(4.0 / DX)))
    W = int(min(L, 2 * kz + 2 * B + 4))                    # Lagrangian z planes kept (slab + B cells each side: the window's own reach)
    c1 = ((onp.arange(L) >= B) & (onp.arange(L) < B + C)).astype(onp.float32)
    own_xy = jnp.asarray(c1[:, None] * c1[None, :], DT)
    c1j = jnp.asarray(c1, DT)
    TT, VAL = jnp.asarray(tt, DT), jnp.asarray(idx >= 0, DT)
    RAT = jnp.asarray(D_f[pre] / allD[0], DT)
    allDj = jnp.asarray(allD, DT)
    info = dict(L=L, DX=DX, idx_steps=idx, idx_pre=pre)
    print(f"[movie] {NF} frames a = {a_f[0]:.4g} .. {a_end:.4g}: {len(pre)} before the N-body start (a < {a_ini:g}), up to {MM} per step "
          f"over {NP} steps; view |x|,|y| <= {RXY or 'all':} h^-1 Mpc; slab {2 * kz} cells = {2 * kz * DX:.2f} Mpc/h; {W} of {L} Lagrangian planes per tile", flush=True)
    OFF = jnp.asarray([-1, 0, 1], jnp.int32)

    def geom(obs):
        zc = jnp.rint(obs[2] / DX).astype(jnp.int32)
        inslab = (zc + kz > 0) & (zc - kz < L)
        z0 = jnp.clip(zc - kz - B - 2, 0, L - W)
        if RXY > 0:                                        # the view square about the box centre (window coordinates obs / DX) meets the core
            r = RXY / DX + 2.0
            for a in (0, 1):
                c = obs[a] / DX
                inslab = inslab & (c + r > B) & (c - r < B + C)
        return zc, inslab, z0

    def sub(a, z0):
        return jax.lax.dynamic_slice(a.reshape(L, L, L, 3), (jnp.int32(0), jnp.int32(0), z0, jnp.int32(0)), (L, L, W, 3)).reshape(-1, 3)

    def own_sub(z0):
        return (own_xy[:, :, None] * jax.lax.dynamic_slice(c1j, (z0,), (W,))[None, None, :]).reshape(-1)

    def deposit(P, w, zc):
        u = P / DX
        ic = jnp.round(u)
        d = u - ic
        Wt = jnp.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=-1)      # (m, 3 axes, 3 taps)
        base = ic.astype(jnp.int32)
        cz = jnp.mod(base[:, 2, None] + OFF[None, :], L)
        wz = jnp.sum(Wt[:, 2, :] * ((cz >= zc - kz) & (cz < zc + kz)), axis=-1) * w
        ix = jnp.mod(base[:, 0, None] + OFF[None, :], L)
        iy = jnp.mod(base[:, 1, None] + OFF[None, :], L)
        flat = (ix[:, :, None] * L + iy[:, None, :]).reshape(-1)
        val = (Wt[:, 0, :, None] * Wt[:, 1, None, :] * wz[:, None, None]).reshape(-1)
        return jnp.zeros(L * L, DT).at[flat].add(val) / (2 * kz)

    def step(x0, p0, x1, p1, k, obs):
        zc, inslab, z0 = geom(obs)
        dD = allDj[k + 1] - allDj[k]

        def run():
            xs0, ps0, xs1, ps1 = (sub(a, z0) for a in (x0, p0, x1, p1))
            w = own_sub(z0)

            def one(tv):
                t, v = tv

                def dep():
                    Wx = cw(jnp.full((xs0.shape[0],), t, DT), dD)[0]
                    return deposit(cc(Wx, xs0, ps0, xs1, ps1), w, zc)
                return jax.lax.cond(v > 0, dep, lambda: jnp.zeros(L * L, DT))      # padded frame slots: no work
            return jax.lax.map(one, (TT[k], VAL[k]))
        return jax.lax.cond(inslab, run, lambda: jnp.zeros((MM, L * L), DT))

    def emit(UW, x0, q, obs):
        zc, inslab, z0 = geom(obs)

        def run():
            xs, qs, w = sub(x0, z0), sub(q, z0), own_sub(z0)
            return jax.lax.map(lambda r: deposit(qs + (xs - qs) * r, w, zc), RAT)
        PRE = jax.lax.cond(inslab, run, lambda: jnp.zeros((len(pre), L * L), DT)) if len(pre) else jnp.zeros((0, L * L), DT)
        def send():                                        # only contributing tiles transfer their frames to the host
            jax.debug.callback(lambda a, b, o, s: _host_add(a, b, o, s, info), UW, PRE, obs, inslab)
        jax.lax.cond(inslab, send, lambda: None)

    return dict(step=step, emit=emit, info=info, a=a_f, D=D_f)
