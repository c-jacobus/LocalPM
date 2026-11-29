"""Snapshot (flat-sky, single-epoch) variant of the PRODUCTION lightcone forward, applied at RUNTIME -- no
production file is modified (SNAPSHOT_HALO_MAP.md, 2026-10-05). Use through `investigations/snapshot_halo_map.py`.

What changes, and only this:
  1. the epoch: every particle is observed at the final state, a_end = A_SNAP (no light-shell crossing);
  2. the line of sight: a fixed axis (flat sky, LOS_AX), not radial from an observer;
  3. the adjoint: the painted field's cotangent enters at the final state (the epoch does not depend on the
     particle, so there is no implicit crossing-time term);
  4. the cosmology: Abacus c000 for the dynamics / growth / FoG epoch factor, and the FFT-free ICs' amplitude scaled by
     s = sigma8_Abacus / sigma8_Quijote (measured: P_Abacus / P_Quijote = s^2 within +-0.5% at k = 0.005-1.6 h/Mpc,
     so the Quijote-fitted IC stencils are kept and only their amplitude changes; quadratic 2LPT pieces follow
     because the white noise itself is scaled).
Everything else -- the split-gravity mosaic, BullFrog steps, the FFT-free IC chain, the PRODUCTION halo tracer
(collapse ladder, central / satellite channels, O_1, hod shape) and its adjoint, the driver's MAP method -- is the
production code, unchanged. The snapshot chunk is built from `make_lc_chunk`'s own source by three asserted
replacements, so a change to the production function breaks this loudly instead of silently diverging.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import inspect
import os

ABACUS_C000 = dict(h=0.6736, Omega_b=0.02237 / 0.6736 ** 2, Omega_c=(0.12 + 0.0006442) / 0.6736 ** 2,
                   n_s=0.9649, sigma8=0.8079)
A_SNAP = float(ENV.get("SN_A", 1.0 / 1.5))
LOS_AX = int(ENV.get("SN_LOS", 2))

_REPL = [
    # 1. no light-shell selection inside the step loop (2026-11-16: two step forms now -- with and without the per-step field cache) ...
    ("                    return (x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)), uw\n",
     "                    return (x1, pi1, st), uw\n"),
    ("                return x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)\n",
     "                return x1, pi1, st\n"),
    # (2026-11-21) the LH_PP_CACHE step form (the step's pair acceleration as the scan output)
    ("                    return (x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)), app\n",
     "                    return (x1, pi1, st), app\n"),
    # ... and every particle 'observed' at the final state (the scan's second output is the field cache or None; kept as is).
    # The chunk-wise stop must be OFF in a snapshot (apply() sets LH.LC_STOP = False: nothing ever "crosses").
    ("""        (x, pi, st), UW = jax.lax.scan(body, (x0, pi0, st0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)))
""",
     """        (x, pi, st), UW = jax.lax.scan(body, (x0, pi0, st0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)))
        _one = jnp.ones(x.shape[0], DT)                 # SNAPSHOT: the final state at a_end for every particle
        st = (x, pi, allD[NP] * _one, _one, jnp.full(x.shape[0], NP - 1, jnp.int32), jnp.ones(x.shape[0], bool))
"""),
    # 2. flat-sky RSD along a fixed axis
    ("""        rv = xl - obs
        rh = rv / jnp.clip(jnp.linalg.norm(rv, axis=-1, keepdims=True), 1e-6)
        s = xl + jnp.sum(pl * rh, -1, keepdims=True) * interp_D(Dl, aDpt)[:, None] * rh
        return s, rh""",
     """        rh = jnp.zeros_like(xl).at[:, _LOS_AX].set(1.0)     # SNAPSHOT: flat sky, fixed line of sight
        s = xl + jnp.sum(pl * rh, -1, keepdims=True) * interp_D(Dl, aDpt)[:, None] * rh
        return s, rh"""),
    # 3. the adjoint: the final-state cotangent is the reverse scan's initial carry; no crossing injections
    #    (the per-step rh / rp recompute above this block stays: its values are then unused)
    ("""            # the crossing injections of bracket k: its END (boundary k + 1) and START (boundary k)
            m = (bb == k).astype(DT)
            jx0, jp0, jx1, jp1 = crossing_vjp(gxl, gpl, gDl, x0, pi0, x, pi, rh, rp, tt, allD[k + 1] - allD[k])
            m3 = m[:, None]
            xb, pib = xb + m3 * jx1, pib + m3 * jp1
            pib1 = pib + d2 * xb""",
     """            pib1 = pib + d2 * xb"""),
    ("""            xb0, pib0 = xb_mid + m3 * jx0, al * pib1 + d1 * xb_mid + m3 * jp0""",
     """            xb0, pib0 = xb_mid, al * pib1 + d1 * xb_mid"""),
    # the painted cotangent enters at the final state (the carry starts at gxl, gpl); 2026-11-16: the carry also holds the PGD gain's g0
    ("""        (_, _, xb, pib, ga, gb, gpg), gF = jax.lax.scan(body, (x, pi, z, z, zg, zg, g0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)),
                                                        reverse=True)""",
     """        (_, _, xb, pib, ga, gb, gpg), gF = jax.lax.scan(body, (x, pi, gxl, gpl, zg, zg, g0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)),
                                                        reverse=True)"""),
    ("def make_lc_chunk(", "def make_snapshot_chunk("),
]

_APPLIED = {}


def apply():
    """Install the snapshot forward, the Abacus cosmology and the IC amplitude scale. Idempotent; call BEFORE
    the driver builds the model."""
    if _APPLIED:
        return _APPLIED
    from hyppm.inference import heft_common as hc
    from hyppm.lightcone import chunk_hmc_mosaic as M
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    s_amp = ABACUS_C000["sigma8"] / float(hc.QUIJOTE_COSMO_KWARGS["sigma8"])
    q_before = dict(hc.QUIJOTE_COSMO_KWARGS)
    hc.QUIJOTE_COSMO_KWARGS.update(ABACUS_C000)            # build_cosmo() and the FoG epoch factor read this dict
    M.A_END = A_SNAP                                       # BullFrog schedule and source epochs end at the snapshot
    LH.LC_STOP = False                                     # (2026-11-16) no chunk-wise stop: every step runs, nothing 'crosses'
    src = inspect.getsource(LH.make_lc_chunk)
    for old, new in _REPL:
        assert src.count(old) == 1, f"snapshot_overrides: production make_lc_chunk changed; cannot find:\n{old[:200]}"
        src = src.replace(old, new)
    ns = dict(vars(LH)); ns["_LOS_AX"] = LOS_AX
    if ENV.get("SN_MOVIE", "0") == "1":                    # (2026-11-27, opt-in) time-resolved thin-slab frames: hyppm/lightcone/movie_overrides.py
        from hyppm.lightcone import movie_overrides as MO
        for old, new in MO.REPL:
            assert src.count(old) == 1, f"movie_overrides: cannot find:\n{old[:200]}"
            src = src.replace(old, new)
        ns["_movie_factory"] = MO.factory
    exec(compile(src, "<snapshot make_lc_chunk>", "exec"), ns)
    LH.make_lc_chunk = ns["make_snapshot_chunk"]
    make0 = FIC.make

    def make_scaled(*a, **k):
        d = make0(*a, **k)
        f0, gw0, gwd0, ad0 = d["forward"], d["group_windows"], d["group_windows_dev"], d["adjoint"]
        d = dict(d)
        sc = lambda eps: None if eps is None else s_amp * eps       # the reverse path passes eps=None (windows from the cache)
        d["forward"] = lambda eps, *aa, **kk: f0(sc(eps), *aa, **kk)
        d["group_windows"] = lambda eps, i, c: gw0(sc(eps), i, c)
        d["group_windows_dev"] = lambda eps, i, c: gwd0(sc(eps), i, c)

        def adj(eps, gouts, cache, device=False, extra=None):
            # extra (the lptbc / long-range coarse-field cotangents) are w.r.t. fields of s_amp * eps: the same chain rule
            return s_amp * ad0(sc(eps), gouts, cache, device=device, extra=extra)
        d["adjoint"] = adj
        return d
    FIC.make = make_scaled
    _APPLIED.update(s_amp=s_amp, a_snap=A_SNAP, los=LOS_AX, cosmo=dict(ABACUS_C000), quijote=q_before)
    print(f"[snapshot] installed: a_end {A_SNAP:.4f} (z = {1 / A_SNAP - 1:.3f}), flat-sky LOS axis {LOS_AX}, Abacus c000 "
          f"cosmology, FFT-free IC amplitude x {s_amp:.4f}", flush=True)
    return _APPLIED
