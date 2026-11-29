"""Cosmological gas (Godunov grid, hyppm/fluid/godunov.py) + DM particles in BullFrog's D-time. 2026-11-21. FLUID_RESULTS sec 9.

Variables (comoving, D-time like the DM): rho = 1 + delta_gas (mean 1), momentum rho pi with pi = dx/dD [Mpc/h per unit D],
E = rho (pi^2 / 2 + e_hat), entropy rho s_hat. e_hat = e / (a^2 Ddot^2) is the specific internal energy in D units,
Ddot = dD/dt = D f H. With these the gas equations are

    standard Euler in (x, D) with pressure P_hat = (gamma - 1) rho e_hat      (the pressure acceleration is -grad P_hat / rho, exactly
                                                                              the physical -grad P / (a rho_phys) converted to D-time)
  + gravity and Hubble drag through BullFrog's kick, identical to the DM:   rho pi <- alpha rho pi + beta rho A      (E keeps e_hat)
  + a uniform background factor on e_hat (and s_hat) over [D1, D2]:          (a1 / a2)^(3 (gamma - 1)) (a1 Ddot1)^2 / (a2 Ddot2)^2
    = adiabatic cooling of unperturbed gas (e ~ a^-3(gamma-1)) times the change of the unit a^2 Ddot^2.
Linear limit: delta_g'' = ... + gamma P_hat0 k^2 delta_g, whose balance with gravity is k_J = a sqrt(4 pi G rho_m) / c_s -- the
standard comoving Jeans wavenumber (checked in investigations/gas_cosmo_gates.py G2).

Step (per BullFrog step n, constants alpha, beta, ddrift1, ddrift2 from diffpm.bullfrog):
    DM drift ddrift1 | gas: n_sub[n] Strang pairs over ddrift1 (+ background factor per pair)
    deposit DM (CIC) + gas cells -> delta_tot = f_c delta_c + f_g delta_g -> Poisson (prototype FFT, discrete operators) -> A
    DM kick | gas kick
    DM drift ddrift2 | gas: n_sub[n] pairs over ddrift2
The per-step substep counts are host-resolved (a schedule pass) and STATIC in the traced run; each BullFrog step is
checkpointed, each substep pair and each sweep inside it too.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from . import godunov as gd
from . import pressureless as pl

KB_OVER_MP = 8.2544e-3            # (km/s)^2 / K
MU = 0.59                         # mean molecular weight for temperatures (ionised primordial gas)


class GasSchedule(NamedTuple):
    alpha: tuple
    beta: tuple
    ddrift1: tuple
    ddrift2: tuple
    all_a: tuple
    all_D: tuple
    n_sub: tuple                  # Strang pairs per half drift, per BullFrog step
    bg1: tuple                    # per step: tuple of background factors, one per pair of the first half drift
    bg2: tuple                    # ... second half drift


def conv(cosmo, a):
    """a^2 Ddot^2 in (km/s)^2 / (Mpc/h)^2: e = e_hat * conv."""
    a = onp.asarray(a, float)
    D = cosmo.Dplus(a)
    return (a * D * cosmo.growth_rate(a) * 100.0 * cosmo.E(a)) ** 2


def ehat_from_T(cosmo, T, a, gamma=5.0 / 3.0, mu=MU):
    return T * KB_OVER_MP / (mu * (gamma - 1.0)) / conv(cosmo, a)


def T_from_ehat(cosmo, ehat, a, gamma=5.0 / 3.0, mu=MU):
    return ehat * conv(cosmo, a) * mu * (gamma - 1.0) / KB_OVER_MP


def bg_factor(cosmo, D1, D2, gamma=5.0 / 3.0):
    a1, a2 = cosmo.a_of_D(onp.asarray([D1, D2], float))
    return float((a1 / a2) ** (3 * (gamma - 1)) * conv(cosmo, a1) / conv(cosmo, a2))


def make_schedule(cosmo, a_ini, a_end, n_steps, n_sub, gamma=5.0 / 3.0):
    from diffpm import bullfrog as bf
    s = bf.schedule(cosmo, a_ini, a_end, n_steps)
    D = s["all_D"]
    n_sub = tuple(int(v) for v in (n_sub if hasattr(n_sub, "__len__") else [n_sub] * n_steps))
    bg1, bg2 = [], []
    for k in range(n_steps):
        Dm = D[k] + s["ddrift1"][k]
        e1 = onp.linspace(D[k], Dm, n_sub[k] + 1)
        e2 = onp.linspace(Dm, D[k + 1], n_sub[k] + 1)
        bg1.append(tuple(bg_factor(cosmo, e1[i], e1[i + 1], gamma) for i in range(n_sub[k])))
        bg2.append(tuple(bg_factor(cosmo, e2[i], e2[i + 1], gamma) for i in range(n_sub[k])))
    f = lambda v: tuple(float(x) for x in v)
    return GasSchedule(f(s["alpha"]), f(s["beta"]), f(s["ddrift1"]), f(s["ddrift2"]), f(s["all_a"]), f(D), n_sub,
                       tuple(bg1), tuple(bg2))


def _apply_bg(U, fac, hp):
    rho, v, P, s = gd.prim(U, hp)
    ke = 0.5 * rho * jnp.sum(v ** 2, 0)
    return U.at[4].set(ke + fac * (U[4] - ke)).at[5].set(fac * U[5])


PAIR_CHUNK = 8         # sec 20: drifts with >= 2 PAIR_CHUNK pairs scan over checkpointed chunks of this many pairs (0 = off)
PAIR_REMAT = True      # checkpoint each Strang pair inside a half drift. KEEP ON: without it the 256^3 gradient OOMs (80 GiB block)
                       # its input (godunov.SWEEP_ADJ): a pair then holds 6 states, and the remat cost a third forward pass.


def gas_drift(U, delta_D, n, bgs, hp, remat=None):
    """n Strang pairs over delta_D (each pair = 2 dt, dt = delta_D / (2 n)), background factor after each pair."""
    dt = delta_D / (2 * n)
    fac = jnp.asarray(bgs, U.dtype)

    def body(U, f):
        U = gd.strang_pair(U, jnp.asarray(dt, U.dtype), hp)
        cour = jax.lax.stop_gradient(dt * gd.max_signal(U, hp) / hp.dx)
        return _apply_bg(U, f, hp), cour

    remat = PAIR_REMAT if remat is None else remat
    b = jax.checkpoint(body) if remat else body
    n_ = fac.shape[0]
    if remat and PAIR_CHUNK and n_ >= 2 * PAIR_CHUNK:
        # sec 20: two-level checkpointing over the pairs of a long drift (fast winds: SIMBA's fitted theta needs many pairs per drift,
        # and a step's backward held every pair's input -- 81-119 GiB at 256^3). Exact; one extra pair recompute for long drifts only.
        nc = n_ // PAIR_CHUNK
        head = fac[:nc * PAIR_CHUNK].reshape((nc, PAIR_CHUNK) + fac.shape[1:])
        inner = jax.checkpoint(lambda U_, f_: jax.lax.scan(b, U_, f_))
        U, c = jax.lax.scan(inner, U, head)
        c = c.reshape(-1)
        if nc * PAIR_CHUNK < n_:
            U, c2 = jax.lax.scan(b, U, fac[nc * PAIR_CHUNK:])
            c = jnp.concatenate([c, c2])
        return U, c
    return jax.lax.scan(b, U, fac)


def gas_kick(U, A, al, be, hp):
    rho = jnp.maximum(U[0], gd.RHO_MIN)
    ke0 = 0.5 * jnp.sum(U[1:4] ** 2, 0) / rho
    m = al * U[1:4] + be * rho[None] * A
    ke1 = 0.5 * jnp.sum(m ** 2, 0) / rho
    return U.at[1:4].set(m).at[4].set(U[4] - ke0 + ke1)


def prolong(f, r):
    """coarse -> fine, piecewise constant (r^3 copies)."""
    for a in range(3):
        f = jnp.repeat(f, r, axis=f.ndim - 3 + a)
    return f


def restrict(f, r):
    """fine -> coarse block average = prolong^T / r^3 (so the gas feels exactly the force its prolonged density sources:
    momentum stays exact)."""
    sh = f.shape[:-3] + tuple(x for n in f.shape[-3:] for x in (n // r, r))
    return f.reshape(sh).mean(axis=tuple(range(f.ndim - 3 + 1, f.ndim - 3 + 6, 2)))


def _pgd_filter(phi, dx, kl, ks):
    """band-pass exp(-(k_l / k)^2 - (k / k_s)^2) of a periodic potential (the prototype's Poisson stand-in is FFT too)."""
    n = phi.shape
    kx = [2 * math.pi * onp.fft.fftfreq(m, dx) for m in n[:2]] + [2 * math.pi * onp.fft.rfftfreq(n[2], dx)]
    k2 = kx[0][:, None, None] ** 2 + kx[1][None, :, None] ** 2 + kx[2][None, None, :] ** 2
    k2[0, 0, 0] = 1.0
    F = onp.exp(-kl ** 2 / k2 - k2 / ks ** 2)
    F[0, 0, 0] = 0.0
    return jnp.fft.irfftn(jnp.fft.rfftn(phi) * jnp.asarray(F, phi.dtype), s=n).astype(phi.dtype)


def run(sched: GasSchedule, dx, shape, *, f_gas, x0=None, pi0=None, U0=None, gamma=5.0 / 3.0, limiter="vanleer", gas_r=1,
        gas_src="pc", feedback=None, fb_consts=None, omega_b=None, h=None, k0=0, theta=None):
    """DM particles (x0, pi0) and / or gas U0. f_gas = gas mass fraction. Returns dict(x, pi, U, courant per half drift)."""
    has_p, has_g = x0 is not None, U0 is not None
    assert has_p or has_g
    f_c = 1.0 - f_gas
    # gas_r > 1: the gas lives on a mesh gas_r times coarser than the force mesh (U0 of shape (6, *shape // gas_r)).
    # gas_src (how the coarse gas sources gravity and feels it on the force mesh), FLUID_RESULTS sec 10:
    #   "pc"      piecewise constant: rho_g,fine = P rho_g; force R A;
    #   "dmtrace" the gas follows the DM's sub-cell shape: rho_g,fine = P(rho_g) w, w = rho_c / P(R rho_c) (coarse-cell gas mass
    #             exact); force R(w A) -- the exact adjoint, so momentum stays exact.
    hp = gd.GodunovParams(shape=tuple(n // gas_r for n in shape), dx=dx * gas_r, gamma=gamma, limiter=limiter)
    x, pi, U = x0, pi0, U0
    cours = []

    def bf_step(k, x, pi, U, theta, cst, n):
        """one BullFrog step; cst = this step's constants (traced: al, be, d1, d2, bg1 (n,), bg2 (n,), sc), n = its Strang-pair
        count (static). k is traced (only the feedback's random stream uses it)."""
        dtype = (x if has_p else U).dtype
        c = lambda v: jnp.asarray(v, dtype)
        delta = jnp.zeros(shape, dtype)
        cour = []
        if has_p:
            x = x + c(cst["d1"]) * pi
            delta = delta + f_c * pl.density_contrast_particles(x, shape, dx)
        if has_g:
            U, c1 = gas_drift(U, cst["d1"], n, cst["bg1"], hp)
            cour.append(jnp.max(c1))
            if gas_r == 1:
                rg = U[0]
            elif gas_src == "dmtrace" and has_p:
                rc = 1.0 + pl.density_contrast_particles(x, shape, dx)
                Rc = prolong(restrict(rc, gas_r), gas_r)
                ok = Rc > 0
                wgt = jnp.where(ok, rc / jnp.where(ok, Rc, 1.0), 1.0)
                rg = prolong(U[0], gas_r) * wgt
            else:
                wgt = None
                rg = prolong(U[0], gas_r)
            delta = delta + f_gas * (rg - 1.0)
        phi = pl.poisson(delta, dx)
        A = pl.acceleration(phi, dx)
        if feedback is not None and (feedback.pgd_g > 0 or (theta is not None and "pgd_g" in theta)):
            g_pgd = theta["pgd_g"] if (theta is not None and "pgd_g" in theta) else feedback.pgd_g
            A = A + g_pgd * pl.acceleration(_pgd_filter(phi, dx, feedback.pgd_kl, feedback.pgd_ks), dx)   # sec 17
        if has_p:
            pi = c(cst["al"]) * pi + c(cst["be"]) * pl.cic_gather(A, x, dx)
            x = x + c(cst["d2"]) * pi
        dg = {}
        if has_g:
            if gas_r == 1:
                Ag = A
            elif gas_src == "dmtrace" and has_p:
                Ag = restrict(wgt[None] * A, gas_r)
            else:
                Ag = restrict(A, gas_r)
            U = gas_kick(U, Ag, c(cst["al"]), c(cst["be"]), hp)
            if feedback is not None:                             # stochastic thermal feedback (feedback.py), after the kick
                from . import feedback as fbm
                rt = (1.0 + delta) if gas_r == 1 else restrict(1.0 + delta, gas_r)   # total matter contrast (sec 15: BHs, host mass)
                U, dg = fbm.inject(U, k0 + k, cst["sc"], feedback, hp.dx, omega_b, h, gamma, rho_tot=rt, theta=theta)
            U, c2 = gas_drift(U, cst["d2"], n, cst["bg2"], hp)
            cour.append(jnp.max(c2))
        cmax = jnp.max(jnp.stack(cour)) if cour else jnp.zeros((), dtype)
        return x, pi, U, cmax, dg

    # Steps are grouped into runs of equal Strang-pair count; each run is ONE lax.scan over a checkpointed step with stacked
    # per-step constants, so one compiled body serves the whole run (sec 16: the unrolled loop compiled every step separately --
    # 20 min for the gradient at 32^3 x 8 steps). Single-step runs are called directly.
    dt_ = (x0 if has_p else U0).dtype
    nst = len(sched.alpha)

    def consts(k):
        d = dict(al=jnp.asarray(sched.alpha[k], dt_), be=jnp.asarray(sched.beta[k], dt_), d1=jnp.asarray(sched.ddrift1[k], dt_),
                 d2=jnp.asarray(sched.ddrift2[k], dt_), bg1=jnp.stack([jnp.asarray(v, dt_) for v in sched.bg1[k]]),
                 bg2=jnp.stack([jnp.asarray(v, dt_) for v in sched.bg2[k]]), k=jnp.asarray(k, jnp.int32))
        if feedback is not None:
            d["sc"] = jax.tree_util.tree_map(lambda v: jnp.asarray(v, dt_), fb_consts[k])
        return d

    groups, k = [], 0
    while k < nst:
        j = k
        while j + 1 < nst and sched.n_sub[j + 1] == sched.n_sub[k]:
            j += 1
        groups.append((k, j + 1))
        k = j + 1
    def do_group(ka, kb, x, pi, U, theta):
        cours, diags = [], []
        n = int(sched.n_sub[ka])
        _st = lambda x, pi, U, th, cst, n=n: bf_step(cst["k"], x, pi, U, th, cst, n)
        # STEP_REMAT (sec 19): checkpoint every step. Inside a CHUNK the chunk-level checkpoint already bounds memory, so the per-step
        # one adds a second recompute; it stays on for short (unchunked) runs
        _pol = jax.checkpoint_policies.save_only_these_names("cool_root") if SAVE_COOL_ROOT else None
        step = jax.checkpoint(_st, policy=_pol) if (STEP_REMAT or (kb - ka) < 2 * CHUNK) else _st   # theta: sub-grid params
        if kb - ka == 1:
            x, pi, U, ck, dg = step(x, pi, U, theta, consts(ka))
            cours.append(ck[None]); diags.append(jax.tree_util.tree_map(lambda v: v[None], dg))
        else:
            stacked = jax.tree_util.tree_map(lambda *v: jnp.stack(v), *[consts(k) for k in range(ka, kb)])

            def body(carry, cst, step=step):
                x, pi, U = carry
                x, pi, U, ck, dg = step(x, pi, U, theta, cst)
                return (x, pi, U), (ck, dg)
            L = kb - ka
            if L >= 2 * CHUNK:
                # two-level (sqrt) checkpointing (sec 17): an outer scan over chunks of CHUNK steps, each chunk a checkpointed inner scan --
                # the backward stores ~L / CHUNK carries instead of L (96 steps at 256^3: ~74 GB of per-step carries otherwise)
                nc = L // CHUNK
                head = jax.tree_util.tree_map(lambda v: v[:nc * CHUNK].reshape((nc, CHUNK) + v.shape[1:]), stacked)
                inner = jax.checkpoint(lambda carry, st: jax.lax.scan(body, carry, st))
                (x, pi, U), (ck, dg) = jax.lax.scan(inner, (x, pi, U), head)
                ck = ck.reshape(-1); dg = jax.tree_util.tree_map(lambda v: v.reshape((-1,) + v.shape[2:]), dg)
                cours.append(ck); diags.append(dg)
                if nc * CHUNK < L:
                    tail = jax.tree_util.tree_map(lambda v: v[nc * CHUNK:], stacked)
                    (x, pi, U), (ck, dg) = jax.lax.scan(body, (x, pi, U), tail)
                    cours.append(ck); diags.append(dg)
            else:
                (x, pi, U), (ck, dg) = jax.lax.scan(body, (x, pi, U), stacked)
                cours.append(ck); diags.append(dg)
        return x, pi, U, cours, diags

    # sec 20: consecutive SHORT groups (< 2 CHUNK steps: schedules whose pair count alternates step to step) are packed into checkpointed
    # segments of >= CHUNK steps. Without it the backward kept every short group's per-step carries for the whole run (~0.8 GB per step
    # at 256^3: 80-86 GiB for the SIMBA / Astrid fits' schedules). Exact.
    segs, cur, cl = [], [], 0
    for g in groups:
        if g[1] - g[0] >= 2 * CHUNK:
            if cur:
                segs.append(cur); cur, cl = [], 0
            segs.append([g])
        else:
            cur.append(g); cl += g[1] - g[0]
            if cl >= CHUNK:
                segs.append(cur); cur, cl = [], 0
    if cur:
        segs.append(cur)
    cours, diags = [], []
    for seg in segs:
        def run_seg(x, pi, U, theta, seg=seg):
            cs, ds = [], []
            for (ka, kb) in seg:
                x, pi, U, c_, d_ = do_group(ka, kb, x, pi, U, theta)
                cs += c_; ds += d_
            return x, pi, U, cs, ds
        short = sum(kb - ka for ka, kb in seg) < 2 * CHUNK or len(seg) > 1
        f = jax.checkpoint(run_seg) if (SEG_REMAT and short and len(segs) > 1) else run_seg
        x, pi, U, c_, d_ = f(x, pi, U, theta)
        cours += c_; diags += d_
    out = dict(x=x, pi=pi, U=U, courant=jnp.concatenate(cours))
    if feedback is not None:
        out["feedback"] = {kk: jnp.concatenate([d[kk] for d in diags]) for kk in diags[0]}
    return out


CHUNK = 8      # steps per checkpointed chunk in run's two-level checkpointing (sec 17)
STEP_REMAT = True   # per-step checkpoint inside a chunk (sec 19 profiles the alternative)
MONO_SCHED = False  # sec 20.8: running maximum of the resolved pair counts (more pairs, never fewer: fewer step groups)
SEG_REMAT = True    # sec 20: checkpointed segments of consecutive short step groups
SAVE_COOL_ROOT = True   # sec 19: the step checkpoint keeps the cooling bisection's (gradient-stopped) roots instead of re-running it


def _ladder(n):
    """round a Strang-pair count UP to the ~1.5x ladder 1, 2, 3, 4, 6, 8, 12, 16, 24, ... (sec 16): each distinct count is a separate
    compile in the schedule pass and breaks a scan run in `run`; strong winds produced dozens of distinct counts (a SIMBA-like fit
    spent > 20 min re-resolving). Costs <= 1.5x substeps."""
    k = 1
    while True:
        for c in (k, 3 * k // 2 if k >= 2 else k):
            if c >= n:
                return c
        k *= 2


def resolve_substeps(cosmo, a_ini, a_end, n_steps, dx, shape, *, f_gas, x0, pi0, U0, cfl=0.8, margin=1.25, gamma=5.0 / 3.0,
                     limiter="vanleer", gas_r=1, gas_src="pc", feedback=None, omega_b=None, h=None, pk=None):
    """host pass: advance step by step, choosing each step's pair count from the gas's max signal speed at its start (x margin,
    re-checked: a step whose realised Courant number exceeds cfl is redone with more pairs). Returns the schedule.
    ONE jitted step with the per-step constants as ARGUMENTS, compiled once per distinct pair count (the first version baked
    each step's constants into its trace: 48 compiles, 882 s for a 2.3 s forward -- sec 13)."""
    import functools
    n_list = []
    x, pi, U = x0, pi0, U0
    hp = gd.GodunovParams(shape=tuple(n // gas_r for n in shape), dx=dx * gas_r, gamma=gamma, limiter=limiter)
    sig = jax.jit(lambda U: gd.max_signal(U, hp))
    fbc = None
    if feedback is not None:
        from . import feedback as fbm
        if pk is None and feedback.sf_model == "coll":
            from diffpm.power import PowerSpectrum
            import os as _os
            pk = PowerSpectrum.load(_os.path.join(_os.path.dirname(__file__), "..", "..", "diffpm", "data",
                                                  "pk_quijote_fiducial_camb_cb.npz"))
        fbc = fbm.step_consts(cosmo, make_schedule(cosmo, a_ini, a_end, n_steps, 1, gamma), conv,
                              dx=(dx * gas_r if pk is not None else None), fp=feedback, pk=pk,
                              dx_cells_mpc=dx * gas_r, n_cells=shape[0] // gas_r)

    @functools.partial(jax.jit, static_argnames=("n",))
    def one_step(x, pi, U, al, be, d1, d2, bg1, bg2, sc, kk, n):
        one = GasSchedule((al,), (be,), (d1,), (d2,), (0.0, 0.0), (0.0, 0.0), (n,), (tuple(bg1[i] for i in range(n)),),
                          (tuple(bg2[i] for i in range(n)),))
        return run(one, dx, shape, f_gas=f_gas, x0=x, pi0=pi, U0=U, gamma=gamma, limiter=limiter, gas_r=gas_r, gas_src=gas_src,
                   feedback=feedback, fb_consts=((sc,) if feedback is not None else None), omega_b=omega_b, h=h, k0=kk)

    base = make_schedule(cosmo, a_ini, a_end, n_steps, 1, gamma)
    for k in range(n_steps):
        half = max(base.ddrift1[k], base.ddrift2[k])
        n = _ladder(max(1, int(math.ceil(margin * half * float(sig(U)) / (2 * cfl * hp.dx)))))
        while True:
            trial = make_schedule(cosmo, a_ini, a_end, n_steps, n_list + [n] + [1] * (n_steps - k - 1), gamma)
            f32 = lambda v: jnp.asarray(v, U.dtype)
            sc = (fbm.StepConsts(*[f32(v) for v in fbc[k]]) if feedback is not None else None)
            out = one_step(x, pi, U, f32(trial.alpha[k]), f32(trial.beta[k]), f32(trial.ddrift1[k]), f32(trial.ddrift2[k]),
                           f32(onp.asarray(trial.bg1[k])), f32(onp.asarray(trial.bg2[k])), sc, jnp.asarray(k, jnp.int32), n=n)
            cmax = float(out["courant"][0])
            if (math.isfinite(cmax) and cmax <= cfl) or n > 4096:
                break
            # a violated step can be NaN (a feedback event heats a cell mid-step, after n was chosen: sec 13): grow n then
            n = _ladder(int(math.ceil(n * cmax / cfl * 1.1)) if math.isfinite(cmax) else 4 * n)
        n_list.append(n)
        x, pi, U = out["x"], out["pi"], out["U"]
    if MONO_SCHED:                                                            # sec 20.8: non-decreasing pair counts -> few long step groups
        n_list = list(onp.maximum.accumulate(onp.asarray(n_list, int)))
    return make_schedule(cosmo, a_ini, a_end, n_steps, n_list, gamma), (x, pi, U)
