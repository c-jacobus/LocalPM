"""Particle-mesh hydrodynamics (HPM / PIC-style), stage 2 option D of documentation/FLUID_RESULTS.md sec 7. 2026-11-21.

Gas = particles carrying mass m, velocity v and SPECIFIC internal energy u. Pressure lives on the static force mesh, built and
read back with the same CIC deposit / gather as gravity. Per rate evaluation:

    deposit (ONE pass, 5 channels):     rho = CIC(m) / dV,  p = CIC(m v) / dV,  e = CIC(m u) / dV
    on the mesh (local stencils):       w = p / rho  (mass-weighted cell velocity),   P = (gamma - 1) e
                                        theta = div_c w  (central differences)
                                        q = rho (c2 (dx theta)^2 + c1 c_s dx |theta|)  where theta < 0, else 0   (artificial viscosity)
                                        Pi = P + q
                                        g = -grad_c Pi / rho                 (acceleration)
    gather (the adjoint of the deposit's weights):   a_i = g(x_i),
                                        du_i/dt = -(gamma - 1) u_i theta(x_i) - (q / rho)(x_i) theta(x_i)
                                        (adiabatic work PER PARTICLE -- a per-cell -(P / rho) theta drove cold particles sharing a cell
                                        with hot gas to u < 0; viscous heating per unit mass, >= 0)

Conservation (continuous time, periodic box): with grad_c / div_c central and the gather the transpose of the deposit,
    sum_i m_i v_i . a_i + sum_i m_i du_i/dt = dV sum_cells (-w . grad_c Pi - Pi div_c w) = 0     EXACTLY (summation by parts)
    sum_i m_i a_i = -dV sum_{cells with mass} grad_c Pi = 0 except through cells with rho = 0 (vacuum next to gas).
Total energy (kinetic + thermal, + potential when gravity is on) is therefore conserved by the spatial operator; the time
integrator (below) is second order. In the cold limit (u = 0) the particles are exactly the N-body: the stage-1 cold fluid is free.
Shocks: the viscous pressure q stops interpenetration at the mesh scale and its work heats the gas; the Rankine-Hugoniot jumps
follow from energy conservation, not from a Riemann solver.

Time integration ("kdk"): kick-drift-kick with one rate evaluation per step, the SPH-style predictor for the velocity-dependent
rates:
    v_h = v + a_n dt/2,   u_h = u + h_n dt/2,   x' = x + v_h dt,
    (a', h') = rates(x', v_h + a_n dt/2, u_h + h_n dt/2),   v' = v_h + a' dt/2,   u' = u_h + h' dt/2
The rates (a', h') are carried to the next step. Fixed per-step dt array (scan, jit / reverse-mode safe, jax.checkpoint per step:
memory = the carry per step); `cfl_dt` gives the CFL estimate and each step returns its Courant number for a posteriori refusal.

Mesh layout (2026-11-21, measured): STAGGERED (MAC): velocities / accelerations on cell faces, compact D+ / D- pair -- see `rates`.
The collocated central-difference version rang at the grid scale (its gradient has a 2-cell null mode).
Performance design: each set of CIC taps (cell + 3 face sets) is computed ONCE per rate evaluation and shared by its deposit and
its gather; the mesh part is a handful of rolls. Positions in a box of shape * dx, periodic.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

RHO_FLOOR = 1e-30


def _sdiv(a, b):
    """a / b where b > 0, else 0 -- with the double-where so the gradient is finite at vacuum cells / faces."""
    ok = b > 0
    return jnp.where(ok, a / jnp.where(ok, b, 1.0), 0.0)


def smooth121(f, n, ndim_axes=(0, 1, 2)):
    """n passes of the separable [1, 2, 1] / 4 filter (symmetric, periodic, mass-preserving): ~Gaussian, sigma = sqrt(n / 2) cells."""
    for _ in range(n):
        for a in ndim_axes:
            if f.shape[a] > 1:
                f = 0.25 * (jnp.roll(f, 1, axis=a) + 2.0 * f + jnp.roll(f, -1, axis=a))
    return f


class HydroParams(NamedTuple):
    shape: tuple
    dx: float
    gamma: float = 5.0 / 3.0
    c1: float = 0.5          # linear (Landshoff) viscosity coefficient
    c2: float = 2.0          # quadratic (von Neumann-Richtmyer) coefficient
    u_floor: float = 0.0
    smooth: int = 0          # [1,2,1] passes on the pressure Pi (force) and, as its adjoint, on theta (heating): the pressure
                             # smoothing scale (sigma = sqrt(smooth / 2) cells). Default 0: measured WORSE on Sod and Sedov
                             # (wider shocks; with smoothed theta the viscous heating can turn negative) -- FLUID_RESULTS sec 8
    blend: float = 0.0       # PIC-FLIP blend per step: v <- (1 - blend) v + blend * (mesh velocity at the particle); the removed
                             # kinetic energy goes into u (energy exact), momentum exact (gather = adjoint of deposit)


def _cic_taps(x, shape, dx):
    g = x / dx
    i0f = jnp.floor(g)
    f = g - i0f
    i0 = i0f.astype(jnp.int32)
    n = jnp.asarray(shape, jnp.int32)
    lin, wts = [], []
    for c in range(8):
        o = ((c >> 2) & 1, (c >> 1) & 1, c & 1)
        ia = [jnp.mod(i0[:, a] + o[a], n[a]) for a in range(3)]
        lin.append((ia[0] * shape[1] + ia[1]) * shape[2] + ia[2])
        wts.append((f[:, 0] if o[0] else 1 - f[:, 0]) * (f[:, 1] if o[1] else 1 - f[:, 1]) * (f[:, 2] if o[2] else 1 - f[:, 2]))
    return jnp.stack(lin, 1), jnp.stack(wts, 1)                  # (N, 8) int32, (N, 8)


def _deposit(lin, wts, chan, ncell):
    """chan (N, C) -> (C, ncell)"""
    vals = (wts[:, :, None] * chan[:, None, :]).reshape(-1, chan.shape[1])
    out = jnp.zeros((ncell, chan.shape[1]), chan.dtype).at[lin.reshape(-1)].add(vals)
    return out.T


def _gather(lin, wts, mesh):
    """mesh (C, ncell) -> (N, C)"""
    return jnp.einsum("nk,nkc->nc", wts, mesh.T[lin], precision=jax.lax.Precision.HIGHEST)


def _grad(f, dx, a):
    return (jnp.roll(f, -1, axis=a) - jnp.roll(f, 1, axis=a)) / (2 * dx)


def mesh_fields(x, v, u, m, hp: HydroParams):
    """collocated deposit (diagnostics): (lin, wts, M (5, *shape) = rho, rho w (3), rho u)."""
    lin, wts = _cic_taps(x, hp.shape, hp.dx)
    ncell = math.prod(hp.shape)
    chan = jnp.concatenate([m[:, None], m[:, None] * v, (m * u)[:, None]], axis=1)
    M = _deposit(lin, wts, chan, ncell).reshape((5,) + tuple(hp.shape)) / hp.dx ** 3
    return lin, wts, M


def _shift(x, a, dx):
    """positions shifted so that CIC on the shifted positions assigns to the FACE grid (face i + 1/2 along axis a -> index i)."""
    return x - jnp.zeros_like(x).at[:, a].set(0.5 * dx)


def rates(x, v, u, m, hp: HydroParams, extra_accel_mesh=None, stagger=True):
    """-> a (N, 3), du/dt (N,), signal-speed max (no gradient), mesh dict.

    stagger=True (default, MAC layout): rho and e on cells; momentum and mass also deposited on the FACES of each axis (CIC on
    half-cell-shifted positions); w_a = p_a / rho_a on faces; theta = sum_a D-_a w_a (compact backward difference, cell);
    g_a = -D+_a Pi / rho_a on faces, gathered with the same face weights. D+ and -D- are adjoint, so the energy identity is
    exact; the compact pair has no grid-scale null mode.
    stagger=False: collocated central differences (REJECTED: the 2-cell checkerboard of Pi is in the null space of the central
    gradient and rings undamped, FLUID_RESULTS sec 8)."""
    shape, dx = tuple(hp.shape), hp.dx
    ncell = math.prod(shape)
    dV = dx ** 3
    lin, wts = _cic_taps(x, shape, dx)
    Mc = _deposit(lin, wts, jnp.stack([m, m * u], 1), ncell).reshape((2,) + shape) / dV
    rho = Mc[0]
    rs = rho
    P = (hp.gamma - 1.0) * jnp.maximum(Mc[1], 0.0)
    cs = jnp.sqrt(jnp.maximum(hp.gamma * _sdiv(P, rs), 1e-30))         # floored: sqrt'(0) would put NaN into the gradient
    if stagger:
        ftaps, rf, wf = [], [], []
        for a in range(3):
            la, wa = _cic_taps(_shift(x, a, dx), shape, dx)
            Mf = _deposit(la, wa, jnp.stack([m, m * v[:, a]], 1), ncell).reshape((2,) + shape) / dV
            ftaps.append((la, wa)); rf.append(Mf[0]); wf.append(_sdiv(Mf[1], Mf[0]))
        theta = sum((wf[a] - jnp.roll(wf[a], 1, axis=a)) / dx for a in range(3))
    else:
        M = _deposit(lin, wts, m[:, None] * v, ncell).reshape((3,) + shape) / dV
        wc = _sdiv(M, rs)
        theta = sum(_grad(wc[a], dx, a) for a in range(3))
    comp = jnp.minimum(theta, 0.0) * dx                          # velocity jump across a cell in compression (<= 0)
    q = rho * (hp.c2 * comp ** 2 - hp.c1 * cs * comp)
    Pi = P + q
    if hp.smooth:
        PiS, thetaS = smooth121(Pi, hp.smooth), smooth121(theta, hp.smooth)
    else:
        PiS, thetaS = Pi, theta
    # heating, split so every particle's u stays >= 0 (FLUID_RESULTS sec 8): adiabatic part PER PARTICLE,
    # du_i = -(gamma - 1) u_i theta(x_i) -- sum_i m_i (gamma - 1) u_i theta(x_i) = sum_cells P theta dV by the deposit / gather
    # adjoint, so the energy identity is unchanged; viscous part per unit mass, -(q / rho) theta >= 0.
    hq = -_sdiv(q, rs) * thetaS
    if stagger:
        acc = []
        for a in range(3):
            ga = -_sdiv(jnp.roll(PiS, -1, axis=a) - PiS, dx * rf[a])
            if extra_accel_mesh is not None:
                ga = ga + extra_accel_mesh[a]
            la, wa = ftaps[a]
            acc.append(_gather(la, wa, ga.reshape(1, -1))[:, 0])
        A = jnp.stack(acc, 1)
        TH = _gather(lin, wts, jnp.stack([thetaS, hq]).reshape(2, -1))
        du = -(hp.gamma - 1.0) * u * TH[:, 0] + TH[:, 1]
        vmesh = jnp.stack([_gather(*ftaps[a], wf[a].reshape(1, -1))[:, 0] for a in range(3)], 1)
        wmag = jnp.sqrt(sum(wf[a] ** 2 for a in range(3)))
    else:
        g = jnp.stack([-_sdiv(_grad(Pi, dx, a), rs) for a in range(3)])
        if extra_accel_mesh is not None:
            g = g + extra_accel_mesh
        G = _gather(lin, wts, jnp.concatenate([g, thetaS[None], hq[None]]).reshape(5, -1))
        A, du = G[:, :3], -(hp.gamma - 1.0) * u * G[:, 3] + G[:, 4]
        wmag = jnp.sqrt(jnp.sum(wc ** 2, 0))
        vmesh = _gather(lin, wts, wc.reshape(3, -1))
    sig = jax.lax.stop_gradient(jnp.max(jnp.where(rho > 0, cs + wmag, 0.0)))
    return A, du, sig, dict(rho=rho, P=P, q=q, theta=theta, vmesh=vmesh)


def cfl_dt(x, v, u, m, hp: HydroParams, cfl=0.3):
    _, _, sig, _ = rates(x, v, u, m, hp)
    vmax = jnp.max(jnp.abs(v))
    return float(cfl * hp.dx / (float(sig) + float(vmax) + 1e-30))


def _wrap(x, hp):
    L = jnp.asarray(hp.shape, x.dtype) * hp.dx
    return jnp.mod(x, L)


def init_carry(x, v, u, m, hp: HydroParams):
    a0, h0, _, _ = rates(x, v, u, m, hp)
    return (x, v, u, a0, h0)


def make_step(m, hp: HydroParams):
    """one KDK step: (carry, dt) -> (carry, Courant number). carry = (x, v, u, a, h)."""

    def step(carry, dt):
        x, v, u, a, h = carry
        vh = v + 0.5 * dt * a
        uh = jnp.maximum(u + 0.5 * dt * h, hp.u_floor)
        x1 = _wrap(x + dt * vh, hp)
        a1, h1, sig, aux = rates(x1, vh + 0.5 * dt * a, jnp.maximum(uh + 0.5 * dt * h, hp.u_floor), m, hp)
        v1 = vh + 0.5 * dt * a1
        u1 = jnp.maximum(uh + 0.5 * dt * h1, hp.u_floor)
        if hp.blend:
            vb = v1 + hp.blend * (aux["vmesh"] + 0.5 * dt * a1 - v1)   # mesh velocity at the predicted state, advanced like v1
            u1 = jnp.maximum(u1 + 0.5 * (jnp.sum(v1 ** 2, 1) - jnp.sum(vb ** 2, 1)), hp.u_floor)
            v1 = vb
        cour = jax.lax.stop_gradient(dt * (sig + jnp.max(jnp.abs(v1))) / hp.dx)
        return (x1, v1, u1, a1, h1), cour

    return step


def run(x, v, u, m, dts, hp: HydroParams, checkpoint="sqrt"):
    """Evolve gas particles through the fixed timestep array dts. Returns (x, v, u, courant per step).
    Differentiable in (x, v, u, m) and the parameters closed over in hp (pass hp fields as traced values if they are to be fit).
    checkpoint: "sqrt" (default) = two-level: blocks of B ~ sqrt(n) steps, the block AND each step rematerialised, so the
    reverse pass stores ~n / B + B carries (2 sqrt(n)) instead of n; "step" = one carry per step; False = plain scan (all
    residuals). The step count is padded to a multiple of B with dt = 0 steps (exact no-ops for the state)."""
    dts = jnp.asarray(dts, x.dtype)
    carry0 = init_carry(x, v, u, m, hp)
    step = make_step(m, hp)


    if checkpoint == "sqrt":
        n = int(dts.shape[0])
        B = max(1, int(math.ceil(math.sqrt(n))))
        K = -(-n // B)
        dtb = jnp.concatenate([dts, jnp.zeros((K * B - n,), dts.dtype)]).reshape(K, B)
        inner = jax.checkpoint(step)

        @jax.checkpoint
        def block(carry, dtrow):
            return jax.lax.scan(inner, carry, dtrow)

        (x, v, u, _, _), cour = jax.lax.scan(block, carry0, dtb)
        return x, v, u, cour.reshape(-1)[:n]
    body = jax.checkpoint(step) if checkpoint else step
    (x, v, u, _, _), cour = jax.lax.scan(body, carry0, dts)
    return x, v, u, cour


def energies(x, v, u, m):
    return dict(kinetic=jnp.sum(0.5 * m * jnp.sum(v ** 2, 1)), thermal=jnp.sum(m * u), momentum=jnp.sum(m[:, None] * v, 0))
