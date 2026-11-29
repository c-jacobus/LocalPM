"""Prototype: a pressureless (cold) Eulerian fluid as a second matter species next to the N-body particles.

STATUS: PROTOTYPE (2026-11-21). Periodic box only, reference force only, not wired into the lightcone mosaic. Results and
gates: documentation/FLUID_RESULTS.md. The next stage (temperature / pressure) is planned there.

Physics. Two species share one gravitational potential. In BullFrog's time variable D (linear growth), with u = dx/dD:

    particles   x' = pi,                          pi' = -(g/D) (pi - A/D)
    fluid       rho' + div(rho u) = 0,            (rho u)' + div(rho u u) = -(g/D) (rho u - rho A/D)
    gravity     A = -grad phi,   lap phi = delta_tot = f_c delta_c + f_f delta_f      (grad^2 phi = delta, the model's normalisation)

f_c + f_f = 1 are the species' mass fractions (f_f = Omega_b / Omega_m for a baryon-like fluid). The fluid is the Eulerian
form of the particles' own equation of motion with no pressure: a "collisionless" fluid in the single-stream sense. It is
NOT equivalent to particles after shell crossing: a pressureless fluid cannot multi-stream, so crossing streams merge
("sticky dust", a delta shock in the continuum limit, mass piling into a few cells on the mesh). Pressure (the planned
upgrade) is what turns that sticky collapse into a shock with a hot, pressure-supported interior.

Discretisation (all on the static regular mesh, cell i centred at i dx, the same points the CIC deposit uses):
  * the step is BullFrog's DKD unchanged: the fluid's drift is a pure advection over dD/2 (pressureless advection carries u
    unchanged along characteristics, exactly the particles' drift), the kick is (rho u) <- alpha (rho u) + beta rho A with
    the particles' own (alpha, beta) -- the step is exact in time for Zel'dovich flow, all error is spatial;
  * advection: first-order unsplit KINETIC upwind flux for pressureless gas (Bouchut, Jin & Li 2003): each cell sends
    rho u_a^+ through its upper face and rho u_a^- through its lower one. Conservative (mass and momentum exact to
    roundoff), positivity- and max-principle-preserving for dtau/dx sum_a |u_a| <= 1, no limiter, no Riemann solver,
    differentiable almost everywhere, and the only first-order flux tried whose mass flux sums to the momentum (large
    scales right). First order means numerical diffusion of order dx and a stagnation-point peak overshoot; the two
    face-velocity alternatives (`advect(flux=)`) fix the peak but bias large scales. All measured in FLUID_RESULTS.md;
  * the advection is sub-cycled with a STATIC count per half-drift (jit / scan / reverse-mode safe); the maximum Courant
    number actually reached is returned so a run can be refused afterwards (see `run`);
  * gravity: the matched discrete-operator elliptic solve (7-point Laplacian symbol, by FFT) and the 2nd-order central
    difference gradient = the production pair `run_no_split` relaxes to. FFT here is the PROTOTYPE's stand-in for the
    production force, not a license (CLAUDE.md, non-negotiables); porting the fluid source into convf / split is the
    production step. Momentum is exact for the TWO-species system: the particles' CIC gather is the adjoint of their CIC
    deposit, the fluid's force is evaluated on the same cells, so total force = -rho_tot^T D G rho_tot = 0 (D antisymmetric,
    G symmetric, both circulant).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from hyppm.operators import gradient

__all__ = ["poisson", "acceleration", "cic_deposit", "cic_gather", "advect", "FluidSchedule", "make_schedule", "run",
           "total_momentum", "density_contrast_particles"]


# ---------------------------------------------------------------- gravity (prototype reference force)

def _lap_symbol(shape, dx, dtype):
    ks = [2.0 * onp.pi * onp.fft.fftfreq(n, d=dx) for n in shape[:-1]] + [2.0 * onp.pi * onp.fft.rfftfreq(shape[-1], d=dx)]
    lam = onp.zeros([len(k) for k in ks])
    for a, k in enumerate(ks):
        sh = [1, 1, 1]; sh[a] = len(k)
        lam = lam + ((2.0 - 2.0 * onp.cos(k * dx)) / dx ** 2).reshape(sh)
    inv = onp.where(lam > 0, -1.0 / onp.where(lam > 0, lam, 1.0), 0.0)        # phi_k = -delta_k / lam ; zero mode removed
    return jnp.asarray(inv, dtype=dtype)


def poisson(delta, dx):
    """lap_disc phi = delta (7-point symbol), periodic, zero mean."""
    inv = _lap_symbol(delta.shape, dx, delta.dtype)
    return jnp.fft.irfftn(inv * jnp.fft.rfftn(delta), s=delta.shape).astype(delta.dtype)


GRAD_ORDER = 2          # 2: the production 2-point central difference; 4: the 5-point stencil RAMSES uses (poisson/force_fine.f90:
                        # 233-234, 310). Both are odd circulants (diagonal in Fourier space): momentum stays exact. sec 11.


def acceleration(phi, dx):
    """A = -grad phi on the cells, shape (3, *mesh): central differences of order GRAD_ORDER."""
    if GRAD_ORDER == 4:
        g4 = lambda a: (8.0 * (jnp.roll(phi, -1, a) - jnp.roll(phi, 1, a)) - (jnp.roll(phi, -2, a) - jnp.roll(phi, 2, a))) / (12.0 * dx)
        return jnp.stack([-g4(a) for a in range(3)])
    return jnp.stack([-gradient(phi, dx, a) for a in range(3)])


# ---------------------------------------------------------------- CIC (deposit and its adjoint gather), anisotropic shapes

def _cic(pos, shape, dx):
    g = pos / dx
    i0 = jnp.floor(g)
    f = g - i0
    i0 = i0.astype(jnp.int32)
    out = []
    for c in range(8):
        o = ((c >> 2) & 1, (c >> 1) & 1, c & 1)
        idx = tuple(jnp.mod(i0[:, a] + o[a], shape[a]) for a in range(3))
        w = jnp.prod(jnp.stack([f[:, a] if o[a] else 1.0 - f[:, a] for a in range(3)]), axis=0)
        out.append((idx, w))
    return out


def cic_deposit(pos, weight, shape, dx):
    """sum of `weight` (N,) or (N, C) onto the mesh; returns (*shape) or (C, *shape)."""
    vec = weight.ndim == 2
    mesh = jnp.zeros(((weight.shape[1],) if vec else ()) + tuple(shape), dtype=pos.dtype)
    for idx, w in _cic(pos, shape, dx):
        if vec:
            mesh = mesh.at[(slice(None),) + idx].add((weight * w[:, None]).T)
        else:
            mesh = mesh.at[idx].add(weight * w)
    return mesh


def cic_gather(field, pos, dx):
    """field (C, *shape) -> (N, C) at the particle positions; the exact adjoint of `cic_deposit`."""
    shape = field.shape[1:]
    acc = 0.0
    for idx, w in _cic(pos, shape, dx):
        acc = acc + field[(slice(None),) + idx].T * w[:, None]
    return acc


def density_contrast_particles(pos, shape, dx):
    n_cells = math.prod(shape)
    return cic_deposit(pos, jnp.ones(pos.shape[0], pos.dtype), shape, dx) * (n_cells / pos.shape[0]) - 1.0


# ---------------------------------------------------------------- pressureless advection

RHO_FLOOR = 1e-12


def _slope(w, axis, lim):
    dl = w - jnp.roll(w, 1, axis=axis)
    dr = jnp.roll(w, -1, axis=axis) - w
    same = dl * dr > 0
    if lim == "minmod":
        s = jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr))
    else:                                                         # monotonised central
        s = jnp.sign(dl) * jnp.minimum(jnp.minimum(2 * jnp.abs(dl), 2 * jnp.abs(dr)), 0.5 * jnp.abs(dl + dr))
    return jnp.where(same, s, 0.0)


def _rhs_muscl(r, m, lim):
    """-dx div F for the pressureless system with limited linear reconstruction of (rho, u) and the kinetic face flux.
    Returns ((4, *mesh) tendency in units of 1/dx, max sum_a |u_face| for the Courant number)."""
    u = m / jnp.maximum(r, RHO_FLOOR)
    w = jnp.concatenate([r[None], u])                             # primitive (rho, ux, uy, uz)
    out = 0.0
    div = 0.0
    for a in range(3):
        s = jnp.stack([_slope(w[c], a, lim) for c in range(4)])
        wL = w + 0.5 * s                                          # state at face i + 1/2 from cell i
        wR = jnp.roll(w - 0.5 * s, -1, axis=a + 1)                # ... from cell i + 1
        qL = jnp.concatenate([wL[:1], wL[:1] * wL[1:]])
        qR = jnp.concatenate([wR[:1], wR[:1] * wR[1:]])
        F = qL * jnp.maximum(wL[1 + a], 0.0) + qR * jnp.minimum(wR[1 + a], 0.0)
        div = div + (F - jnp.roll(F, 1, axis=a + 1))
        out = out + jnp.abs(w[1 + a]) + 0.5 * jnp.abs(s[1 + a])
    return -div, jnp.max(out)


def advect(rho, mom, dtau, n_sub, dx, flux="muscl"):
    """n_sub unsplit upwind substeps of length dtau (D units) of rho' + div(rho u) = 0, mom' + div(mom u) = 0.
    flux = "kinetic": Bouchut-Jin-Li kinetic flux, each cell sends q u_a^+ / q u_a^- at its OWN centre velocity.
               The only first-order choice whose summed mass flux equals the total momentum exactly, so mass moves with
               its momentum on large scales. Cost: at a converging stagnation point it fills the cell ~2x too fast (a
               1-2 cell peak overshoot that does not converge pointwise; L1 does).
           "face": mass-weighted face velocity u_f = (m_i + m_i+1)/(rho_i + rho_i+1), upwind in u_f. Correct stagnation
               rate, but the mass flux ~ rho (u + dx/2 du/dx) is biased in converging cells, and cosmic flows correlate
               that systematically: -5% in P at k = 0.016 after free streaming dD = 0.5, -6% at z = 0 (FLUID_RESULTS.md).
           "face_avg": plain average (u_i + u_i+1)/2 -- the same bias, slightly larger.
           "muscl" (DEFAULT since 2026-11-21) / "muscl_mc": SECOND order (limiters allowed for the fluid only, user 2026-11-21): primitive (rho, u)
               reconstructed linearly per axis with a minmod / MC slope limiter, the kinetic flux evaluated on the face states
               (q_L u_L^+ + q_R u_R^-), SSP-RK2 in time. The face states fix the stagnation rate (u at the face, not at the
               neighbour's centre) while keeping the kinetic flux's large-scale consistency up to O(dx^2) (FLUID_RESULTS.md 6).
    Returns (rho, mom, max Courant number dtau/dx * max outflow velocity sum over the substeps)."""
    lam = dtau / dx
    if flux in ("muscl", "muscl_mc"):
        lim = "minmod" if flux == "muscl" else "mc"

        def sub2(carry, _):
            r, m = carry
            k1, c1 = _rhs_muscl(r, m, lim)
            r1, m1 = r + lam * k1[0], m + lam * k1[1:]
            k2, _ = _rhs_muscl(r1, m1, lim)
            r2 = 0.5 * (r + r1 + lam * k2[0]); m2 = 0.5 * (m + m1 + lam * k2[1:])
            return (r2, m2), jax.lax.stop_gradient(lam * c1)

        (rho, mom), cfl = jax.lax.scan(sub2, (rho, mom), None, length=n_sub)
        return rho, mom, jnp.max(cfl)

    def sub(carry, _):
        r, m = carry
        u = m / jnp.maximum(r, RHO_FLOOR)
        q = jnp.concatenate([r[None], m])                         # (4, *mesh): conserved variables
        new = q
        out = 0.0
        for a in range(3):
            ax = a + 1
            if flux == "kinetic":
                up, um = jnp.maximum(u[a], 0.0), jnp.minimum(u[a], 0.0)
                F = q * up + jnp.roll(q * um, -1, axis=ax)        # through the face i + 1/2
                out = out + jnp.abs(u[a])
            else:
                if flux == "face":                                # face i + 1/2, mass-weighted: m_f / rho_f
                    uf = (m[a] + jnp.roll(m[a], -1, axis=a)) / jnp.maximum(r + jnp.roll(r, -1, axis=a), RHO_FLOOR)
                else:                                             # "face_avg": plain average -- REJECTED (see docstring)
                    uf = 0.5 * (u[a] + jnp.roll(u[a], -1, axis=a))
                ufp, ufm = jnp.maximum(uf, 0.0), jnp.minimum(uf, 0.0)
                F = q * ufp + jnp.roll(q, -1, axis=ax) * ufm
                out = out + ufp + jnp.roll(-ufm, 1, axis=a)       # outflow speed of cell i through its two faces
            new = new - lam * (F - jnp.roll(F, 1, axis=ax))
        cfl = jax.lax.stop_gradient(lam * jnp.max(out))
        return (new[0], new[1:]), cfl

    (rho, mom), cfl = jax.lax.scan(sub, (rho, mom), None, length=n_sub)
    return rho, mom, jnp.max(cfl)


# ---------------------------------------------------------------- the two-species BullFrog loop

class FluidSchedule(NamedTuple):
    alpha: onp.ndarray
    beta: onp.ndarray
    ddrift1: onp.ndarray
    ddrift2: onp.ndarray
    all_a: onp.ndarray
    all_D: onp.ndarray
    n_sub: int                    # advection substeps per HALF drift (static, the same for every step: scan-able)


def make_schedule(cosmo, a_ini, a_end, n_steps, n_sub):
    """BullFrog constants from diffpm.bullfrog (host side, outside any trace) + the static advection sub-cycle count."""
    from diffpm import bullfrog as bf
    s = bf.schedule(cosmo, a_ini, a_end, n_steps)
    return FluidSchedule(s["alpha"], s["beta"], s["ddrift1"], s["ddrift2"], s["all_a"], s["all_D"], int(n_sub))


def suggest_n_sub(sched_ddrift, u_max_sum, dx, courant=0.4, growth=5.0):
    """substeps per half drift so that dtau/dx * growth * max sum|u| <= courant; `growth` covers the nonlinear rise of the
    velocity above its initial value (u is ~constant in D units in linear theory). The run REPORTS the Courant number it
    actually reached; this is only the pre-estimate."""
    return max(1, int(onp.ceil(float(onp.max(sched_ddrift)) * growth * u_max_sum / dx / courant)))


def run(sched: FluidSchedule, dx, shape, *, f_fluid, x0=None, pi0=None, rho0=None, mom0=None, flux="muscl"):
    """Evolve particles (x0, pi0: (N, 3)) and / or the fluid (rho0: mean-1 density, mom0 = rho u: (3, *shape)).
    f_fluid = fluid mass fraction; the particles carry 1 - f_fluid. A species passed as None is absent (its fraction must
    then be 0 or 1 accordingly). Returns dict(x, pi, rho, mom, cfl_max (per step)). jit / grad safe."""
    has_p, has_f = x0 is not None, rho0 is not None
    assert has_p or has_f
    assert has_f or f_fluid == 0.0, "no fluid given but f_fluid != 0"
    assert has_p or f_fluid == 1.0, "no particles given but f_fluid != 1"
    f_c = 1.0 - f_fluid
    dtype = (x0 if has_p else rho0).dtype
    zero = jnp.zeros((), dtype)
    consts = jnp.asarray(onp.stack([sched.ddrift1, sched.ddrift2, sched.alpha, sched.beta], axis=1), dtype=dtype)
    n_sub = sched.n_sub

    def body(carry, c):
        x, pi, rho, mom = carry
        d1, d2, al, be = c[0], c[1], c[2], c[3]
        cfl = zero
        delta = jnp.zeros(shape, dtype)
        if has_p:
            x = x + d1 * pi
            delta = delta + f_c * density_contrast_particles(x, shape, dx)
        if has_f:
            rho, mom, c1 = advect(rho, mom, d1 / n_sub, n_sub, dx, flux)
            cfl = jnp.maximum(cfl, c1)
            delta = delta + f_fluid * (rho - 1.0)
        A = acceleration(poisson(delta, dx), dx)
        if has_p:
            pi = al * pi + be * cic_gather(A, x, dx)
            x = x + d2 * pi
        if has_f:
            mom = al * mom + be * rho[None] * A
            rho, mom, c2 = advect(rho, mom, d2 / n_sub, n_sub, dx, flux)
            cfl = jnp.maximum(cfl, c2)
        return (x, pi, rho, mom), cfl

    dummy = jnp.zeros((), dtype)
    carry0 = (x0 if has_p else dummy, pi0 if has_p else dummy, rho0 if has_f else dummy, mom0 if has_f else dummy)
    (x, pi, rho, mom), cfl = jax.lax.scan(body, carry0, consts)
    return dict(x=x if has_p else None, pi=pi if has_p else None, rho=rho if has_f else None,
                mom=mom if has_f else None, cfl_max=cfl)


def total_momentum(f_fluid, pi=None, mom=None):
    """mass-weighted mean momentum of the two-species system (per unit total mass), shape (3,)."""
    p = 0.0
    if pi is not None:
        p = p + (1.0 - f_fluid) * jnp.mean(pi, axis=0)
    if mom is not None:
        p = p + f_fluid * jnp.mean(mom.reshape(3, -1), axis=1)
    return p
