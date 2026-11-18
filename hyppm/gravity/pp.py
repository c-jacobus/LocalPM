"""The sub-mesh pair correction in collapsed regions ("P3M-in-halos"), documentation/P3M_HALO_CORRECTION_DESIGN.md.
Phase 0 / prototype version (2026-10-30): the pieces the harness and the Phase 0 scripts share.

    dA_i = w_i sum_{s in stencil} w_{i+s} Delta_F(|x_{i+s} - x_i|) (x_i - x_{i+s}) / r
    Delta_F(r) = F_exact,eps(r) - F_PM_pair(r)          F_PM_pair MEASURED on the production convf operator
                                                         (investigations/pp_phase0_pairforce.py), tapered to 0 at r_cut

* Lagrangian stencil on the chunk's lattice-ordered particles (STENCIL_PM: neighbours by index, nothing stored); the chunk frame is
  OPEN (no minimum image): a pair wrapped around the L^3 array is ~L dx apart and reads Delta_F = 0, so no edge mask is needed.
* The symmetric window w_i w_j keeps every pair antisymmetric: sum_i dA_i = 0 to roundoff for ANY weight field. w = s3(q) (the
  collapse indicator of archive/investigations/deformation.py, from the realised deformation tensor) or 1 (control).
* F_exact uses r^2 = |dx|^2 + eps^2 inside the TABLE (the softening is baked into Delta_F's values as a function of the raw r, as
  short_range_lagrangian.load_delta_f_table does); the lookup key carries only a 1e-4 Mpc/h numerical floor so sqrt and the division
  are gradient-safe at a coincident pair.
"""
from __future__ import annotations

import json

import numpy as onp
import jax
import jax.numpy as jnp

NUMERICAL_FLOOR = 1e-4


def load_table(path, eps, r_cut=None, cut_frac=0.01, taper_frac=0.6, n_low=12):
    """(r_ext, dF_ext, r_cut, calib): the tapered Delta_F table for softening eps (Mpc/h) from a pp_phase0_pairforce.py record.
    r_cut defaults to the first measured r beyond which |Delta_F| < cut_frac |F_exact| at every larger r; the taper is a smoothstep
    from taper_frac r_cut to r_cut (C^1). Below the smallest measured r, F_PM_pair is held at its smallest-r value and F_exact is
    analytic (the clamp bug of the first stencil version: never a constant Delta_F)."""
    calib = json.load(open(path))
    rows = sorted(calib["rows"], key=lambda z: z["r"])
    r = onp.asarray([z["r"] for z in rows], float)
    fpm = onp.asarray([z["F_PM_pair"] for z in rows], float)
    gm = float(calib.get("gm_analytic", calib["gm_effective"]))   # dx^3 / 4 pi: exact for the unit CIC deposit (tail fit agrees to 0.9%)
    f_exact = lambda rr: -gm * rr / (rr ** 2 + eps ** 2) ** 1.5
    dF = f_exact(r) - fpm
    if r_cut is None:
        ok = onp.abs(dF) < cut_frac * onp.abs(f_exact(r))
        # the first index from which every larger r is within tolerance
        idx = len(r)
        for i in range(len(r) - 1, -1, -1):
            if ok[i]:
                idx = i
            else:
                break
        r_cut = float(r[min(idx, len(r) - 1)])
    t = onp.clip((r - taper_frac * r_cut) / ((1 - taper_frac) * r_cut), 0.0, 1.0)
    taper = 1.0 - t * t * (3 - 2 * t)
    dFt = dF * taper
    r_low = onp.linspace(0.0, r[0], n_low, endpoint=False)
    dF_low = f_exact(r_low) - fpm[0]
    r_ext = onp.concatenate([r_low, r, [r_cut * 1.0001, r_cut * 10]])
    dF_ext = onp.concatenate([dF_low, dFt, [0.0, 0.0]])
    return r_ext, dF_ext, float(r_cut), calib


def offsets_for_width(w):
    rng = onp.arange(-w, w + 1)
    sx, sy, sz = onp.meshgrid(rng, rng, rng, indexing="ij")
    o = onp.stack([sx.ravel(), sy.ravel(), sz.ravel()], -1).astype(onp.int32)
    return o[onp.any(o != 0, axis=-1)]


def s3_gate(xg, qg, dx, e=0.3):
    """s3(q) in [0, 1] on the lattice: sigmoid(-I1/e) sigmoid(I2/e) sigmoid(-I3/e) of A = I + d psi / d q (central differences,
    open frame: no wrap). Three collapsed axes = all three eigenvalues of A negative (ORIGAMI's halo class, smooth version)."""
    psi = xg - qg
    d = []
    for j in range(3):
        d.append((jnp.roll(psi, -1, axis=j) - jnp.roll(psi, 1, axis=j)) / (2.0 * dx))
    a00, a10, a20 = 1.0 + d[0][..., 0], d[0][..., 1], d[0][..., 2]
    a01, a11, a21 = d[1][..., 0], 1.0 + d[1][..., 1], d[1][..., 2]
    a02, a12, a22 = d[2][..., 0], d[2][..., 1], 1.0 + d[2][..., 2]
    I1 = a00 + a11 + a22
    I2 = (a00 * a11 - a01 * a10) + (a00 * a22 - a02 * a20) + (a11 * a22 - a12 * a21)
    I3 = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
    return jax.nn.sigmoid(-I1 / e) * jax.nn.sigmoid(I2 / e) * jax.nn.sigmoid(-I3 / e)


def density_window(delta, d_lo=3.0, d_hi=10.0):
    """w in [0, 1]: a smoothstep in log(1 + delta) from d_lo (w = 0) to d_hi (w = 1). On the z = 0 Quijote field at dx = 1.95 the cells
    above delta = 10 hold 28% of the mass and 89% of the |Delta_F|-weighted pairs (pp_phase0_census.py), so (3, 10) keeps the
    correction in the halo-forming regions and off in the field (where the perturbed lattice's pair sum is not a force to add)."""
    lo, hi = float(onp.log1p(d_lo)), float(onp.log1p(d_hi))          # Python floats: a numpy float64 scalar promotes a float32 array under x64
    t = jnp.clip((jnp.log1p(jnp.maximum(delta, 0.0)) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def stencil_force(xg, wg, offsets, r_ext, dF_ext, floor=NUMERICAL_FLOOR, unroll=1, checkpoint=False):
    """xg (L, L, L, 3) positions in the chunk frame, wg (L, L, L) window weights, offsets (n_off, 3) int32.
    Returns dA (L, L, L, 3). `checkpoint=True` wraps the per-offset body in jax.checkpoint so a VJP recomputes instead of
    storing 342 residual arrays."""
    dt = xg.dtype
    r_ext = jnp.asarray(r_ext, dt)
    dF_ext = jnp.asarray(dF_ext, dt)
    fl2 = jnp.asarray(floor * floor, dt)
    offsets = jnp.asarray(offsets, jnp.int32)

    def body(acc, s):
        xs = jnp.roll(xg, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        ws = jnp.roll(wg, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        dxv = xs - xg
        r = jnp.sqrt(jnp.sum(dxv * dxv, axis=-1) + fl2)
        f = jnp.interp(r, r_ext, dF_ext)
        # self (xg) is the particle whose acceleration is measured, the neighbour (xs) the source: acc = f * (self - source) / r
        return acc - ((wg * ws * f / r)[..., None]) * dxv, None
    b = jax.checkpoint(body) if checkpoint else body
    out, _ = jax.lax.scan(b, jnp.zeros_like(xg), offsets, unroll=unroll)
    return out
