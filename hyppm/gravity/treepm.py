"""TreePM short-range correction for the 1x convf mesh (2026-11-22, user: "experiment with using TreePM as an alternative to the 2x mesh + pairs. Let
gradients flow along the tree and manage runaway chaos by decomposing them and weighting them by their tree level"; DIFFPM_DESIGN.md sec 17).

The 1x mesh's pair force is wrong out to ~5 dx (soft inside 2 dx, ringing +-5% at 2-4 dx); the P3M option corrects only r < 2 dx. Here the
correction Delta_F(r) = F_Newton,eps - F_mesh is applied out to R (~5 dx) as a two-level tree on regular cells of side h (= 2 dx):

  level 0 (near):  all pairs in the 27-cell block of the target's cell -- the direct P3M kernel (hyppm/gravity/p3m.py, cell = h, table to R);
  level 1 (far):   every other cell whose box comes within R of the target cell -- sources as a MONOPOLE at their centre of mass (+ optional
                   quadrupole), the target side as a first-order LOCAL expansion about the target cell's centre (field + Jacobian),
                   evaluated at each particle: A_i = A0_c + B_c (x_i - z_c).

The far level is dense array algebra on the cell grid (a sum over ~250 shifted copies -- a convolution), so autodiff gives the exact gradient
through every stage: particles -> cell moments (P2M), cell -> cell transfers (M2L), cell -> particles (L2P). Gradients therefore flow "along
the tree": a source particle's cotangent arrives through its cell's monopole, a target's through its cell's expansion.

Gradient weighting by level: A = sum_l [ w_l A_l + (1 - w_l) stop_gradient(A_l) ] -- the forward is unchanged, the adjoint of level l is scaled
by w_l (w = 1: the exact gradient; w < 1: a surrogate, HMC stays exact only through its Metropolis step).

    tree = make_tree(r_ext, dF_ext, R, box, h)        tree(x (N, 3), w (N,)) -> dA_far (N, 3)
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from .p3m import hermite_table


def shell_offsets(h, R):
    """cell offsets (a, b, c) outside the 27-block whose box gap to the target cell is < R (cells of side h)."""
    n = int(onp.ceil(R / h)) + 1
    out = []
    for a in range(-n, n + 1):
        for b in range(-n, n + 1):
            for c in range(-n, n + 1):
                if max(abs(a), abs(b), abs(c)) <= 1:
                    continue
                gap = [max(abs(v) - 1, 0) * h for v in (a, b, c)]
                if sum(g * g for g in gap) < R * R:
                    out.append((a, b, c))
    return onp.asarray(out, onp.int32)


def make_herm_jax(r_ext, dF_ext, R, n_tab=512):
    """G(r) = Delta_F(r) / r from the same C^1 Hermite table as the P3M kernel, evaluated in JAX (differentiable in r; zero beyond R)."""
    tab_np, dr = hermite_table(r_ext, dF_ext, R, n_tab)
    tab = jnp.asarray(tab_np.reshape(-1, 4))
    inv_dr = 1.0 / dr

    def G(r):
        u = r * inv_dr
        k0 = jnp.clip(jnp.floor(u), 0, n_tab - 1).astype(jnp.int32)
        t = u - k0.astype(r.dtype)
        c = tab[k0]
        g = c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))
        return jnp.where(u < n_tab, g, 0.0)
    return G


def make_tree(r_ext, dF_ext, R, box, h, quad=False, n_tab=512, floor=1e-6):
    """-> far(x, w) -> (N, 3): the level-1 (far) part of the Delta_F correction, cells of side h, sources beyond the 27-block within R.
    quad=True adds the sources' traceless quadrupole (about the centre of mass) to the monopole."""
    nc = int(onp.ceil(box / h))
    offs = shell_offsets(h, R)
    P = int(onp.abs(offs).max())                              # zero padding of the source grids (open frame: outside = no mass)
    G = make_herm_jax(r_ext, dF_ext, R, n_tab)

    def moments(x, w):
        centres = (jnp.arange(nc, dtype=x.dtype) + 0.5) * h
        ci = jnp.clip(jnp.floor(x / h).astype(jnp.int32), 0, nc - 1)
        flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
        z = jnp.stack([centres[ci[:, a]] for a in range(3)], -1)
        y = (x - z) * w[:, None]                                # relative to the cell centre (precision)
        M = jnp.zeros(nc ** 3, x.dtype).at[flat].add(w)
        S = jnp.zeros((nc ** 3, 3), x.dtype).at[flat].add(y)
        Ms = jnp.maximum(M, 1e-30)
        com = S / Ms[:, None]                                   # centre-of-mass offset from the cell centre
        Qd = None
        if quad:                                                # second moment about the com: Q_ab = sum w (y - com)_a (y - com)_b
            yr = (x - z) - com[flat]
            Q = jnp.zeros((nc ** 3, 6), x.dtype).at[flat].add(w[:, None] * jnp.stack(
                [yr[:, 0] * yr[:, 0], yr[:, 1] * yr[:, 1], yr[:, 2] * yr[:, 2], yr[:, 0] * yr[:, 1], yr[:, 0] * yr[:, 2], yr[:, 1] * yr[:, 2]], -1))
            Qd = Q.reshape((nc,) * 3 + (6,))
        return flat, z, M.reshape((nc,) * 3), com.reshape((nc,) * 3 + (3,)), Qd

    def far_field(M, com, Qd):
        """(A0, B) per target cell: the field at the cell centre and its Jacobian, from every shell source cell."""
        pad = [(P, P)] * 3
        Mp = jnp.pad(M, pad)
        cp = jnp.pad(com, pad + [(0, 0)])
        Qp = jnp.pad(Qd, pad + [(0, 0)]) if quad else None

        @jax.checkpoint
        def body(carry, o):
            A0, B = carry
            o = o.astype(jnp.int32)
            sl = lambda a: jax.lax.dynamic_slice(a, (P + o[0], P + o[1], P + o[2]) + (jnp.int32(0),) * (a.ndim - 3), (nc, nc, nc) + a.shape[3:])
            Ms, cs = sl(Mp), sl(cp)
            D = o.astype(cs.dtype) * h + cs                    # source com - target centre (cells share the same centre grid)
            r2 = jnp.sum(D * D, -1) + floor ** 2
            r = jnp.sqrt(r2)
            g = G(r)
            gp = jax.grad(lambda rr: jnp.sum(G(rr)))(r)          # dG/dr (the Hermite cubic's own derivative)
            A0 = A0 - (Ms * g)[..., None] * D                     # A(y) = -M G(|D - y|) (D - y): value at y = 0 ...
            B = B + (Ms * g)[..., None, None] * jnp.eye(3) + (Ms * gp / r)[..., None, None] * D[..., :, None] * D[..., None, :]   # ... and d/dy
            if quad:
                # the quadrupole correction to the value at the centre: A_a += -1/2 Q_bc d^2 K_a / dD_b dD_c, K(D) = G(|D|) D, by
                # autodiff of K at the source (exact for the Hermite G), Q in the 6-vector layout
                Qs = sl(Qp)
                Qm = jnp.stack([jnp.stack([Qs[..., 0], Qs[..., 3], Qs[..., 4]], -1), jnp.stack([Qs[..., 3], Qs[..., 1], Qs[..., 5]], -1),
                                jnp.stack([Qs[..., 4], Qs[..., 5], Qs[..., 2]], -1)], -2)
                K = lambda d: G(jnp.sqrt(jnp.sum(d * d) + floor ** 2)) * d
                H = jax.vmap(jax.hessian(K))(D.reshape(-1, 3)).reshape(D.shape[:-1] + (3, 3, 3))
                A0 = A0 - 0.5 * jnp.einsum("...abc,...bc->...a", H, Qm, precision=jax.lax.Precision.HIGHEST)
            return (A0, B), None
        A0 = jnp.zeros((nc,) * 3 + (3,), com.dtype)
        B = jnp.zeros((nc,) * 3 + (3, 3), com.dtype)
        (A0, B), _ = jax.lax.scan(body, (A0, B), jnp.asarray(offs))
        return A0, B

    def far(x, w):
        w = w.astype(x.dtype)
        flat, z, M, com, Qd = moments(x, w)
        A0, B = far_field(M, com, Qd)
        A0 = A0.reshape(-1, 3); B = B.reshape(-1, 3, 3)
        y = x - z
        return (A0[flat] + jnp.einsum("nab,nb->na", B[flat], y, precision=jax.lax.Precision.HIGHEST)) * w[:, None]

    far.offsets, far.nc, far.h, far.R = offs, nc, float(h), float(R)
    return far


def level_weighted(fs, ws):
    """sum_l [w_l f_l + (1 - w_l) stop_gradient(f_l)]: the forward is sum_l f_l; the adjoint of level l is scaled by w_l."""
    out = 0.0
    for f, wl in zip(fs, ws):
        out = out + (f if wl == 1.0 else (wl * f + (1.0 - wl) * jax.lax.stop_gradient(f)))
    return out
