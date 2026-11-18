"""End-to-end two-level FFT-free IC synthesis (FFT_FREE_IC_LPT.md secs 2, 2.7; gates G6, G7, G9).

    delta = R_d eps  +  P C_d S eps
    Psi_i = R_p,i eps +  D_i P C_phi S eps

  * R: the fine separable-Gaussian operator (`sepconv`), per chunk on core + halo.
  * S: coif3 orthonormal restriction, F = 2^levels (`restriction`); eps_lo is exactly white.
  * C: the coarse operator (`multilevel`): real-pole multigrid + compact tabulated radial kernel.
  * P: the dual prolongation F^{3/2} S^T.
  * D_i: a band-optimised 1D derivative on the FINE grid (symbol i k to ~1e-10 on the band the
    coarse field occupies), so Psi's coarse part is a derivative of a smooth prolonged potential
    and no lattice Laplacian or low-order stencil is ever differentiated (plan sec 2.7).

Periodic-box form (the test geometry of every gate). The chunked fine level is assembled from
cores; the coarse level is global. No FFT is used anywhere in this module.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import gauss_fit as gf
from . import multilevel as ml
from . import restriction as rs
from . import sepconv as sc


def deriv_taps(h, kband, J=6):
    """1D derivative stencil, symbol i k (convention of `sepconv.conv1d_valid`), minimax-fitted
    on |k| <= kband. Reuses the DoG band-optimiser in the sigma -> 0 limit."""
    return tuple(gf._bandopt_taps(1e-9 * h, h, kband, J, odd=True)[1].tolist())


def periodic_deriv(u, taps, axis):
    J = (len(taps) - 1) // 2
    pad = [(0, 0)] * 3
    pad[axis] = (J, J)
    return sc.conv1d_valid(jnp.pad(u, pad, mode="wrap"), taps, axis)


def fine_chunked(eps, spec, nc, shift=0):
    """Fine operator applied chunk by chunk (NC^3 chunks, halo = the operator's own reach, so the
    assembly is exact; `shift` offsets the decomposition). Host-side assembly."""
    n = eps.shape[0]
    c = n // nc
    H = spec.halo
    f = jax.jit(lambda e: sc.synthesize_fine(e, spec, H))
    epad = onp.pad(onp.asarray(eps), H, mode="wrap")
    out_d = onp.zeros((n,) * 3, dtype=eps.dtype)
    out_p = onp.zeros((3,) + (n,) * 3, dtype=eps.dtype)
    for i in range(nc):
        for j in range(nc):
            for k in range(nc):
                lo = [shift + a * c for a in (i, j, k)]
                idx = [onp.arange(l - H, l + c + H) % n + H for l in lo]
                r = f(jnp.asarray(epad[onp.ix_(*idx)]))
                dst = onp.ix_(*[onp.arange(l, l + c) % n for l in lo])
                out_d[dst] = onp.asarray(r["delta"])
                for a in range(3):
                    out_p[a][dst] = onp.asarray(r["psi"][a])
    return out_d, out_p


def coarse_part(eps, cspec_d, cspec_p, filt="coif3", levels=2, n_cycles=16, dtaps=None,
                kernel_rank=None, ir=None, pk=None):
    """Global coarse contribution on the fine grid: (delta_c, Psi_c). ir: an `irlevel.IRSpec`; the
    coarse specs must then be the band refits (`irlevel.fit_coarse_band`) and the IR level's
    T S is added on the coarse grid before prolongation (needs pk)."""
    n = eps.shape[0]
    eps_lo = jax.jit(lambda e: rs.restrict(e, filt, levels))(eps)
    cd = jax.jit(lambda e: ml.apply_coarse(e, cspec_d, n_cycles, kernel_rank=kernel_rank))(eps_lo)
    cp = jax.jit(lambda e: ml.apply_coarse(e, cspec_p, n_cycles, kernel_rank=kernel_rank))(eps_lo)
    if ir is not None:
        from . import irlevel
        syms = irlevel.ir_symbols(eps_lo.shape[0] // 2 ** ir.levels_ir, ir, pk)
        ird, irp = jax.jit(lambda e: irlevel.ir_on_coarse(e, ir, syms))(eps_lo)
        cd, cp = cd + ird, cp + irp
    P = jax.jit(lambda c: rs.prolong_dual(c, filt, levels, (n,) * 3))
    dc = P(cd)
    phic = P(cp)
    psic = jnp.stack([periodic_deriv(phic, dtaps, a) for a in range(3)])
    return onp.asarray(dc), onp.asarray(psic)


def bao_part(eps, bao, filt="coif3", dtaps=None):
    """the BAO level's contribution on the fine grid (baolevel.py): (delta_b, Psi_b). bao = dict(d=, p=, levels=, rank=)."""
    from . import baolevel as bl
    n, L = eps.shape[0], int(bao["levels"])
    eb = jax.jit(lambda e: rs.restrict(e, filt, L))(eps) if L else eps
    kd = jax.jit(lambda e: bl.apply(e, bao["d"], bao.get("rank", 12)))(eb)
    kp = jax.jit(lambda e: bl.apply(e, bao["p"], bao.get("rank", 12)))(eb)
    P = jax.jit(lambda c: rs.prolong_dual(c, filt, L, (n,) * 3)) if L else (lambda c: c)
    phib = P(kp)
    return onp.asarray(P(kd)), onp.asarray(jnp.stack([periodic_deriv(phib, dtaps, a) for a in range(3)]))


def synthesize_two_level(eps, fine_spec, cspec_d, cspec_p, nc=2, shift=0, filt="coif3",
                         levels=2, n_cycles=16, kernel_rank=None, ir=None, pk=None, bao=None):
    dtaps = deriv_taps(fine_spec.h, 0.5 * onp.pi / fine_spec.h)
    fd, fp = fine_chunked(eps, fine_spec, nc, shift)
    dc, pc = coarse_part(eps, cspec_d, cspec_p, filt, levels, n_cycles, dtaps, kernel_rank, ir, pk)
    parts = dict(fine_delta=fd, fine_psi=fp, coarse_delta=dc, coarse_psi=pc)
    if bao is not None:                                 # the third level (2026-11-16): the oscillation at 7.8125 Mpc/h
        bd, bp = bao_part(eps, bao, filt, dtaps)
        parts.update(bao_delta=bd, bao_psi=bp)
        return fd + dc + bd, fp + pc + bp, parts
    return fd + dc, fp + pc, parts
