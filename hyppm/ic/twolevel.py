"""Two-level assembly on a periodic test box (FFT_FREE_IC_LPT.md secs 2.1, 2.7; gates G4, G6).

    field = R eps  +  P C S eps

R: the fine separable-Gaussian operator (`sepconv`). S: orthonormal restriction (`restriction`).
C: the coarse operator carrying T - R on the coarse grid. P: prolongation.

`coarse="fft"` applies C by its exact symbol on the coarse lattice -- a TEST-ONLY stand-in that
isolates restriction/prolongation (G4) from the coarse operator's own approximation (G5).
The global reference (also test-only) is the exact continuum target applied by FFT to the same
fine white noise: delta_hat = T_delta(|k|) eps_hat, Psi_hat = i k T_phi(|k|) eps_hat.

Coarse normalisation: eps_lo is unit white per coarse cell, so the coarse symbol targets
sqrt(P/h_lo^3) = F^{-3/2} T; the dual prolongation carries F^{3/2}; their product is (T - R)
times the restriction/prolongation transfer H(k) at low k.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import gauss_fit as gf
from . import restriction as rs
from . import sepconv as sc


def _kvecs(n, h):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    return onp.meshgrid(k1, k1, kz, indexing="ij")


def global_reference(eps, h, pk):
    """Test-only exact target by FFT (numpy, host)."""
    n = eps.shape[0]
    KX, KY, KZ = _kvecs(n, h)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Ks = onp.where(K > 0, K, 1.0)
    td, tp = gf.targets(Ks, h, pk)
    td = onp.where(K > 0, td, 0.0)
    tp = onp.where(K > 0, tp, 0.0)
    fe = onp.fft.rfftn(onp.asarray(eps))
    d = onp.fft.irfftn(td * fe, s=eps.shape)
    p = onp.stack([onp.fft.irfftn(1j * Kc * tp * fe, s=eps.shape) for Kc in (KX, KY, KZ)])
    return d, p


def coarse_fft_symbols(nc, h_lo, F, fit_d, fit_p, pk, deconv=None):
    """(C_delta, C_phi) on the coarse rfft lattice: F^{-3/2} (T - R)(k), R the fine operator's own
    discrete symbol at that k. deconv: optional callable kvec->H(k) to divide out."""
    KX, KY, KZ = _kvecs(nc, h_lo)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    kv = onp.stack([KX, KY, KZ], -1)
    Ks = onp.where(K > 0, K, 1.0)
    td, tp = gf.targets(Ks, fit_d.h, pk)          # fine-normalised targets
    kvs = onp.where(K[..., None] > 0, kv, 1e-6)
    Rd = gf.eval_R(kvs, fit_d)
    Rp = gf.eval_R(kvs, fit_p)
    Cd = onp.where(K > 0, (td - Rd), 0.0) * F ** -1.5
    Cp = onp.where(K > 0, (tp - Rp), 0.0) * F ** -1.5
    if deconv is not None:
        Hk = deconv(kv)
        Cd, Cp = Cd / Hk, Cp / Hk
    return (KX, KY, KZ), Cd, Cp


def two_level_periodic(eps, spec, fit_d, fit_p, pk, filt="db4", levels=2, deconv=False,
                       fine=None):
    """Assemble delta, Psi on a periodic box with the FFT stand-in coarse operator. Returns
    (delta, psi, parts) with parts = dict(fine_delta, fine_psi, coarse_delta, coarse_psi)."""
    n = eps.shape[0]
    F = 2 ** levels
    nc = n // F
    h = spec.h
    h_lo = h * F
    if fine is None:
        fine = jax.jit(lambda e: sc.synthesize_periodic(e, spec))(eps)
    eps_lo = onp.asarray(jax.jit(lambda e: rs.restrict(e, filt, levels))(eps))
    dec = None
    if deconv:
        dec = lambda kv: onp.prod([rs.passband_1d(kv[..., i], h, filt, levels) for i in range(3)],
                                  axis=0)
    (KX, KY, KZ), Cd, Cp = coarse_fft_symbols(nc, h_lo, F, fit_d, fit_p, pk, dec)
    fl = onp.fft.rfftn(eps_lo)
    cd = onp.fft.irfftn(Cd * fl, s=eps_lo.shape)
    cp = onp.stack([onp.fft.irfftn(1j * Kc * Cp * fl, s=eps_lo.shape) for Kc in (KX, KY, KZ)])
    P = jax.jit(lambda c: rs.prolong_dual(c, filt, levels, (n,) * 3))
    pd = onp.asarray(P(jnp.asarray(cd)))
    pp = onp.stack([onp.asarray(P(jnp.asarray(c))) for c in cp])
    fd, fp = onp.asarray(fine["delta"]), onp.asarray(fine["psi"])
    return fd + pd, fp + pp, dict(fine_delta=fd, fine_psi=fp, coarse_delta=pd, coarse_psi=pp)
