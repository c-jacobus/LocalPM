"""The FFT-based IC baseline used to price the FFT-free path (FFT_FREE_IC_RESULTS.md, production
benchmark): white noise -> delta_L, Psi^(1), Psi^(2) on a periodic box, DISCO-DJ conventions
(`investigations/local_2lpt.fft_2lpt`), written to be as lean as an FFT method can be on one GPU:

  * runs in the input's precision -- `fft_2lpt` builds its kernels in float64, so a float32 call
    silently becomes complex128 (and needs 34 GiB of temporaries at 512^3, dealiased);
  * the 3/2-rule dealiasing is applied term by term (three padded diagonal tidal fields held, the
    off-diagonals streamed), so the padded working set stays ~6 fields of (3/2 N)^3;
  * gradient/second-derivative kernels are the spectral i k with the Nyquist plane of the
    differentiated axis zeroed (DISCO-DJ's gradient_kernel order 0).

Validated against `fft_2lpt` (tests in the production benchmark). Not used by the FFT-free path.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp


def _k(n, h, dtype):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    g1 = onp.where(onp.abs(onp.fft.fftfreq(n)) == 0.5, 0.0, k1)       # Nyquist-zeroed gradient
    gz = onp.where(onp.abs(onp.fft.rfftfreq(n)) == 0.5, 0.0, kz)
    K2 = k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2
    inv = onp.where(K2 > 0, -1.0 / onp.where(K2 > 0, K2, 1.0), 0.0)
    g = [jnp.asarray(g1[:, None, None], dtype), jnp.asarray(g1[None, :, None], dtype),
         jnp.asarray(gz[None, None, :], dtype)]
    return g, jnp.asarray(inv, dtype), onp.sqrt(K2)


def _pad(f, n, m):
    """rfft layout (n, n, n//2+1) -> (m, m, m//2+1), zero-filled, with the real-space scale kept."""
    h = n // 2
    out = jnp.zeros((m, m, m // 2 + 1), f.dtype)
    out = out.at[:h, :h, :h + 1].set(f[:h, :h, :h + 1])
    out = out.at[-h:, :h, :h + 1].set(f[-h:, :h, :h + 1])
    out = out.at[:h, -h:, :h + 1].set(f[:h, -h:, :h + 1])
    out = out.at[-h:, -h:, :h + 1].set(f[-h:, -h:, :h + 1])
    return out * (m / n) ** 3


def _crop(F, n, m):
    h = n // 2
    top = jnp.concatenate([F[:h, :h, :h + 1], F[-h:, :h, :h + 1]], 0)
    bot = jnp.concatenate([F[:h, -h:, :h + 1], F[-h:, -h:, :h + 1]], 0)
    return jnp.concatenate([top, bot], 1) * (n / m) ** 3


def fft_ic(eps, h, pk, dealias=True):
    """eps (n^3, unit white) -> (delta_L, psi_1 (3,n,n,n), psi_2_ex (3,n,n,n)), eps's precision."""
    n = eps.shape[0]
    rdt = eps.dtype
    cdt = jnp.complex64 if rdt == jnp.float32 else jnp.complex128
    g, inv, Kmag = _k(n, h, rdt)
    T = jnp.asarray(onp.where(Kmag > 0, onp.sqrt(pk(onp.where(Kmag > 0, Kmag, 1.0)) / h ** 3), 0.0),
                    rdt)
    irf = lambda F, s=n: jnp.fft.irfftn(F, s=(s,) * 3).astype(rdt)
    fd = (T * jnp.fft.rfftn(eps)).astype(cdt)
    dL = irf(fd)
    fphi = inv * fd                                              # phi1 = -delta/k^2
    psi1 = jnp.stack([irf(-1j * gi * fphi) for gi in g])        # -grad phi1
    m = 3 * n // 2 if dealias else n
    P = (lambda F: _pad(F, n, m)) if dealias else (lambda F: F)

    def dd(i, j):                                                # phi1_,ij on the (padded) grid
        return irf(P(-(g[i] * g[j]) * fphi), m)
    diag = [dd(0, 0), dd(1, 1), dd(2, 2)]
    S2 = diag[0] * diag[1] + diag[0] * diag[2] + diag[1] * diag[2]
    del diag
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        S2 = S2 - dd(i, j) ** 2
    FS2 = jnp.fft.rfftn(S2).astype(cdt)
    if dealias:
        FS2 = _crop(FS2, n, m)
    fphi2 = inv * FS2
    psi2 = jnp.stack([irf(1j * gi * fphi2) for gi in g])        # +grad phi2
    return dL, psi1, psi2
