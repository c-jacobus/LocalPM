"""Initial conditions for the fluid prototype (FFT, prototype only -- production ICs are the FFT-free hyppm/ic path).

Conventions are DISCO-DJ's / hyppm/ic/lpt2.py's (CLAUDE.md "2LPT kernels"):
    phi1 = -delta/k^2, psi_1 = -grad phi1;  S2 = sum_{i<j} [phi1_ii phi1_jj - phi1_ij^2];  phi2 = -S2/k^2, psi_2 = +grad phi2 (BARE),
    x = q + D psi_1 + D2 psi_2,  pi = dx/dD = psi_1 + (dD2/dD) psi_2,  D2 -> -(3/7) D^2.
S2 is the same-resolution (aliased) product, which is adequate at a = 0.1 for a prototype.
"""
from __future__ import annotations

import numpy as onp


def _kvecs(shape, dx):
    kx = 2 * onp.pi * onp.fft.fftfreq(shape[0], d=dx)[:, None, None]
    ky = 2 * onp.pi * onp.fft.fftfreq(shape[1], d=dx)[None, :, None]
    kz = 2 * onp.pi * onp.fft.rfftfreq(shape[2], d=dx)[None, None, :]
    return kx, ky, kz


def gaussian_delta(shape, dx, pk, seed=0):
    """unit-growth (a = 1) linear density on the grid with power pk(k) [(Mpc/h)^3]; white noise in real space (any seed)."""
    rng = onp.random.default_rng(seed)
    w = rng.standard_normal(shape)
    kx, ky, kz = _kvecs(shape, dx)
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    vol = onp.prod(shape) * dx ** 3
    amp = onp.where(k > 0, onp.sqrt(pk(onp.where(k > 0, k, 1.0)) / dx ** 3), 0.0)   # <|d_k|^2> = P N / dx^3 per rfft mode
    return onp.fft.irfftn(onp.fft.rfftn(w) * amp, s=shape)


def lpt2(delta, dx):
    """-> psi_1, psi_2 (BARE), each (3, *shape), spectral derivatives."""
    shape = delta.shape
    kx, ky, kz = _kvecs(shape, dx)
    ks = (kx, ky, kz)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    inv = onp.where(k2 > 0, -1.0 / onp.where(k2 > 0, k2, 1.0), 0.0)
    fphi1 = inv * onp.fft.rfftn(delta)
    psi1 = onp.stack([onp.fft.irfftn(-1j * ks[a] * fphi1, s=shape) for a in range(3)])
    ph = {}
    for i in range(3):
        for j in range(i, 3):
            ph[i, j] = onp.fft.irfftn(-ks[i] * ks[j] * fphi1, s=shape)
    S2 = (ph[0, 0] * ph[1, 1] - ph[0, 1] ** 2) + (ph[0, 0] * ph[2, 2] - ph[0, 2] ** 2) + (ph[1, 1] * ph[2, 2] - ph[1, 2] ** 2)
    fphi2 = inv * onp.fft.rfftn(S2)
    psi2 = onp.stack([onp.fft.irfftn(1j * ks[a] * fphi2, s=shape) for a in range(3)])
    return psi1, psi2


def lattice(shape, dx):
    g = onp.meshgrid(*[onp.arange(n) * dx for n in shape], indexing="ij")
    return onp.stack([a.ravel() for a in g], axis=1)


def particles_2lpt(psi1, psi2, dx, D, D2, dD2):
    """(x, pi) of one particle per cell on the lattice q = i dx, wrapped into the box."""
    shape = psi1.shape[1:]
    q = lattice(shape, dx)
    p1, p2 = psi1.reshape(3, -1).T, psi2.reshape(3, -1).T
    L = onp.asarray(shape) * dx
    return onp.mod(q + D * p1 + D2 * p2, L), p1 + dD2 * p2
