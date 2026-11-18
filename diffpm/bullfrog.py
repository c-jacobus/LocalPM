"""BullFrog step coefficients for DiffPM, from the growth tables (no DISCO-DJ).

BullFrog (Rampf, List, Hahn 2025) is a drift-kick-drift step in the time variable D (the linear growth), on x and pi = dx/dD:

    x_mid   = x_n + dD/2 pi_n
    pi_n+1  = alpha pi_n + beta A(x_mid),        A = -grad phi,  grad^2 phi = delta   (the model's force normalisation)
    x_n+1   = x_mid + dD/2 pi_n+1

Derivation of (alpha, beta) used here (documentation/DIFFPM_DESIGN.md sec 3): in D-time the equation of motion is
pi' = -(g / D) (pi - A / D), g = 3/2 Omega_m(a) / f^2, and on the 2LPT trajectory x = q + D psi_1 + D2(D) psi_2 the acceleration is
A = D psi_1 + (D2 - D^2) psi_2. Requiring the kick to return the 2LPT momentum pi = psi_1 + D2'(D) psi_2 exactly at D_n+1, for the
mid-point state the first drift produces from the exact state at D_n, gives two conditions (the psi_1 and psi_2 coefficients):

    alpha + beta D_mid = 1
    beta = (D2'(D_n+1) - D2'(D_n)) / (D2(D_n) - D_n D2'(D_n) - D_mid^2),      D_mid = D_n + dD / 2,   D2' = dD2 / dD1

so the step is exact for Zel'dovich AND second-order growth in any background the Cosmology object describes (LCDM, w0-wa, a
registered modified-growth mu(a)): nothing here assumes LCDM.
"""
from __future__ import annotations

import numpy as np


def schedule(cosmo, a_ini, a_end, n_steps, D_nodes=None):
    """-> dict(alpha, beta, ddrift1, ddrift2, all_a, all_D): n_steps steps uniform in D between a_ini and a_end (or the given D nodes).
    Same keys and meaning as the engine's schedule (the four per-step constants the scan uses are (ddrift1, ddrift2, alpha, beta))."""
    if D_nodes is None:
        D_nodes = np.linspace(float(cosmo.Dplus(a_ini)), float(cosmo.Dplus(a_end)), n_steps + 1)
    D = np.asarray(D_nodes, float)
    a = cosmo.a_of_D(D)
    a[0], a[-1] = a_ini, a_end                              # the end epochs exactly (the inverse table is accurate to ~1e-10)
    D2 = cosmo.D2plus(a)
    D2p = cosmo.dD2_dD(a)
    dD = np.diff(D)
    Dm = D[:-1] + 0.5 * dD
    beta = (D2p[1:] - D2p[:-1]) / (D2[:-1] - D[:-1] * D2p[:-1] - Dm ** 2)
    alpha = 1.0 - beta * Dm
    return dict(alpha=alpha, beta=beta, ddrift1=0.5 * dD, ddrift2=0.5 * dD, all_a=a, all_D=D)


def schedule_segments(cosmo, segments):
    """segments: [(a_lo, a_hi, n_steps), ...] contiguous in a: each uniform in D (the two-segment lightcone schedules)."""
    nodes = [float(cosmo.Dplus(segments[0][0]))]
    for a_lo, a_hi, n in segments:
        nodes += list(np.linspace(float(cosmo.Dplus(a_lo)), float(cosmo.Dplus(a_hi)), n + 1)[1:])
    return schedule(cosmo, segments[0][0], segments[-1][1], len(nodes) - 1, D_nodes=np.asarray(nodes))


def initial_momentum_coeff(cosmo, a_ini):
    """the 2LPT start: x = q + D psi_1 + D2 psi_2,  pi = psi_1 + (dD2/dD) psi_2  -> (D, D2, dD2/dD) at a_ini."""
    return float(cosmo.Dplus(a_ini)), float(cosmo.D2plus(a_ini)), float(cosmo.dD2_dD(a_ini))
