"""Gate G2 (DESIGN_ladder_and_painting.md sec 9): wide-angle quantification.

sec 6.4's claim is a COMPETITIVE one, not merely a correctness fix: Fourier-space FoG damping
needs a single global line-of-sight axis and is plane-parallel by construction, whereas a
per-particle deposit kernel oriented along the LOCAL radial direction is exact at wide angles
with no extra machinery. This gate produces the number behind that claim.

"This gate has no pass/fail -- it produces a number for the paper." So it reports, per opening
angle, the fractional difference in `P_0`, `P_2`, `P_4` between:

  local-LOS  : `los_hat = (x - x_obs)/|x - x_obs|` per particle, for BOTH the redshift-space
               shift and the dispersion smearing (`paint_deposit.deposit_los_dispersion` already
               takes an `(n,3)` los, so this is the same code path, not a second implementation);
  global-axis: `los_hat = z_hat` for every particle, the plane-parallel approximation.

SCOPE, stated rather than buried: a periodic box with an observer in it is not a self-consistent
lightcone -- the deposit still wraps, and no evolution-along-the-lightcone is applied. This
measures the angular treatment of the DEPOSIT KERNEL alone, holding the dynamics fixed, which is
exactly the quantity sec 6.4 makes its claim about. The dynamics are run ONCE and only the shift
and deposit are redone per arm, so no arm differs in anything else.

Multipoles are measured against the GLOBAL z axis in both arms, since that is the axis an
analysis pipeline would assume.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic
from hyppm.inference.heft_rsd_forward import build_q_grid, CS, WORDER
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import deposit_los_dispersion
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.run_no_split_smooth import run_no_split_at_s

RES, BOX, N_S, N_Q = 128, 250.0, 8, 7
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
ANGLES = (5.0, 15.0, 30.0, 45.0)
N_KB, N_MU = 10, 8


def multipoles(field, boxsize, k_max):
    """P_0, P_2, P_4 against the global z axis, from (k, mu) bins -- aggregate power first."""
    res = field.shape[0]
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, d=boxsize / res)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=boxsize / res)
    KX = k1[:, None, None] + 0 * kz[None, None, :]
    KY = k1[None, :, None] + 0 * kz[None, None, :]
    KZ = kz[None, None, :] + 0 * k1[:, None, None]
    kmag = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    mu = onp.where(kmag > 0, KZ / onp.maximum(kmag, 1e-30), 0.0)
    w = onp.full(kmag.shape, 2.0)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    P = onp.abs(onp.fft.rfftn(onp.asarray(field))) ** 2
    edges = onp.geomspace(2 * onp.pi / boxsize, k_max, N_KB + 1)
    out = []
    for i in range(N_KB):
        sel = (kmag >= edges[i]) & (kmag < edges[i + 1])
        if sel.sum() < 8:
            out.append((onp.nan,) * 4)
            continue
        # mu-binned mean power, then Legendre-weighted sum (2l+1) * <P L_l> over uniform mu
        pm, mm = [], []
        for j in range(N_MU):
            m2 = sel & (onp.abs(mu) >= j / N_MU) & (onp.abs(mu) < (j + 1) / N_MU)
            if m2.sum() < 2:
                continue
            pm.append((w[m2] * P[m2]).sum() / w[m2].sum())
            mm.append(onp.abs(mu[m2]).mean())
        pm, mm = onp.asarray(pm), onp.asarray(mm)
        if pm.size < 3:
            out.append((onp.nan,) * 4)
            continue
        L0 = onp.ones_like(mm)
        L2 = 0.5 * (3 * mm ** 2 - 1)
        L4 = (35 * mm ** 4 - 30 * mm ** 2 + 3) / 8
        out.append((onp.sqrt(edges[i] * edges[i + 1]),
                    float((pm * L0).mean()), float(5 * (pm * L2).mean()),
                    float(9 * (pm * L4).mean())))
    return onp.asarray(out)


def main():
    cosmo = hc.build_cosmo()
    lam = onp.pi / (2 * (BOX / RES))
    q_grid = build_q_grid(RES, BOX)
    q_flat = q_grid.reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(1.0 * cosmo.Dplusda(1.0))
    aH = 100.0 * float(cosmo.E(1.0))

    _, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    s_hat = draw(onp.random.default_rng(0))
    delta_L = jnp.fft.irfftn(s_hat, s=(RES,) * 3)
    psi_1, _ = fft_2lpt(delta_L, BOX)
    t0 = time.time()
    out = run_no_split_at_s(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, BOX, RES, hc.A_INI, 1.0,
                            float(N_S), cs=CS, tau=tau, dtype_num=64, worder=WORDER, n_max=N_S)
    psi_tot = wrap_pm_diff(out["pos"] - q_flat, BOX)
    x_real = q_flat + psi_tot
    pi = out["pi"]
    ops = build_operators_jax(delta_L, BOX, lam)
    sigma_x = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1)
    wgt = sum(ARMS["full"][n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
    print(f"=== Gate G2 wide-angle (RES={RES}, L={BOX}, N_s={N_S}, n_q={N_Q}) ===")
    print(f"    dynamics run once in {time.time()-t0:.1f}s; only the shift + deposit differ "
          f"between arms")
    print(f"    sigma_x median {float(jnp.median(sigma_x)):.3f} Mpc/h, "
          f"RSD shift rms {float(jnp.sqrt(jnp.mean((pi*growth)**2))):.3f} Mpc/h")

    zhat = jnp.asarray([0.0, 0.0, 1.0])
    k_rep = onp.pi * RES / BOX / 4.0
    print(f"\n    reporting |P_l(local)/P_l(global) - 1| over k < {k_rep:.3f}, "
          f"{N_KB} k-bins x {N_MU} mu-bins\n")
    # `P_2` passes through zero, so `P_2(local)/P_2(global) - 1` has a near-zero denominator
    # and is not a usable statistic -- the same class of error as a per-mode ratio. Quote the
    # difference normalized by `P_0`, which is positive definite: `(P_l^loc - P_l^glob)/P_0^glob`.
    print(f"    {'half-angle':>11} {'R_obs':>9} | {'max dP_0/P_0':>12} {'max dP_2/P_0':>12} "
          f"{'max dP_4/P_0':>12} | {'dP_2/P_0 @k~0.1':>16} {'max|P_2 ratio-1|':>17}")
    # global-axis arm is angle-independent: one deposit
    d_glob = deposit_los_dispersion(x_real + jnp.sum(pi * zhat, axis=-1, keepdims=True)
                                    * growth * zhat, wgt, zhat, sigma_x, RES, BOX, n_q=N_Q,
                                    worder=WORDER)
    m_glob = multipoles(d_glob, BOX, k_rep)
    for ang in ANGLES:
        # observer on the -z axis so the box centre subtends the requested half-angle
        R = (BOX / 2.0) / onp.tan(onp.deg2rad(ang))
        x_obs = jnp.asarray([BOX / 2.0, BOX / 2.0, -R])
        d = x_real - x_obs
        los = d / jnp.linalg.norm(d, axis=-1, keepdims=True)
        x_s = x_real + jnp.sum(pi * los, axis=-1, keepdims=True) * growth * los
        d_loc = deposit_los_dispersion(x_s, wgt, los, sigma_x, RES, BOX, n_q=N_Q, worder=WORDER)
        m_loc = multipoles(d_loc, BOX, k_rep)
        p0 = m_glob[:, 1]
        rn = [onp.nanmax(onp.abs((m_loc[:, j] - m_glob[:, j]) / p0)) for j in (1, 2, 3)]
        bad = onp.nanmax(onp.abs(m_loc[:, 2] / m_glob[:, 2] - 1))
        i01 = int(onp.nanargmin(onp.abs(m_loc[:, 0] - 0.1)))
        d2 = (m_loc[i01, 2] - m_glob[i01, 2]) / p0[i01]
        print(f"    {ang:10.0f} deg {R:9.1f} | {rn[0]:12.4f} {rn[1]:12.4f} {rn[2]:12.4f} | "
              f"{d2:+16.4f} {bad:17.2f}")
    print("\n    The quadrupole is the most affected multipole, as sec 9 anticipates. No "
          "pass/fail;\n    these are the numbers sec 6.4's wide-angle claim rests on. The last "
          "column shows why it is\n    quoted against P_0: the raw P_2 ratio is unusable "
          "wherever P_2 crosses zero.")


if __name__ == "__main__":
    main()
