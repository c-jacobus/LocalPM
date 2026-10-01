"""End-to-end forward/gradient timing for every LOS-deposit variant, at the production config.

The deposit is 81.5% of a gradient here (`paint_profile_forward.py`), so this is the table that
decides the inference loop's cost. Accuracy is measured against the exact per-particle stencil on
the SAME particles and weights, so nothing but the deposit differs.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic
from hyppm.inference.heft_rsd_forward import build_q_grid, CS, LOS
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import (deposit_los_gauss_exact, deposit_los_dispersion, deposit_los_binned,
                          build_los_svd_basis, deposit_los_svd, deposit_plain)
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.run_no_split_smooth import run_no_split_at_s

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 128
BOX, N_S = 250.0, 8.0
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)


def timeit(f, n=3):
    r = f(); jax.block_until_ready(r)
    ts = []
    for _ in range(n):
        t0 = time.time(); r = f(); jax.block_until_ready(r); ts.append(time.time() - t0)
    return min(ts)


def main():
    dx = BOX / RES
    lam = onp.pi / (2 * dx)
    cosmo = hc.build_cosmo()
    q_flat = build_q_grid(RES, BOX).reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(cosmo.Dplusda(1.0)); aH = 100.0 * float(cosmo.E(1.0))
    s2x, x2s, lp, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x0 = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    bias = ARMS["full"]

    def state(xx, worder):
        dL = jnp.fft.irfftn(x2s(xx), s=(RES,) * 3)
        psi_1, _ = fft_2lpt(dL, BOX)
        out = run_no_split_at_s(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, BOX, RES, hc.A_INI,
                                1.0, N_S, cs=CS, tau=tau, dtype_num=64, worder=worder, n_max=8)
        psi = wrap_pm_diff(out["pos"] - q_flat, BOX)
        pos_s = q_flat + psi + jnp.sum(out["pi"] * LOS, -1, keepdims=True) * growth * LOS
        ops = build_operators_jax(dL, BOX, lam)
        sx = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1)
        w = sum(bias[n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
        return pos_s, w, sx

    # sigma population for the SVD basis, taken at the truth (a fixed basis; it is a
    # representation of the KERNEL family, not of the field, so it does not need re-fitting)
    _p, _w, sx0 = jax.lax.stop_gradient(state(x0, 3))
    sig_np = onp.asarray(sx0)
    print(f"=== LOS deposit variants, RES={RES}, {RES**3/1e6:.1f}M particles, L={BOX} ===")
    print(f"    sigma_x/dx: median {onp.median(sig_np)/dx:.2f}, p99 "
          f"{onp.percentile(sig_np,99)/dx:.2f}, max {sig_np.max()/dx:.2f}")
    svd = {M: build_los_svd_basis(sig_np, dx, n_cells=24, n_modes=M) for M in (3, 5, 7, 9)}
    sb6 = onp.geomspace(sig_np.min() * 0.98, sig_np.max() * 1.02, 6)

    def make(kind, worder=3):
        def fwd(xx):
            pos_s, w, sx = state(xx, worder)
            if kind == "plain":
                return deposit_plain(pos_s, w, RES, BOX, worder=worder)
            if kind == "gh7":
                return deposit_los_dispersion(pos_s, w, LOS, sx, RES, BOX, n_q=7, worder=worder)
            if kind.startswith("exact"):
                return deposit_los_gauss_exact(pos_s, w, LOS, sx, RES, BOX,
                                               n_cells=int(kind[5:]), worder=worder)
            if kind == "bin6":
                return deposit_los_binned(pos_s, w, sx, RES, BOX, sb6, worder=worder)
            return deposit_los_svd(pos_s, w, sx, RES, BOX, svd[int(kind[3:])], worder=worder)
        return fwd, jax.grad(lambda xx: jnp.sum(fwd(xx) ** 2))

    ref_fwd, _ = make("exact24")
    ref = jax.lax.stop_gradient(ref_fwd(x0)); jax.block_until_ready(ref)
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, d=dx); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=dx)
    KX = k1[:, None, None] + 0 * kz[None, None, :]; KY = k1[None, :, None] + 0 * kz[None, None, :]
    KZ = kz[None, None, :] + 0 * k1[:, None, None]
    km = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    mu = onp.where(km > 0, onp.abs(KZ) / onp.maximum(km, 1e-30), 0.0)
    wk = onp.full(km.shape, 2.0); wk[..., 0] = 1.0; wk[..., -1] = 1.0
    R = onp.asarray(jnp.fft.rfftn(ref))

    def err(a, kcut):
        A = onp.asarray(jnp.fft.rfftn(a))
        ed = onp.geomspace(km[km > 0].min(), kcut, 7); wo = 0.0
        for i in range(6):
            for j in range(4):
                m = ((km >= ed[i]) & (km < ed[i + 1]) & (mu >= j / 4) & (mu < (j + 1) / 4))
                if m.sum() < 8:
                    continue
                pa = (wk[m] * onp.abs(A[m]) ** 2).sum(); pb = (wk[m] * onp.abs(R[m]) ** 2).sum()
                if pb > 0:
                    wo = max(wo, abs(onp.sqrt(pa / pb) - 1))
        return wo

    print(f"\n    {'deposit':>14} {'worder':>7} {'scat':>5} {'fwd [s]':>8} {'grad [s]':>9} "
          f"{'grad speedup':>13} {'err k<0.40':>11} {'err k<0.30':>11}")
    base_g = None
    for kind, worder, nsc in (("exact16", 3, 33), ("exact10", 3, 21), ("gh7", 3, 7),
                              ("bin6", 3, 6), ("svd3", 3, 4), ("svd5", 3, 6), ("svd7", 3, 8),
                              ("svd9", 3, 10), ("svd5", 2, 6), ("plain", 3, 1)):
        f, g = make(kind, worder)
        tf = timeit(lambda: f(x0)); tg = timeit(lambda: g(x0))
        e = jax.lax.stop_gradient(f(x0))
        if base_g is None:
            base_g = tg
        print(f"    {kind:>14} {worder:>7} {nsc:>5} {tf:8.2f} {tg:9.2f} "
              f"{base_g/tg:12.2f}x {err(e, onp.pi*RES/BOX/4):11.2e} {err(e, 0.30):11.2e}")


if __name__ == "__main__":
    main()
