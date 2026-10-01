"""Where does a gradient of the RSD forward model actually spend its time?

Ablation, not a guess: time the real forward and its `jax.grad` with one stage at a time
replaced by something trivial of the same shape, so each stage's cost is the DIFFERENCE. That is
the technique this project already used to find `field_subcycle` was 99.7% of `run_no_split` at
RES_PM=512 (`profile_no_split_components.py`), and it is the only way to get a breakdown when the
stages share arrays and XLA fuses across them.

Stages: (1) 2LPT + BullFrog field solve, (2) HEFT operator construction (FFT-based), (3) the LOS
dispersion deposit.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic
from hyppm.inference.heft_rsd_forward import build_q_grid, CS, WORDER, LOS
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import deposit_los_gauss_exact, deposit_los_dispersion, deposit_plain
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.run_no_split_smooth import run_no_split_at_s

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 128
BOX = 250.0
N_S = 8.0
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
    q_grid = build_q_grid(RES, BOX); q_flat = q_grid.reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(cosmo.Dplusda(1.0)); aH = 100.0 * float(cosmo.E(1.0))
    s2x, x2s, lp, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x0 = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    bias = ARMS["full"]

    def build(stage_off=None, deposit="exact", n_cells=10, n_q=7, worder=WORDER):
        def fwd(xx):
            s_hat = x2s(xx)
            dL = jnp.fft.irfftn(s_hat, s=(RES,) * 3)
            if stage_off == "dynamics":
                psi_tot = jnp.zeros_like(q_flat) + dL.reshape(-1, 1)[:, :1] * 0.0
                pi = jnp.zeros_like(q_flat) + dL.reshape(-1, 1)[:, :1] * 1e-3
            else:
                psi_1, _ = fft_2lpt(dL, BOX)
                out = run_no_split_at_s(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, BOX, RES,
                                        hc.A_INI, 1.0, N_S, cs=CS, tau=tau, dtype_num=64,
                                        worder=worder, n_max=8)
                psi_tot = wrap_pm_diff(out["pos"] - q_flat, BOX); pi = out["pi"]
            x_real = q_flat + psi_tot
            pos_s = x_real + jnp.sum(pi * LOS, -1, keepdims=True) * growth * LOS
            if stage_off == "operators":
                w = (dL * bias["O_delta"] + bias["O_1"]).reshape(-1, 1)
                sx = jnp.full((RES ** 3,), 2.606)
            else:
                ops = build_operators_jax(dL, BOX, lam)
                sx = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1)
                w = sum(bias[n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
            if deposit == "plain" or stage_off == "deposit":
                return deposit_plain(pos_s, w, RES, BOX, worder=worder)
            if deposit == "gh":
                return deposit_los_dispersion(pos_s, w, LOS, sx, RES, BOX, n_q=n_q,
                                              worder=worder)
            return deposit_los_gauss_exact(pos_s, w, LOS, sx, RES, BOX, n_cells=n_cells,
                                           worder=worder)

        def loss(xx):
            return jnp.sum(fwd(xx) ** 2)
        return fwd, jax.grad(loss)

    print(f"=== forward / gradient cost breakdown, RES={RES}, L={BOX}, N_s={int(N_S)} ===")
    print(f"    {RES**3/1e6:.1f}M particles, TSC (worder={WORDER})\n")
    rows = []
    for lbl, kw in (("full (exact n_cells=10)", dict(deposit="exact", n_cells=10)),
                    ("full (exact n_cells=16)", dict(deposit="exact", n_cells=16)),
                    ("full (GH n_q=7)", dict(deposit="gh")),
                    ("deposit -> plain (1 scatter)", dict(stage_off="deposit")),
                    ("operators off", dict(stage_off="operators", deposit="exact",
                                           n_cells=10)),
                    ("dynamics off", dict(stage_off="dynamics", deposit="exact",
                                          n_cells=10))):
        f, g = build(**kw)
        tf = timeit(lambda: f(x0)); tg = timeit(lambda: g(x0))
        rows.append((lbl, tf, tg))
        print(f"    {lbl:30s} forward {tf:6.2f}s   grad {tg:6.2f}s   (grad/fwd {tg/tf:.1f}x)")

    base_f, base_g = rows[0][1], rows[0][2]
    print(f"\n    stage costs by difference, against 'full (exact n_cells=10)':")
    for lbl, tf, tg in rows[3:]:
        print(f"      {lbl:28s} removes {base_f-tf:6.2f}s fwd ({100*(base_f-tf)/base_f:5.1f}%), "
              f"{base_g-tg:6.2f}s grad ({100*(base_g-tg)/base_g:5.1f}%)")


if __name__ == "__main__":
    main()
