"""Gate of PGD in the production mosaic (2026-11-02; LH_PGD, hyppm/gravity/pgd.py): on a small lightcone build (default 2 x 2 x 1 of
C = 128 + 24, open tile, HEFT, one GPU), (1) the forward with alpha = 0 vs alpha = alpha0 (the field moves); (2) finite differences of
U = <ct, g(eps; alpha)> in alpha against last["g_pgd"]; (3) FD along a smooth noise direction against <grad_eps U, v> with PGD on (the
chain through the deposit, potential, gather, crossing and ICs); (4) the time of forward / gradient with PGD on.
    LH_TRACER=heft CH_GHOST=8 python gate_lc_pgd.py -> results/gate_lc_pgd_*.json
Env: BENCH_C (128), BENCH_B (24), LH_NCH (chunks per side: 2), R_S (smoothing of the FD direction, 30 Mpc/h).
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

os.environ.setdefault("LH_NCH", "2")
os.environ.setdefault("LH_NDEV", "1")
os.environ.setdefault("LH_TRACER", "heft")
os.environ.setdefault("CH_GHOST", "8")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
assert LH.PGD_MODE in ("on", "auto"), "run with LH_PGD on"
Mdl = LH.build(C, B)
shape = Mdl["shape"]
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
rec = dict(C=C, B=B, nch=os.environ["LH_NCH"], alpha0=LH.PGD_ALPHA0, k_l=LH.PGD_KL, k_s=LH.PGD_KS)


def U(alpha, e=eps):
    g, m = Mdl["forward"](e, pgd_alpha=alpha)
    return float(jnp.sum(jnp.asarray(ct) * jnp.asarray(g))), onp.asarray(g), onp.asarray(m)


t0 = time.time(); u0, g0, m0 = U(0.0); t_first = time.time() - t0
ua, ga, ma = U(LH.PGD_ALPHA0)
rec["alpha_effect"] = dict(rel_rms_galaxy=float(onp.sqrt(((ga - g0) ** 2).mean()) / onp.sqrt((g0 ** 2).mean())),
                           rel_rms_matter=float(onp.sqrt(((ma - m0) ** 2).mean()) / onp.sqrt((m0 ** 2).mean())), dU=ua - u0)
print(f"alpha 0 -> {LH.PGD_ALPHA0}: galaxy field rel rms change {rec['alpha_effect']['rel_rms_galaxy']:.3e}, matter {rec['alpha_effect']['rel_rms_matter']:.3e}", flush=True)
t0 = time.time()
g, m, cache = Mdl["forward"](eps, keep=True, pgd_alpha=LH.PGD_ALPHA0)
jax.block_until_ready(g); t_fwd = time.time() - t0
t0 = time.time()
ge = Mdl["grad_through"](eps, ct, cache, pgd_alpha=LH.PGD_ALPHA0)
jax.block_until_ready(ge); t_grad_first = time.time() - t0
g_alpha = Mdl["last"]["g_pgd"]
g, m, cache = Mdl["forward"](eps, keep=True, pgd_alpha=LH.PGD_ALPHA0); jax.block_until_ready(g)
t0 = time.time(); ge = Mdl["grad_through"](eps, ct, cache, pgd_alpha=LH.PGD_ALPHA0); jax.block_until_ready(ge); t_grad = time.time() - t0   # warm
fda = {}
for h in (4e-3, 2e-3, 1e-3):
    up, _, _ = U(LH.PGD_ALPHA0 + h); um, _, _ = U(LH.PGD_ALPHA0 - h)
    fda[h] = (up - um) / (2 * h)
rec["alpha_gradient"] = dict(analytic=float(g_alpha), fda={str(h): v for h, v in fda.items()},
                             best_rel=min(abs(v - g_alpha) / max(abs(g_alpha), 1e-30) for v in fda.values()))
print(f"dU/dalpha: analytic {g_alpha:.6e}, FD {fda}, best rel {rec['alpha_gradient']['best_rel']:.2e}", flush=True)
RS = float(os.environ.get("R_S", 30.0))
# (the noise-direction FD below with a unit-rms smoothed v is a hugely nonlinear kick -- gate_lc_grad_fd_smooth.py's note; the
# standard gate is the reference for the eps gradient, this block is kept as a smoke only)
k1 = [2 * onp.pi * onp.fft.fftfreq(n_, LH.DX) for n_ in shape[:2]] + [2 * onp.pi * onp.fft.rfftfreq(shape[2], LH.DX)]
K2 = k1[0][:, None, None] ** 2 + k1[1][None, :, None] ** 2 + k1[2][None, None, :] ** 2
v = jnp.fft.irfftn(jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(5), shape, LH.DT)) * jnp.asarray(onp.exp(-0.5 * K2 * RS ** 2)), s=shape)
v = v / jnp.sqrt(jnp.mean(v ** 2))
gv = float(jnp.sum(jnp.asarray(ge) * v))
fde = {}
for h in (0.05, 0.02):
    up, _, _ = U(LH.PGD_ALPHA0, eps + h * v); um, _, _ = U(LH.PGD_ALPHA0, eps - h * v)
    fde[h] = (up - um) / (2 * h)
rec["eps_gradient"] = dict(analytic=gv, fde={str(h): val for h, val in fde.items()}, best_rel=min(abs(val - gv) / max(abs(gv), 1e-30) for val in fde.values()))
print(f"<grad_eps U, v>: analytic {gv:.6e}, FD {fde}, best rel {rec['eps_gradient']['best_rel']:.2e}", flush=True)
rec["timing_pgd_on"] = dict(t_forward=t_fwd, t_grad_warm=t_grad, t_grad_first=t_grad_first, t_first=t_first)
print(f"PGD on: forward {t_fwd:.2f} s, gradient warm {t_grad:.2f} s (first {t_grad_first:.1f} s)", flush=True)
json.dump(rec, open(REPO / "results" / f"gate_lc_pgd_C{C}B{B}_{os.environ['LH_NCH']}x{os.environ['LH_NCH']}x1.json", "w"), indent=1)
print("wrote")
