"""Gate of the in-loop PGD GAIN BANK in the production mosaic (2026-11-06, user: "port the gains to the mosaic and lightcone";
LH_PGD_KIND=bank, hyppm/gravity/pgd.py fit_band_bank / make_bank_open; documentation/P3M_VS_PGD_2026-11-02.md sec 8). On a small
lightcone build (default 2 x 2 x 1 of C = 128 + 24, open tile, convf, HEFT, one GPU):
  (1) the forward at gains 0 vs the calibrated default (the field moves; matter and galaxy rel rms change);
  (2) dU/dg_j from the adjoint (last["g_pgd"], a vector) against central finite differences in every gain;
  (3) a smoke FD of the eps gradient along a smooth direction (the standard eps gate is gate_lc_grad_fd_smooth.py);
  (4) forward / warm gradient time with the bank on.
    LH_PGD_KIND=bank LH_TRACER=heft CH_GHOST=8 python gate_lc_bank.py -> results/gate_lc_bank_*.json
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
os.environ.setdefault("LH_PGD_KIND", "bank")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
assert LH.PGD_MODE in ("on", "auto") and LH.PGD_KIND == "bank", "run with LH_PGD on and LH_PGD_KIND=bank"
Mdl = LH.build(C, B)
shape = Mdl["shape"]
g0v = onp.asarray(LH.PGD_ALPHA0, onp.float64); NG = len(g0v)
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
rec = dict(C=C, B=B, nch=os.environ["LH_NCH"], gains0=g0v.tolist(), bank=LH.PGD_BANK, kind=LH.PGD_KIND)


def U(gains, e=eps):
    g, m = Mdl["forward"](e, pgd_alpha=jnp.asarray(gains, LH.DT))
    return float(jnp.sum(jnp.asarray(ct, jnp.float64) * jnp.asarray(g, jnp.float64))), onp.asarray(g), onp.asarray(m)


t0 = time.time(); u0, ga0, ma0 = U(onp.zeros(NG)); t_first = time.time() - t0
ua, ga, ma = U(g0v)
sm = lambda a: float(onp.sqrt((onp.asarray(a, onp.float64) ** 2).mean()))
rec["gain_effect"] = dict(rel_rms_galaxy=sm(ga - ga0) / sm(ga0), rel_rms_matter=sm(ma - ma0) / sm(ma0), dU=ua - u0)
print(f"[gate] gains 0 -> {onp.round(g0v, 4)}: galaxy rel rms change {rec['gain_effect']['rel_rms_galaxy']:.3e}, matter {rec['gain_effect']['rel_rms_matter']:.3e}", flush=True)
t0 = time.time(); g, m, cache = Mdl["forward"](eps, keep=True, pgd_alpha=jnp.asarray(g0v, LH.DT)); jax.block_until_ready(g); t_fwd = time.time() - t0
t0 = time.time(); ge = Mdl["grad_through"](eps, ct, cache, pgd_alpha=jnp.asarray(g0v, LH.DT)); jax.block_until_ready(ge); t_grad_first = time.time() - t0
gA = onp.asarray(Mdl["last"]["g_pgd"], onp.float64)
g, m, cache = Mdl["forward"](eps, keep=True, pgd_alpha=jnp.asarray(g0v, LH.DT)); jax.block_until_ready(g)
t0 = time.time(); ge = Mdl["grad_through"](eps, ct, cache, pgd_alpha=jnp.asarray(g0v, LH.DT)); jax.block_until_ready(ge); t_grad = time.time() - t0
assert gA.shape == (NG,), gA.shape
fd = []
for j in range(NG):
    row = {}
    for h in (2e-2, 1e-2):
        e_ = onp.zeros(NG); e_[j] = h
        row[str(h)] = (U(g0v + e_)[0] - U(g0v - e_)[0]) / (2 * h)
    best = min(abs(v - gA[j]) / max(abs(gA[j]), 1e-30) for v in row.values())
    fd.append(dict(band=j, analytic=float(gA[j]), fd=row, best_rel=best))
    print(f"[gate] dU/dg_{j}: analytic {gA[j]:+.6e}, FD {row}, best rel {best:.2e}", flush=True)
rec["gain_gradient"] = fd
rec["gain_gradient_max_rel"] = max(r["best_rel"] for r in fd)
RS = float(os.environ.get("R_S", 30.0))
k1 = [2 * onp.pi * onp.fft.fftfreq(n_, LH.DX) for n_ in shape[:2]] + [2 * onp.pi * onp.fft.rfftfreq(shape[2], LH.DX)]
K2 = k1[0][:, None, None] ** 2 + k1[1][None, :, None] ** 2 + k1[2][None, None, :] ** 2
v = jnp.fft.irfftn(jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(5), shape, LH.DT)) * jnp.asarray(onp.exp(-0.5 * K2 * RS ** 2)), s=shape)
v = v / jnp.sqrt(jnp.mean(v ** 2))
gv = float(jnp.sum(jnp.asarray(ge, jnp.float64) * jnp.asarray(v, jnp.float64)))
fde = {}
for h in (0.02, 0.01):
    fde[str(h)] = (U(g0v, eps + h * v)[0] - U(g0v, eps - h * v)[0]) / (2 * h)
rec["eps_gradient_smoke"] = dict(analytic=gv, fd=fde, best_rel=min(abs(val - gv) / max(abs(gv), 1e-30) for val in fde.values()))
print(f"[gate] <grad_eps U, v> (smoke): analytic {gv:.6e}, FD {fde}, best rel {rec['eps_gradient_smoke']['best_rel']:.2e}", flush=True)
rec["timing"] = dict(t_forward=t_fwd, t_grad_warm=t_grad, t_grad_first=t_grad_first, t_first=t_first)
print(f"[gate] bank on: forward {t_fwd:.2f} s, gradient warm {t_grad:.2f} s (first {t_grad_first:.1f} s)", flush=True)
out = REPO / "results" / f"gate_lc_bank_C{C}B{B}_{os.environ['LH_NCH']}x{os.environ['LH_NCH']}x1.json"
json.dump(rec, open(out, "w"), indent=1)
print("[gate] wrote", out)
