"""Gate of the FFT-free PGD (hyppm/gravity/pgd.py), 2026-11-02: (1) the Gaussian-sum fit of K = O_l O_s / k^2 over the band; (2) on the
fid512 z = 0 state (periodic 1 Gpc/h box, 512^3), the displacement from the fitted kernel + derivative taps + CIC gather against the exact
FFT form (pp_pgd_fid512.py's), as rms of the displacement difference and as P / 1 - r of the displaced field vs the Quijote truth; (3) the
open-mesh form on a chunk-sized sub-box against the periodic form in its core (the production geometry: L = 560, B = 24 buffer).
    python gate_pgd_kernel.py -> results/gate_pgd_kernel.json
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pgd as PG
from hyppm.lightcone import chunk_hmc_mosaic as M

REPO = Path(__file__).resolve().parents[1]
RES, BOX = 512, 1000.0
DX = BOX / RES
CH = 2 ** 21
rec = {}
t0 = time.time()
sd, info = PG.fit_kernel(DX)
rec["fit"] = info
print(f"fit: {info['n_terms']} Gaussians, sigmas {min(info['sigmas']):.2f}-{max(info['sigmas']):.2f} Mpc/h, band err avg {info['err_avg']:.2e} max {info['err_all']:.2e}, "
      f"halo {info['halo']} cells, cancellation {info['kappa']:.1f}  ({time.time() - t0:.0f}s)", flush=True)

# ---- (2) periodic form vs the exact FFT form on the fid512 state
st = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/state_fid512_base.npy", mmap_mode="r")
x = jnp.asarray(onp.mod(onp.asarray(st[..., :3], onp.float32).reshape(-1, 3), BOX))
N = x.shape[0]
dep = lambda p: M.scatter_multi_scan(p, jnp.ones((p.shape[0], 1), jnp.float32), RES, BOX, CH, 2)[0].reshape((RES,) * 3) * jnp.float32(RES ** 3 / N) - 1.0
gath = lambda F, p: M.gather_multi(F, p, RES, BOX, CH, 2)
d0 = dep(x)
F_fit = PG.displacement_field_periodic(d0, sd)
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
kx, ky, kzz = k1[:, None, None], k1[None, :, None], kz[None, None, :]
K2 = (kx ** 2 + ky ** 2 + kzz ** 2).astype(onp.float32); K = onp.sqrt(K2)
Kk = jnp.asarray(PG.kernel_k(K).astype(onp.float32))
dk = jnp.fft.rfftn(d0)
F_fft = jnp.stack([jnp.fft.irfftn(1j * jnp.asarray(kk.astype(onp.float32)) * Kk * dk, s=(RES,) * 3) for kk in (kx, ky, kzz)], 0)
S_fit, S_fft = gath(F_fit, x), gath(F_fft, x)
rms = lambda a: float(jnp.sqrt(jnp.mean(jnp.sum(a ** 2, -1))))
rec["periodic_vs_fft"] = dict(S_rms_fft=rms(S_fft), S_rms_fit=rms(S_fit), diff_rms=rms(S_fit - S_fft), rel=rms(S_fit - S_fft) / rms(S_fft))
print("periodic fit vs FFT: |S| rms", rec["periodic_vs_fft"], flush=True)
# displaced fields vs the truth at alpha 0.015 (the default), both forms, same bands as pp_pgd_fid512
TRUTH = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/quijote_true_delta_deconv_res512_z0.npy").astype(onp.float32)
sinc = lambda v: onp.where(onp.abs(v) < 1e-12, 1.0, onp.sin(v) / onp.where(v == 0, 1.0, v))
W2 = jnp.asarray((sinc(kx * DX / 2) * sinc(ky * DX / 2) * sinc(kzz * DX / 2)).astype(onp.float32) ** 2)
wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
Tk = jnp.fft.rfftn(jnp.asarray(TRUTH)); PT = onp.asarray(wH * jnp.abs(Tk) ** 2)
BANDS = [0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, onp.pi / DX]
def score(pos):
    A = onp.asarray(jnp.fft.rfftn(dep(pos)) / W2); Pa = wH * onp.abs(A) ** 2; X = wH * (A * onp.asarray(Tk).conj()).real
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        s = (K >= lo) & (K < hi); out.append((float(lo), float(hi), float(Pa[s].sum() / PT[s].sum() - 1), float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * PT[s].sum()))))
    return out
alpha = PG.ALPHA0
rec["field_fit"] = score(jnp.mod(x + alpha * S_fit, BOX)); rec["field_fft"] = score(jnp.mod(x + alpha * S_fft, BOX))
for lab in ("field_fit", "field_fft"):
    print(lab, " ".join(f"{lo:.2g}-{hi:.2g}: {100*p:+.2f}% {r:.2e}" for lo, hi, p, r in rec[lab][3:9]), flush=True)
# ---- (3) open form on a chunk-sized sub-box (L = 560 window with B = 24 around a 512 core? use a 304 window: core 256 + 24) vs periodic
Lw, Bw = 304, 24
o = Bw                                                   # window origin so that the core [Bw, Bw+256) maps to box cells [0, 256)
xw = onp.asarray(x).reshape(RES, RES, RES, 3)
sel = onp.zeros((RES,) * 3, bool); idx = (onp.arange(-Bw, 256 + Bw) % RES); sel[onp.ix_(idx, idx, idx)] = True
xs = jnp.asarray(xw[onp.ix_(idx, idx, idx)].reshape(-1, 3))
# shift into the window frame [0, Lw dx): cells -Bw..256+Bw-1 -> 0..Lw-1 (wrap the negative part by hand)
xs = jnp.mod(xs + Bw * DX, BOX)
xs = jnp.where(xs > (Lw + 1) * DX, xs - BOX, xs)         # the wrapped high cells back below 0 + Bw dx
dep_w = lambda p: M.scatter_multi_scan(p, jnp.ones((p.shape[0], 1), jnp.float32), Lw, Lw * DX, CH, 2)[0].reshape((Lw,) * 3) * jnp.float32(RES ** 3 / N) - 1.0
F_open = PG.displacement_field_open(dep_w(xs), sd)
S_open = M.gather_multi(F_open, xs, Lw, Lw * DX, CH, 2)
S_per = gath(F_fit, x).reshape(RES, RES, RES, 3)[onp.ix_(idx, idx, idx)].reshape(-1, 3)
core = onp.zeros((Lw,) * 3, bool); core[Bw:Bw + 256, Bw:Bw + 256, Bw:Bw + 256] = True; core = core.reshape(-1)
dS = onp.asarray(S_open - jnp.asarray(S_per))
rec["open_vs_periodic_core"] = dict(rel_rms=float(onp.sqrt((dS[core] ** 2).sum(-1).mean()) / rms(S_per[core])), rel_rms_inner=float(
    onp.sqrt((dS[core] ** 2).sum(-1).mean()) / rms(S_per[core])))
# distance-from-edge profile of the error
cz = onp.indices((Lw,) * 3).reshape(3, -1).T
dist = onp.minimum(cz.min(1), Lw - 1 - cz.max(1))
prof = {int(dd): float(onp.sqrt((dS[dist == dd] ** 2).sum(-1).mean()) / rms(S_per[core])) for dd in (0, 8, 16, 24, 32, 48, 96, 150)}
rec["open_vs_periodic_edge_profile"] = prof
print("open vs periodic: core rel rms", rec["open_vs_periodic_core"]["rel_rms"], "| by distance from the window edge:", {k: f"{v:.1e}" for k, v in prof.items()}, flush=True)
json.dump(rec, open(REPO / "results" / "gate_pgd_kernel.json", "w"), indent=1)
print("wrote", time.time() - t0)
