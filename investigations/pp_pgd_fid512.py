"""PGD (Dai, Feng & Seljak 2018; REALISTIC_HALO_MODEL 7.57) on the SAME axes as the P3M-in-halos runs (P3M_HALO_CORRECTION_DESIGN sec
11): the fid512 z = 0 state of our forward (lattice-indexed positions, periodic 1 Gpc/h box) displaced once by
S = -alpha grad[O_l O_s phi], grad^2 phi = delta of our own CIC deposit, O_l = exp(-k_l^2/k^2), O_s = exp(-k^4/k_s^4); then the harness
analysis (CIC + window deconvolution, 512^3) against the Quijote truth per QH band. Applied to the production baseline state AND to
the pair-corrected state, so "P3M vs PGD" and "P3M + PGD" are read off the same table.
    python pp_pgd_fid512.py STATE.npy TAG   -> results/pp_pgd_fid512_TAG.json
Env: PG_SET = "kl,ks,alpha;kl,ks,alpha;..." (default the record's two settings + alpha 0 reference).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import chunk_hmc_mosaic as M

REPO = Path(__file__).resolve().parents[1]
RES, BOX = 512, 1000.0
DX = BOX / RES
TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/quijote_true_delta_deconv_res512_z0.npy")
BANDS = [b for b in (0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0) if b < onp.pi / DX] + [onp.pi / DX]
SETS = [tuple(float(v) for v in s.split(",")) for s in os.environ.get("PG_SET", "0.35,1.6,0;0.35,1.6,0.05;0.35,1.6,0.1;0.35,3.0,0.05;0.35,3.0,0.1").split(";")]
CH = 2 ** 21

st = onp.load(sys.argv[1], mmap_mode="r")
x = onp.asarray(st[..., :3], onp.float32).reshape(-1, 3)
x = onp.mod(x - onp.floor(x.reshape(-1, 3).min(0)), BOX)             # periodic box; frame origin immaterial
N = x.shape[0]
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
kx, ky, kzz = k1[:, None, None], k1[None, :, None], kz[None, None, :]
K2 = (kx ** 2 + ky ** 2 + kzz ** 2).astype(onp.float32)
K = onp.sqrt(K2)
sinc = lambda v: onp.where(onp.abs(v) < 1e-12, 1.0, onp.sin(v) / onp.where(v == 0, 1.0, v))
W2 = jnp.asarray((sinc(kx * DX / 2) * sinc(ky * DX / 2) * sinc(kzz * DX / 2)).astype(onp.float32) ** 2)
wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0


def deposit(pos):
    cnt = jnp.zeros((RES,) * 3, jnp.float32)
    bs = N // 8
    dep = jax.jit(lambda c, p: c + M.scatter_multi_scan(p, jnp.ones((p.shape[0], 1), jnp.float32), RES, BOX, CH, 2)[0])
    for lo in range(0, N, bs):
        cnt = dep(cnt, jnp.asarray(pos[lo:lo + bs]))
    return cnt * jnp.float32(RES ** 3 / N) - 1.0


def analysis(pos):
    d = deposit(pos)
    fd = jnp.fft.rfftn(d) / W2
    return fd                                                       # deconvolved delta_k (float32)


truth_k = jnp.fft.rfftn(jnp.asarray(onp.load(TRUTH).astype(onp.float32)))
Pb_all = onp.asarray(wH * jnp.abs(truth_k) ** 2)


def score(fd):
    A = onp.asarray(fd); Pa = wH * onp.abs(A) ** 2; X = wH * (A * onp.asarray(truth_k).conj()).real
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        s = (K >= lo) & (K < hi)
        out.append(dict(k_lo=float(lo), k_hi=float(hi), P_ratio_minus_1=float(Pa[s].sum() / Pb_all[s].sum() - 1), one_minus_r=float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * Pb_all[s].sum()))))
    return out


t0 = time.time()
d0 = deposit(x)
dk = jnp.fft.rfftn(d0)
phi_k = jnp.where(K2 > 0, -dk / jnp.where(K2 > 0, K2, 1.0), 0.0)
rec = dict(state=sys.argv[1], tag=sys.argv[2], bands=BANDS, results={})
for kl, ks, alpha in SETS:
    key = f"kl{kl:g}_ks{ks:g}_a{alpha:g}"
    if alpha == 0:
        fd = jnp.fft.rfftn(d0) / W2; S_rms = 0.0; pos = x
    else:
        Ol = onp.where(K2 > 0, onp.exp(-kl ** 2 / onp.where(K2 > 0, K2, 1.0)), 0.0).astype(onp.float32)
        Os = onp.exp(-(K2 ** 2) / ks ** 4).astype(onp.float32)
        filt = jnp.asarray(Ol * Os)
        S = []
        for kk in (kx, ky, kzz):
            Sk = -alpha * 1j * jnp.asarray(kk.astype(onp.float32)) * filt * phi_k
            S.append(jnp.fft.irfftn(Sk, s=(RES,) * 3))
        Sg = jnp.stack(S, -1)                                       # (RES, RES, RES, 3) displacement on the mesh
        Sp = M.gather_multi(jnp.moveaxis(Sg, -1, 0), jnp.asarray(x), RES, BOX, CH, 2)    # CIC gather at the particles -> (N, 3)
        S_rms = float(jnp.sqrt(jnp.mean(jnp.sum(Sp ** 2, -1))))
        pos = onp.mod(x + onp.asarray(Sp, onp.float32), BOX)
        fd = analysis(pos)
    sh = score(fd)
    rec["results"][key] = dict(k_l=kl, k_s=ks, alpha=alpha, S_rms=S_rms, shells=sh)
    print(f"[{sys.argv[2]}] {key}: |S| rms {S_rms:.3f} Mpc/h | " + " ".join(f"{s['k_lo']:.2g}-{s['k_hi']:.2g}: {100*s['P_ratio_minus_1']:+.2f}% {s['one_minus_r']:.2e}" for s in sh[3:9]), flush=True)
json.dump(rec, open(REPO / "results" / f"pp_pgd_fid512_{sys.argv[2]}.json", "w"), indent=1)
print("wrote", time.time() - t0)
