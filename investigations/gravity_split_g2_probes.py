"""GRAVITY_SPLIT_SOLVER.md G2 (long-range part) -- chain response from plane-wave probes, no particles.

Periodic fine box 256^3 at h = 1.953125 (500 Mpc/h), L0 64^3 (F = 4, h_lo = 7.8125). Probes
rho = cos(k.x + phi_0) on box modes k = 2 pi n / L, several directions per |k| and four phases
(the phase moves the wave against the L0 lattice: the sub-cell offset). The long-range force
F_L = -grad4 P S_L0 (P^T / F^3) G_sigma rho is compared with the ideal TOTAL force of the same wave
(grad^2 phi = rho, phi_hat = -rho_hat/k^2):
  * coherent response R = <F_L, F_T> / <F_T, F_T>; long-channel coherent error = R - G_sigma(k)
    (relative to the TOTAL force, as sec 2.6 tabulates);
  * incoherent = rms(F_L - R F_T) / rms(F_T) (aliases, offset dependence).
Per |k| bin: mean over directions and phases of the coherent error, max of the incoherent.

Configurations: alpha in {1.0, 1.4, 1.8} x L0 operator {7-point (n_DC = 0), 4th order (n_DC = 2)} x
transfer {linear, quintic}, n_V = 2 (G1's choice). P2: the measured worst-case errors are within 2x
of sec 2.6 for every combination with a tabulated prediction.

    CUDA_VISIBLE_DEVICES=0 python investigations/gravity_split_g2_probes.py
"""
import itertools
import json
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.gravity.split import long_range as lr  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
N, H, F = 256, 1000.0 / 512, 4
L = N * H
H_LO = F * H
NV = int(os.environ.get("G2_NV", 2))


def probes(kmax=0.35, per_bin=6):
    """Integer mode vectors grouped in log |k| bins."""
    kf = 2 * onp.pi / L
    rng = onp.random.default_rng(0)
    nmax = int(kmax / kf) + 1
    cand = onp.array([v for v in itertools.product(range(0, nmax + 1), range(-nmax, nmax + 1), range(-nmax, nmax + 1))
                      if 0 < onp.linalg.norm(v) * kf <= kmax and (v[0] > 0 or (v[0] == 0 and (v[1] > 0 or (v[1] == 0 and v[2] > 0))))])
    km = onp.linalg.norm(cand, axis=1) * kf
    edges = onp.geomspace(kf * 0.999, kmax, 12)
    sel = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = onp.where((km >= lo) & (km < hi))[0]
        if len(idx):
            sel.append(cand[rng.choice(idx, min(per_bin, len(idx)), replace=False)])
    return sel


def main():
    x = (onp.arange(N) * H)
    X, Y, Z = onp.meshgrid(x, x, x, indexing="ij")
    kf = 2 * onp.pi / L
    bins = probes()
    phases = (0.0, onp.pi / 2, 1.1, 2.3)
    rows = []
    for alpha, ndc, order in itertools.product((1.0, 1.4, 1.8), (0, 2), (1, 5)):
        sig = alpha * H_LO
        chain = jax.jit(lambda r: lr.long_range_force_periodic(r, H, F=F, alpha=alpha, order=order, n_v=NV, n_dc=ndc))
        per_bin = []
        for vecs in bins:
            coh, inc, kk = [], [], []
            for v in vecs:
                kv = onp.asarray(v) * kf
                k = onp.linalg.norm(kv)
                for p0 in phases:
                    th = kv[0] * X + kv[1] * Y + kv[2] * Z + p0
                    rho = onp.cos(th)
                    # ideal total force: phi = -cos/k^2, F = -grad phi = -(k/k^2) sin
                    FT = -onp.stack([kv[i] * onp.sin(th) for i in range(3)]) / k ** 2
                    FL = onp.asarray(chain(jnp.asarray(rho)))
                    R = float((FL * FT).sum() / (FT * FT).sum())
                    coh.append(R - onp.exp(-0.5 * (k * sig) ** 2))
                    inc.append(float(onp.sqrt(((FL - R * FT) ** 2).sum() / (FT ** 2).sum())))
                    kk.append(k)
            per_bin.append(dict(k=float(onp.mean(kk)), coherent=float(onp.mean(coh)),
                                coherent_spread=float(onp.std(coh)), incoherent_max=float(onp.max(inc))))
        worst_coh = max(abs(b["coherent"]) + b["coherent_spread"] for b in per_bin)
        worst_inc = max(b["incoherent_max"] for b in per_bin)
        # sec 2.6 leading-order peaks (relative to the total potential)
        pred = (0.0613 / alpha ** 2 if ndc == 0 else 0.0241 / alpha ** 4) \
            + (2 * 0.0525 / alpha ** 6 if order == 5 else float("nan")) + onp.exp(-(onp.pi * alpha) ** 2 / 2)
        row = dict(alpha=alpha, n_dc=ndc, order=order, n_v=NV, bins=per_bin, worst_coherent=worst_coh,
                   worst_incoherent=worst_inc, predicted_peak_sec26=pred)
        rows.append(row)
        print(f"alpha {alpha} {'4th' if ndc else '7pt'} {'quintic' if order == 5 else 'linear'}: worst coherent "
              f"{worst_coh:.2e}, worst incoherent {worst_inc:.2e}; sec 2.6 peak {pred:.2e}", flush=True)
        print("   k " + " ".join(f"{b['k']:.3f}" for b in per_bin), flush=True)
        print("   coh " + " ".join(f"{b['coherent']:+.1e}" for b in per_bin), flush=True)
        print("   inc " + " ".join(f"{b['incoherent_max']:.1e}" for b in per_bin), flush=True)
    os.makedirs(f"{REPO}/results", exist_ok=True)
    with open(f"{REPO}/results/g2_long_probes.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
