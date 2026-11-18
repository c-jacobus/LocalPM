"""Static test of DISCO-DJ-style LINEAR phase-sheet resampling as a painting deposit, on real Quijote z = 0 particles
(512^3 in 1 Gpc/h: dx = 1.953, the model's own cell). No dynamics: this measures the DEPOSIT / INTERPOLATION alone.

Arms, all deposited with the production TSC painter (`paint_gather.scatter_multi_scan`) at 512^3, whole periodic box:
  A  fine particles (the reference: what the model paints today)
  B  coarse particles (every 2nd per axis, 256^3) + linear sheet interpolation of psi back to the fine lattice
     (= coarse particles with DISCO-DJ's linear n_resample = 2): 8x fewer particles to evolve
  C  coarse particles with weight 8, no interpolation (the naive way to use fewer particles)
  D  fine particles + linear sheet resampling n = 2 (8 sub-particles each, weight 1/8): the drop-in replacement
for (1) matter and (2) a halo-like tracer proxy: particles in Lagrangian peaks of delta_L smoothed at 4 Mpc/h above
1.5 sigma (where the sheet folds most, the worst case for interpolation). k-resolved P_X/P_A - 1 and 1 - r vs A.

    python sheet_deposit_static_test.py      -> results/sheet_deposit_static_test.json
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.paint_gather import scatter_multi_scan

QD = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
REPO = Path(__file__).resolve().parents[1]
N, BOX = 512, 1000.0
DX = BOX / N
DT = jnp.float32


def min_image(d):
    return (d + 0.5 * BOX) % BOX - 0.5 * BOX


def upsample_linear(f):
    """(n, n, n, c) on a lattice of spacing h -> (2n, 2n, 2n, c) on spacing h/2, trilinear, periodic (exact
    separable per-axis linear interpolation; f is a displacement, smooth across the wrap)."""
    for a in range(3):
        mid = 0.5 * (f + jnp.roll(f, -1, a))
        f = jnp.stack([f, mid], axis=a + 1).reshape(f.shape[:a] + (2 * f.shape[a],) + f.shape[a + 1:])
    return f


def half_shift(f, sx, sy, sz):
    """psi at q + (sx, sy, sz) h/2, sx in {0, 1}: linear interpolation on the same lattice (DISCO-DJ 'linear')."""
    for a, s in enumerate((sx, sy, sz)):
        if s:
            f = 0.5 * (f + jnp.roll(f, -1, a))
    return f


def dep(pos, w):
    return scatter_multi_scan(pos.reshape(-1, 3), w.reshape(-1, 1), N, BOX, N ** 3 // 64)[0].reshape(N, N, N)


def shells(a, b, edges):
    A, Bh = onp.fft.rfftn(a.astype(onp.float64)), onp.fft.rfftn(b.astype(onp.float64))
    k1 = 2 * onp.pi * onp.fft.fftfreq(a.shape[0], DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(a.shape[2], DX)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        Pa, Pb, X = (abs(A[s]) ** 2).sum(), (abs(Bh[s]) ** 2).sum(), (A[s] * Bh[s].conj()).real.sum()
        out.append(dict(k_lo=float(lo), k_hi=float(hi), P_ratio_minus_1=float(Pa / Pb - 1),
                        one_minus_r=float(1 - X / onp.sqrt(Pa * Pb))))
    return out


def band(sh, kmax):
    sel = [s for s in sh if s["k_hi"] <= kmax + 1e-9]
    return max(abs(s["P_ratio_minus_1"]) for s in sel), max(s["one_minus_r"] for s in sel)


if __name__ == "__main__":
    t0 = time.time()
    psi = min_image(onp.load(QD / "disp_z0.0.npy").astype(onp.float32))              # (512,512,512,3)
    q1 = (onp.arange(N) * DX).astype(onp.float32)
    # tracer proxy weights on the fine Lagrangian lattice: peaks of delta_L = -div psi_IC smoothed at 4 Mpc/h
    pIC = onp.load(QD / "disp_IC.npy").astype(onp.float32)
    k1 = 2 * onp.pi * onp.fft.fftfreq(N, DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(N, DX)
    kv = (k1[:, None, None], k1[None, :, None], kz[None, None, :])
    dLh = -sum(1j * kv[a] * onp.fft.rfftn(pIC[..., a]) for a in range(3))
    K2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    dLs = onp.fft.irfftn(dLh * onp.exp(-0.5 * K2 * 4.0 ** 2), s=(N,) * 3).astype(onp.float32)
    wtr = (dLs > 1.5 * dLs.std()).astype(onp.float32)
    del pIC, dLh, dLs, K2
    print(f"loaded ({time.time() - t0:.0f}s); tracer proxy on {100 * wtr.mean():.2f}% of particles", flush=True)

    psi = jnp.asarray(psi)
    Q = jnp.stack(jnp.meshgrid(*(jnp.asarray(q1),) * 3, indexing="ij"), -1)
    W = {"matter": jnp.ones((N,) * 3, DT), "tracer": jnp.asarray(wtr)}
    fields, timing = {}, {}
    pos_A = (Q + psi) % BOX
    psic = psi[::2, ::2, ::2]
    pos_B = (Q + upsample_linear(psic)) % BOX
    pos_C = (Q[::2, ::2, ::2] + psic) % BOX
    for tag, w in W.items():
        wc = w.reshape(N // 2, 2, N // 2, 2, N // 2, 2).sum((1, 3, 5))   # coarse particle carries its 8 fine cells
        for arm, f in (("A", lambda: dep(pos_A, w)), ("B", lambda: dep(pos_B, w)), ("C", lambda: dep(pos_C, wc))):
            jax.block_until_ready(f()); t = time.time(); g = jax.block_until_ready(f()); timing[f"{tag}_{arm}"] = time.time() - t
            fields[f"{tag}_{arm}"] = onp.asarray(g)

        def armD():
            g = jnp.zeros((N,) * 3, DT)
            for s in range(8):
                sx, sy, sz = (s >> 2) & 1, (s >> 1) & 1, s & 1
                sh = jnp.asarray([sx, sy, sz], DT) * (0.5 * DX)
                g = g + dep((Q + sh + half_shift(psi, sx, sy, sz)) % BOX, w / 8.0)
            return g
        jax.block_until_ready(armD()); t = time.time(); g = jax.block_until_ready(armD()); timing[f"{tag}_D"] = time.time() - t
        fields[f"{tag}_D"] = onp.asarray(g)
        print(f"{tag}: deposits done ({time.time() - t0:.0f}s)", flush=True)

    edges = [0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.61]
    rec = dict(description=__doc__.split("\n\n")[0], timing_s=timing, arms={})
    for tag in W:
        ref = fields[f"{tag}_A"]
        ref = ref / ref.mean() - 1.0
        for arm in "BCD":
            x = fields[f"{tag}_{arm}"]
            sh = shells(x / x.mean() - 1.0, ref, edges)
            rec["arms"][f"{tag}_{arm}"] = dict(shells=sh, **{f"k<={k}": dict(zip(("max|P-1|", "max(1-r)"), band(sh, k)))
                                                            for k in (0.1, 0.4, 0.8, 1.61)})
            b = rec["arms"][f"{tag}_{arm}"]
            print(f"{tag:6s} {arm} vs A: " + "  ".join(f"k<={k}: |P-1| {b[f'k<={k}']['max|P-1|']:.4f} 1-r {b[f'k<={k}']['max(1-r)']:.2e}"
                                                     for k in (0.1, 0.4, 0.8, 1.61)), flush=True)
    print("deposit time (s):", {k: round(v, 3) for k, v in timing.items()}, flush=True)
    json.dump(rec, open(REPO / "results" / "sheet_deposit_static_test.json", "w"), indent=1)
