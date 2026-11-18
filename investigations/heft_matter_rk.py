"""REALISTIC_HALO_MODEL.md 7.45: how well does the production forward reproduce the Abacus MATTER field at the Abacus TRUE
ICs -- phase (r) and amplitude (T) per k -- as the candidate source of the HEFT bias running (7.43-7.44)?
Model: the real-space evolved matter of the forward of the true ICs, saved by `snapshot_halo_post.py stoch`
($PSCRATCH/hyppm_runs/snapshot_post_<TAG>/truefwd_fields.npz, whole 3x3x3 cube run). Truth: the Abacus matter of the same
cube (abacus_lrg_cube_map/truth_cube.npz, two half-samples h1, h2 on the ATLAS 3.906 voxels). Mapping exactly as
snapshot_halo_post.figure2 (full cube): per axis the (1/4, 1/2, 1/4) average of nodes 2j + 64 + (0, 1, 2); driver
(x, y, z) = Abacus (x, z, y). P_tt from the CROSS of the halves (shot noise free), P_ft the mean over halves.
    r(k) = P_ft / sqrt(P_ff P_tt),  T_x(k) = P_ft / P_tt,  T_a(k) = sqrt(P_ff / P_tt)
    python heft_matter_rk.py LABEL:TAG [LABEL:TAG ...]   -> results/heft_matter_rk.json (+ printed table)"""
import json, sys
from pathlib import Path
import numpy as np

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
DXC, M0 = 2000.0 / 512, 64
edges = np.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8])


def coarse(f):
    w = np.array([0.25, 0.5, 0.25])
    def ax(a, axis, start, n):
        idx = start + 2 * np.arange(n)
        return sum(wi * np.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in zip((0, 1, 2), w))
    return ax(ax(ax(f, 0, M0, 128), 1, M0, 128), 2, M0, 128)


T = np.load(RUNS / "abacus_lrg_cube_map" / "truth_cube.npz")
tr1, tr2 = (T[k].transpose(0, 2, 1).astype(np.float64) for k in ("h1", "h2"))
box = (128 * DXC,) * 3
kk = [2 * np.pi * np.fft.fftfreq(128, DXC)] * 2 + [2 * np.pi * np.fft.rfftfreq(128, DXC)]
km = np.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
wH = np.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
idx = np.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
nm = np.bincount(idx[ok], wH[ok], len(edges) - 1)
kc = np.bincount(idx[ok], (wH * km)[ok], len(edges) - 1) / np.maximum(nm, 1)
F = lambda a: np.fft.rfftn(a)
P = lambda A, B: np.bincount(idx[ok], (wH * (A * np.conj(B)).real)[ok], len(edges) - 1)
T1, T2 = F(tr1), F(tr2)
Ptt = P(T1, T2)
out = dict(k=kc.tolist(), modes=nm.tolist(), runs={})
print("k        " + " ".join(f"{x:6.3f}" for x in kc))
for spec in sys.argv[1:]:
    lab, tag = spec.split(":")
    m = np.load(RUNS / f"snapshot_post_{tag}" / "truefwd_fields.npz")["m"].astype(np.float64)
    f = coarse(m / m.mean() - 1); Fm = F(f)
    Pff = P(Fm, Fm); Pft = 0.5 * (P(Fm, T1) + P(Fm, T2))
    r = Pft / np.sqrt(Pff * Ptt); Tx = Pft / Ptt; Ta = np.sqrt(Pff / Ptt)
    out["runs"][lab] = dict(tag=tag, r=r.tolist(), T_cross=Tx.tolist(), T_auto=Ta.tolist(),
                            one_minus_r2=(1 - r ** 2).tolist())
    print(f"{lab:8s} r    " + " ".join(f"{x:6.3f}" for x in r))
    print(f"{lab:8s} 1-r2 " + " ".join(f"{x:6.3f}" for x in 1 - r ** 2))
    print(f"{lab:8s} Tx   " + " ".join(f"{x:6.3f}" for x in Tx))
    print(f"{lab:8s} Ta   " + " ".join(f"{x:6.3f}" for x in Ta))
# the two halves against each other: the truth's own noise ceiling on r (r_hh)
Ph = P(T1, T1), P(T2, T2)
r_hh = Ptt / np.sqrt(Ph[0] * Ph[1])
out["truth_halves_r"] = r_hh.tolist()
print("truth halves r_h1h2 " + " ".join(f"{x:6.3f}" for x in r_hh))
(RES / "heft_matter_rk.json").write_text(json.dumps(out, indent=1))
print("->", RES / "heft_matter_rk.json")
