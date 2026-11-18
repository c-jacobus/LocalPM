"""REALISTIC_HALO_MODEL.md 7.44: the forward model's matter transfer vs Abacus, T(k) = sqrt(P_Abacus / P_model), on fine
bins to k ~ 0.8 (the 3.9 Mpc/h lattice), from the forward gate's saved evolved matter (snapshot_halo_tests.py fwd ->
$PSCRATCH/hyppm_runs/snap_T3_fields<SN_DIAG>.npz, a random realisation on the 3x3x3 cube, 2x2x2 block means) and the Abacus
truth matter cube (abacus_lrg_cube_map/truth_cube.npz, 500^3 at 3.906, the data's own realisation). Fits a smooth T(k)
(polynomial in k^2, exactly 1 at k = 0 -- CLAUDE.md: a fitted T must be bounded everywhere it is evaluated) and saves
(k, T) for the bias scan (LA_SCAN_TK). numpy only.
    python heft_tk_measure.py LABEL FIELDS_SUFFIX   -> $PSCRATCH/hyppm_runs/heft_tk_<LABEL>.npy, results/heft_tk_<LABEL>.json"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
lab, suf = sys.argv[1], sys.argv[2]
m = np.load(R / f"snap_T3_fields{suf}.npz")["m"].astype(np.float64)
DX = 1.953125
s = m.shape
mc = m.reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean((1, 3, 5)); mc = mc / mc.mean() - 1
T = np.load(R / "abacus_lrg_cube_map" / "truth_cube.npz"); tr = 0.5 * (T["h1"] + T["h2"])
edges = np.array([0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
                  0.65, 0.7, 0.75, 0.8])


def pk(f, box):
    F = np.fft.rfftn(f); n = f.shape
    kk = [2 * np.pi * np.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * np.pi * np.fft.rfftfreq(n[2], box[2] / n[2])]
    kq = np.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
    w = np.full(kq.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    idx = np.digitize(kq, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
    n_ = np.bincount(idx[ok], w[ok], len(edges) - 1)
    P = np.bincount(idx[ok], (w * np.abs(F) ** 2)[ok], len(edges) - 1) / np.maximum(n_, 1) * np.prod(box) / f.size ** 2
    kc = np.bincount(idx[ok], (w * kq)[ok], len(edges) - 1) / np.maximum(n_, 1)
    return kc, P, n_
km_, Pm, nm = pk(mc, [s[0] * DX, s[1] * DX, s[2] * DX])
kt_, Pt, nt = pk(tr, [500.0] * 3)
# the model field carries an EXTRA mass-assignment window at 1.953 (the order-p deposit, p = 3 TSC / 2 CIC; argv[3]) on top of
# the 3.9 block both share: divide it out (shell average of prod_i sinc^(2p)(k_i dx / 2)) so T is the DYNAMICS deficit
p_ord = int(sys.argv[3]) if len(sys.argv) > 3 else 3
def wshell(n, box):
    kk = [2 * np.pi * np.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * np.pi * np.fft.rfftfreq(n[2], box[2] / n[2])]
    kq = np.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
    W = (np.sinc(kk[0][:, None, None] * DX / (2 * np.pi)) * np.sinc(kk[1][None, :, None] * DX / (2 * np.pi))
         * np.sinc(kk[2][None, None, :] * DX / (2 * np.pi))) ** (2 * p_ord)
    w = np.full(kq.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    idx = np.digitize(kq, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
    return np.bincount(idx[ok], (w * W)[ok], len(edges) - 1) / np.maximum(np.bincount(idx[ok], w[ok], len(edges) - 1), 1)
W2 = wshell(mc.shape, [s[0] * DX, s[1] * DX, s[2] * DX])
ratio = Pt * W2 / Pm
print("W2(k)    " + " ".join(f"{x:6.3f}" for x in W2))
err = np.sqrt(2 / np.maximum(nt, 1) + 2 / np.maximum(nm, 1))          # Gaussian error of the power ratio
# smooth fit: T^2(k) = 1 + a1 k^2 + a2 k^4 + a3 k^6 over k >= 0.06 (weighted), T(0) = 1 exactly
use = (km_ >= 0.06) & np.isfinite(ratio)
A = np.stack([km_ ** 2, km_ ** 4, km_ ** 6], 1)[use]
a, *_ = np.linalg.lstsq(A / err[use, None], (ratio[use] - 1) / err[use], rcond=None)
kg = np.linspace(0, 1.6, 801)
T2 = 1 + a[0] * kg ** 2 + a[1] * kg ** 4 + a[2] * kg ** 6
T2 = np.where(kg <= 0.8, T2, T2[np.searchsorted(kg, 0.8)])            # held flat beyond the fitted range
Tk = np.sqrt(np.clip(T2, 0.25, 4.0))
np.save(R / f"heft_tk_{lab}.npy", np.stack([kg, Tk]))
fit = 1 + A @ a if False else 1 + np.stack([km_ ** 2, km_ ** 4, km_ ** 6], 1) @ a
out = dict(label=lab, k=km_.tolist(), P_abacus_over_P_model=ratio.tolist(), err=err.tolist(), fit_T2=fit.tolist(),
           coef_k2_k4_k6=a.tolist())
(RES / f"heft_tk_{lab}.json").write_text(json.dumps(out, indent=1))
print("k        " + " ".join(f"{x:6.3f}" for x in km_))
print("Pab/Pmod " + " ".join(f"{x:6.3f}" for x in ratio))
print("fit T^2  " + " ".join(f"{x:6.3f}" for x in fit))
print("-> T(k) at 0.1/0.2/0.3/0.5/0.8:", [round(float(np.interp(x, kg, Tk)), 3) for x in (0.1, 0.2, 0.3, 0.5, 0.8)])
