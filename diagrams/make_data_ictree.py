"""Data for the IC tree diagram (ic_tree): the multi-scale FFT-free IC of the 5 x 5 h^-1 Gpc light-cone mosaic, level by level.

    python diagrams/make_data_ictree.py         (numpy, CPU, ~1 min, ~6 GB RAM)

The SAME white noise as make_data_mosaic5.py (320^3 over 5000 h^-1 Mpc, seed 5, so the tiles are the boundary figure's), split the way
the production IC splits the linear field (hyppm/ic/fftfree_ic_chunked.py, hyppm/ic/baolevel.py, DIFFPM_DESIGN.md section 6):
  * eps            the white noise (global; each tile reads its window + halo of it);
  * eps_c          the noise restricted 4x (the coarse grid; production: two coif3 levels -- here a 4^3 block mean, an illustration);
  * delta_c        the COARSE level: the broadband part of sqrt(P) below the fine/coarse hand-off (0.155 -> 0.280 of the fine Nyquist,
                   cos^2 taper: the production hand-off in cells), from eps -- global;
  * delta_bao      the BAO level: T_bao (baolevel.split of the CAMB table against fits_build.dewiggle, the production split), from eps
                   -- global;
  * delta_L        the full linear field = fine level (broadband above the hand-off) + delta_c + delta_bao: what each tile assembles
                   from its noise window (fine synthesis) and the prolonged coarse fields.
FFTs here are an illustration tool (the production levels are compact real-space operators). Mid-plane slices are kept, at the native
320^2 (delta_L, eps, delta_c, delta_bao) and 80^2 (eps_c, delta_c80). Absolute checks printed and asserted (CLAUDE.md READ FIRST): sigma_8 of the
table, std(delta_L) at the grid against the linear-theory sum, and the levels adding up to delta_L.
Also the cartoon inputs at the PRODUCTION spacing (1.953 h^-1 Mpc): P(k), the coarse share of the broadband (production hand-off),
T_BAO(k), the coarse level's and the BAO level's radial density kernels, and the fine level's fitted Gaussian widths / weights (the
production fit cache, ic_fits_dx1.953125_camb_quijote_fiducial_pb_bao3.pkl).
Writes diagrams/data/ictree.npz (small).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm.power import PowerSpectrum
from hyppm.ic import baolevel as bl
from hyppm.ic.fits_build import dewiggle

N, L = 320, 5000.0
dx = L / N
F = 4                                                 # restriction factor
pk = PowerSpectrum.load(str(HERE.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
rng = np.random.default_rng(5)                        # = make_data_mosaic5.py
eps = rng.standard_normal((N, N, N))
kf = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij", sparse=True)
K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
ek = np.fft.rfftn(eps)
sp = bl.split(pk, dewiggle(pk))
kN = np.pi / dx
x = np.clip((K / kN - 0.155) / (0.280 - 0.155), 0.0, 1.0)
w_c = np.cos(0.5 * np.pi * x) ** 2                    # coarse share of the broadband (1 below the hand-off, 0 above)
amp = 1.0 / np.sqrt(dx ** 3)
t_full = np.sqrt(pk(K))
t_bao = sp["t_bao"](K)
t_bb = t_full - t_bao
mid = N // 2
irf = lambda f: np.fft.irfftn(f, s=(N,) * 3)[:, :, mid]
for arr in (t_full, t_bao, t_bb):
    arr[0, 0, 0] = 0.0
delta_L = irf(ek * t_full * amp)
delta_c = irf(ek * t_bb * w_c * amp)
delta_f = irf(ek * t_bb * (1 - w_c) * amp)
delta_bao = irf(ek * t_bao * amp)
eps2 = eps[:, :, mid].copy()
blk = lambda a: a.reshape(N // F, F, N // F, F).mean((1, 3))
eps_c = blk(eps[:, :, mid - F // 2:mid + F // 2].mean(2)) * F ** 1.5   # 4^3 block mean, scaled back to unit variance
delta_c80 = blk(delta_c)
# cartoon inputs, at the PRODUCTION spacing (dx 1.953 h^-1 Mpc): the spectrum and its split, the radial kernels of the coarse and BAO
# levels (density, real space), and the fine level's fitted Gaussian sum (the production fits: hyppm/ic/fits_build.py cache).
import os
import pickle
dx_p = 1000.0 / 512
kN_p = np.pi / dx_p
kc = np.geomspace(2e-3, 2.0, 600)
w_cp = np.cos(0.5 * np.pi * np.clip((kc / kN_p - 0.155) / (0.280 - 0.155), 0.0, 1.0)) ** 2
t_full_c, t_bao_c = np.sqrt(pk(kc)), sp["t_bao"](kc)
rr = np.linspace(0.0, 200.0, 801)
kk = np.linspace(1e-4, 1.6, 8000)
tb_kk = np.sqrt(pk(kk)) - sp["t_bao"](kk)
w_kk = np.cos(0.5 * np.pi * np.clip((kk / kN_p - 0.155) / (0.280 - 0.155), 0.0, 1.0)) ** 2
win_kk = np.exp(-0.5 * (kk * dx_p) ** 2)              # the grid cell's Gaussian window, on every level alike (no ringing from the
                                                      # k cut-off; the levels still sum to the total exactly)
j0 = lambda x: np.sinc(x / np.pi)
K_coarse = np.trapezoid(kk[None, :] ** 2 * tb_kk[None, :] * w_kk[None, :] * win_kk[None, :] * j0(rr[:, None] * kk[None, :]), kk, axis=1) / (2 * np.pi ** 2)
K_fine = np.trapezoid(kk[None, :] ** 2 * tb_kk[None, :] * (1 - w_kk[None, :]) * win_kk[None, :] * j0(rr[:, None] * kk[None, :]), kk, axis=1) / (2 * np.pi ** 2)
K_bao_w = np.trapezoid(kk[None, :] ** 2 * sp["t_bao"](kk)[None, :] * win_kk[None, :] * j0(rr[:, None] * kk[None, :]), kk, axis=1) / (2 * np.pi ** 2)
t_all_kk = np.sqrt(pk(kk))                            # the full transfer: K_total = K_fine + K_coarse + K_bao (same convention as baolevel.split)
K_total = np.trapezoid(kk[None, :] ** 2 * t_all_kk[None, :] * win_kk[None, :] * j0(rr[:, None] * kk[None, :]), kk, axis=1) / (2 * np.pi ** 2)
fits = pickle.load(open(Path(os.environ.get("IC_FITS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ic_fits"))
                        / "ic_fits_dx1.953125_camb_quijote_fiducial_pb_bao3.pkl", "rb"))
fine_sig = np.array(fits["spec"].sigmas, float)
fine_c = np.array(fits["spec"].c_delta, float)
# absolute checks
var_lin = float((np.where(K > 0, pk(K), 0.0) * (1 + (KZ > 0))).sum() / L ** 3)   # sum over the full k-grid (rfft half doubled)
rec = dict(sigma8=float(pk.sigma_R(8.0)), std_deltaL=float(delta_L.std()), std_lin=float(np.sqrt(var_lin)),
           std_coarse=float(delta_c.std()), std_fine=float(delta_f.std()), std_bao=float(delta_bao.std()),
           levels_sum_err=float(np.abs(delta_f + delta_c + delta_bao - delta_L).max() / delta_L.std()),
           std_eps_c=float(eps_c.std()), n_fine_gauss=int((fine_c != 0).sum()),
           kernel_sum_err=float(np.abs(K_fine + K_coarse + K_bao_w - K_total).max() / np.abs(K_total).max()),
           bao_kernel_peak_r=float(sp["r"][np.argmax(np.abs(sp["K"][sp["r"] > 40]) ) + np.sum(sp["r"] <= 40)]))
print("[ictree]", json.dumps(rec))
assert 0.80 < rec["sigma8"] < 0.87
assert abs(rec["std_deltaL"] / rec["std_lin"] - 1) < 0.05
assert rec["kernel_sum_err"] < 1e-6 and rec["levels_sum_err"] < 1e-10 and 0.8 < rec["std_eps_c"] < 1.2
np.savez_compressed(HERE / "data" / "ictree.npz", N=N, L=L, dx=dx, F=F, eps=eps2.astype(np.float32), eps_c=eps_c.astype(np.float32),
                    delta_c=delta_c.astype(np.float32), delta_c80=delta_c80.astype(np.float32), delta_bao=delta_bao.astype(np.float32), delta_L=delta_L.astype(np.float32),
                    delta_f=delta_f.astype(np.float32), kc=kc, t_full_c=t_full_c, t_bao_c=t_bao_c, w_cp=w_cp, rr=rr, K_coarse=K_coarse, K_fine=K_fine, K_total=K_total, K_bao_w=K_bao_w,
                    r_bao=sp["r"], K_bao=sp["K"], fine_sig=fine_sig, fine_c=fine_c, kN_p=kN_p, calib=json.dumps(rec))
print(f"[ictree] saved {HERE / 'data' / 'ictree.npz'}")
