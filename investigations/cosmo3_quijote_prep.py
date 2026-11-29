"""Quijote fiducial sim 0 as data for the DM-only pyramid likelihood (SAMPLING_RESULTS 9.171): the z = 0 (QJ_Z=0.5: z = 0.5) matter of ALL 512^3 particles on
the 256^3 / 1 Gpc/h grid (exact Fourier truncation of the cached CIC-deconvolved 512^3 field, this grid's CIC window in), the sim's own whitened IC phases
(psi_1 of quijote_hr_matched_forward.py prep -> delta_L = -div psi_1 spectral -> truncated -> / sqrt(P) of the model at the true theta), and the ABSOLUTE
checks of the forward at the true theta and phases.
    source cosmo3_jh_dm_quijote_env.sh; SB_N=0 SB_RUN=dm256q python cosmo3_quijote_prep.py -> $R/cosmo3_sbi_dm256q/sim_0q<z>.npz, strue_0q<z>.npy,
    fwd_0q<z>.npz, results/cosmo3_quijote_prep_z<z>.json   (<z> = 0 or 05)"""
import json, os, sys
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; NH = 512; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); Q = R / "quijote_hr_matched/fid512"; OUT = R / "cosmo3_sbi_dm256q"; OUT.mkdir(exist_ok=True)
Z = os.environ.get("QJ_Z", "0"); TAG = "q" + Z.replace(".", ""); p = onp.asarray(S.P0); assert n == 256 and BOX == 1000.0, (n, BOX)


def trunc(Fh, scale):
    h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH]; out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]; out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]; return out * scale


def cic(m):
    k1 = 2 * onp.pi * onp.fft.fftfreq(m, BOX / m); k3 = 2 * onp.pi * onp.fft.rfftfreq(m, BOX / m); sc = lambda k: onp.sinc(k * BOX / m / 2 / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


psi = onp.load(Q / "psi1_512.npy"); kH = [2 * onp.pi * onp.fft.fftfreq(NH, BOX / NH)[:, None, None], 2 * onp.pi * onp.fft.fftfreq(NH, BOX / NH)[None, :, None], 2 * onp.pi * onp.fft.rfftfreq(NH, BOX / NH)[None, None, :]]
dk = onp.zeros((NH, NH, NH // 2 + 1), complex); nyq = onp.pi * NH / BOX
for a_ in range(3):
    dk -= 1j * onp.where(onp.abs(kH[a_]) >= nyq * (1 - 1e-9), 0.0, kH[a_]) * onp.fft.rfftn(psi[..., a_].astype(onp.float64))
del psi; dL = onp.fft.irfftn(trunc(dk, (n / NH) ** 3), s=(n,) * 3, axes=(0, 1, 2)); del dk
Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); Svn = onp.asarray(Sv); F = onp.fft.rfftn(dL); s = onp.fft.irfftn(onp.where(Svn > 0, F / onp.where(Svn > 0, Svn, 1.0), 0.0), s=(n,) * 3, axes=(0, 1, 2)); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3])))
print(f"[q] theta {p[:3]} sigma_8 {s8:.4f}; delta_L on this grid: sd {dL.std():.4f}; whitened phases: mean {s.mean():+.1e} sd {s.std():.5f} kurtosis {((s - s.mean()) ** 4).mean() / s.var() ** 2 - 3:+.4f}", flush=True)
dt = onp.load(Q / ("delta_true_512.npy" if Z == "0" else f"delta_true_512_z{Z}.npy")).astype(onp.float64); d = 1.0 + onp.fft.irfftn(trunc(onp.fft.rfftn(dt), (n / NH) ** 3) * cic(n), s=(n,) * 3, axes=(0, 1, 2)); del dt
G = S.GCH(jnp.asarray(s), Sv, vf * 0.0, dict(tb, vir_alpha=0.0)); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dd)
st = lambda x: (float(x.std()), float(((x - x.mean()) ** 3).mean() / x.std() ** 3), float(x.max()))
print(f"[q] ABSOLUTE z = {Z}: Quijote matter {n}^3 dx {BOX / n:.2f}: mean {d.mean():.5f} sigma {st(d)[0]:.4f} skew {st(d)[1]:.2f} max {st(d)[2]:.1f} | forward at the true phases: mean {m.mean():.5f} sigma {st(m)[0]:.4f} skew {st(m)[1]:.2f} max {st(m)[2]:.1f}", flush=True)
ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]); k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); IB = onp.digitize(KM, ed) - 1; nb = len(ed) - 1; band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb); nrm = BOX ** 3 / n ** 6
Fd, Fm = onp.fft.rfftn(d - 1), onp.fft.rfftn(m - m.mean()); pd, pm, pr = band(onp.abs(Fd) ** 2) * nrm, band(onp.abs(Fm) ** 2) * nrm, band(onp.abs(Fd - Fm) ** 2) * nrm; r = band((Fd * onp.conj(Fm)).real) * nrm / onp.sqrt(pd * pm)
print(f"[q] k bands {ed}\\n[q] P_data / P_model {onp.round(pd / pm, 4)}\\n[q] 1 - r {onp.round(1 - r, 6)}\\n[q] residual power (Mpc/h)^3 {onp.round(pr, 2)}", flush=True)
res = d - m; lev = {}
for l in (1, 2, 3):
    c = res.reshape(n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l).mean(axis=(1, 3, 5)); lev[l] = float(c.var() * (BOX / n * 2 ** l) ** 3)
print(f"[q] residual white level in level 1 / 2 / 3 block means: {onp.round(list(lev.values()), 3)} (Mpc/h)^3 -> OM_NBAR {onp.round([1 / v for v in lev.values()], 4)}", flush=True)
onp.savez(OUT / f"sim_0{TAG}.npz", d=d.astype(onp.float32), p=p, s8=s8); onp.save(OUT / f"strue_0{TAG}.npy", s.astype(onp.float32)); onp.savez(OUT / f"fwd_0{TAG}.npz", m=m.astype(onp.float32), d=d.astype(onp.float32))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_quijote_prep_z{Z.replace('.', '')}.json").write_text(json.dumps(dict(z=Z, theta=p[:3].tolist(), sigma8=s8, phases_sd=float(s.std()), edges=ed.tolist(), ratio=(pd / pm).tolist(), one_minus_r=(1 - r).tolist(),
                                                                                                                         P_res=pr.tolist(), white_level=lev, nbar={f"L{l}": 1 / v for l, v in lev.items()}, sigma_data=st(d)[0], sigma_model=st(m)[0], skew_data=st(d)[1]), indent=1))
