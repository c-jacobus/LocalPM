"""DM-only data for the pyramid joint HMC (SAMPLING_RESULTS 9.152): Abacus ph3001's z = 0.2 REAL-space matter (cosmo3_dm/data_ph3001.npz, 256^3 CIC, 9.72) on the
128^3 / 500 Mpc/h grid (exact Fourier truncation, fine CIC window out, coarse in), its true whitened phases, and the ABSOLUTE checks of the forward against it.
    source cosmo3_sbi_env.sh (RES=128); SB_N=0 SB_RUN=dm128 python cosmo3_dmpyr_prep.py  -> $R/cosmo3_sbi_dm128/sim_03001.npz, strue_03001.npy, results/cosmo3_dmpyr_prep.json
Forward = the harness with no RSD (velocity factor 0), no FoG (alpha 0), constant channel only = the CIC matter density, at the true theta and the TRUE
phases. Printed per k band: P_data / P_model, r, residual power (Mpc/h)^3 -- the forward's error, which is the 'noise' of this likelihood -- and the
pyramid-level residual variances that set OM_NBAR for levels 1-3."""
import json, sys
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; NH = 256; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); z = onp.load(R / "cosmo3_dm/data_ph3001.npz"); OUT = R / "cosmo3_sbi_dm128"; OUT.mkdir(exist_ok=True); p = onp.asarray(S.P0); assert n == 128


def trunc(Fh, scale):
    h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH]; out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]; out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]; return out * scale


def cic(m):
    k1 = 2 * onp.pi * onp.fft.fftfreq(m, BOX / m); k3 = 2 * onp.pi * onp.fft.rfftfreq(m, BOX / m); hh = BOX / m / 2; sc = lambda k: onp.sinc(k * hh / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


da = z["abacus"]; da = da / da.mean(); d = 1.0 + onp.fft.irfftn(trunc(onp.fft.rfftn(da - 1.0) / cic(NH), (n / NH) ** 3) * cic(n), s=(n,) * 3); s = onp.fft.irfftn(trunc(onp.fft.rfftn(z["s"]), (n / NH) ** 1.5), s=(n,) * 3)
Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); G = S.GCH(jnp.asarray(s), Sv, vf * 0.0, dict(tb, vir_alpha=0.0)); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dd); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3])))
st = lambda x: (float(x.std()), float(((x - x.mean()) ** 3).mean() / x.std() ** 3), float(x.max()))
print(f"[dm] ABSOLUTE: Abacus matter 128^3 dx {BOX / n:.2f}: mean {d.mean():.5f} sigma {st(d)[0]:.4f} skew {st(d)[1]:.2f} max {st(d)[2]:.1f} | forward at the true phases: mean {m.mean():.5f} sigma {st(m)[0]:.4f} skew {st(m)[1]:.2f} max {st(m)[2]:.1f} | sigma_8 {s8:.4f}; phases sd {s.std():.4f}")
ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]); k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); IB = onp.digitize(KM, ed) - 1; nb = len(ed) - 1; band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb); nrm = BOX ** 3 / n ** 6
Fd, Fm = onp.fft.rfftn(d - 1), onp.fft.rfftn(m - m.mean()); pd, pm, pr = band(onp.abs(Fd) ** 2) * nrm, band(onp.abs(Fm) ** 2) * nrm, band(onp.abs(Fd - Fm) ** 2) * nrm; r = band((Fd * onp.conj(Fm)).real) * nrm / onp.sqrt(pd * pm)
print(f"[dm] k bands {ed}\n[dm] P_data {onp.round(pd, 1)}\n[dm] P_data / P_model {onp.round(pd / pm, 4)}\n[dm] r {onp.round(r, 5)}\n[dm] residual power (Mpc/h)^3 {onp.round(pr, 2)}   (the forward's error at the true phases = this likelihood's noise)")
res = d - m; lev = {}
for l in (1, 2, 3):
    c = res.reshape(n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l).mean(axis=(1, 3, 5)); cell = BOX / n * 2 ** l; lev[l] = float(c.var() * cell ** 3)
    print(f"[dm] residual averaged in {cell:.1f} Mpc/h cells: variance x cell volume = {lev[l]:.2f} (Mpc/h)^3  -> OM_NBAR {1 / lev[l]:.4f} for a white-noise likelihood at that scale")
import os
TAG = os.environ.get("DMP_TAG", "")                    # DMP_TAG: a forward variant (OM_MF, NP ...): checks only, the data files are not rewritten
if not TAG:
    onp.savez(OUT / "sim_03001.npz", d=d.astype(onp.float32), p=p, s8=s8); onp.save(OUT / "strue_03001.npy", s.astype(onp.float32))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_dmpyr_prep{TAG}.json").write_text(json.dumps(dict(edges=ed.tolist(), P_data=pd.tolist(), ratio=(pd / pm).tolist(), r=r.tolist(), P_res=pr.tolist(), white_level=lev, sigma_data=st(d)[0], sigma_model=st(m)[0]), indent=1))
