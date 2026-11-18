"""ABSOLUTE P(k)-level check of the 256^3 / 1 Gpc/h simulator against the continuous Abacus box (SAMPLING_RESULTS 9.142 d): no phases needed.
    source cosmo3_sbi_env.sh (RES=256 KM=0.2); python cosmo3_aba1g_pkcheck.py
Forward at several parameter points with RANDOM phases (2 seeds each: the scatter is the cosmic variance of the comparison), NO noise added: per k band
P0 and P2 of the model SIGNAL against the data's, and the noise the data would need, P0_data - P0_signal, against the model's white 1 / N_BAR.
Points: the truth with the Abacus-refit HEFT means (the chain's held coefficients); where the chains went (jhaba1g_k02 burn-in); the truth with b1 from there.
-> results/cosmo3_aba1g_pkcheck.json
"""
import json, sys
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); d = onp.load(R / "cosmo3_sbi_aba256/sim_00100.npz")["d"].astype(float)
ed = onp.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3]); k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n)
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); MU2 = (k3[None, None, :] / onp.where(KM > 0, KM, 1)) ** 2; W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; IB = onp.digitize(KM, ed) - 1; ok = (KM > 0) & (KM <= ed[-1])


def mp(f):
    P = onp.abs(onp.fft.rfftn(f - f.mean())) ** 2 * BOX ** 3 / n ** 6; nb = len(ed) - 1; c = onp.bincount(IB[ok], W[ok], nb)
    return onp.bincount(IB[ok], (W * P)[ok], nb) / c, onp.bincount(IB[ok], (W * P * 2.5 * (3 * MU2 - 1))[ok], nb) / c


C = [0.62716801, -0.2715109, -6.02193936]; TH = [0.14302696453119998, 3.0366466285505247, 0.6736]
PTS = {"truth, b1 1.0998 (refit)": TH + [1.0997734] + C, "truth, b1 0.845": TH + [0.845] + C, "chain location (omega_m 0.1235, lnA 3.47, h 0.69, b1 0.845)": [0.1235, 3.47, 0.69, 0.845] + C,
       "truth, self-mock fiducial coefficients": TH + [1.24808, 0.47837, -0.10194, -2.00395]}
import os
if os.environ.get("PKC_ONLY"):                      # FoG scan: one point, tagged output (OM_VIR_* are import-time constants: one process per setting)
    PTS = {k_: v_ for k_, v_ in PTS.items() if os.environ["PKC_ONLY"] in k_}
D0, D2 = mp(d); out = dict(edges=ed.tolist(), data=dict(P0=D0.tolist(), P2=D2.tolist()), noise=1 / M.N_BAR, points={})
print(f"data: sigma {d.std():.3f}; model white noise 1/N_BAR {1 / M.N_BAR:.0f}; k bands {ed}\nP0 data {onp.round(D0)}\nP2/P0 data {onp.round(D2 / D0, 3)}")
for lab, p in PTS.items():
    p = onp.array(p); Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3]))); r0, r2 = [], []
    for seed in (11, 12):
        s = onp.random.default_rng(seed).standard_normal(M.SHAPE); G = S.GCH(jnp.asarray(s), Sv, vf, tb); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:]), Gf, 1)); a, b = mp(m); r0.append(a); r2.append(b)
    r0, r2 = onp.array(r0), onp.array(r2); m0, m2 = r0.mean(0), r2.mean(0)
    print(f"\n{lab}  (sigma_8 {s8:.4f}; model field mean {m.mean():.4f} sigma {m.std():.3f})\n  P0 signal        {onp.round(m0)}   (seed scatter {onp.round(onp.abs(r0[0] - r0[1]) / m0, 3)})"
          f"\n  P0_data - signal {onp.round(D0 - m0)}   <- the noise the data need; model has {1 / M.N_BAR:.0f}\n  P0_data / (signal + 1/N_BAR) {onp.round(D0 / (m0 + 1 / M.N_BAR), 3)}\n  P2 data - P2 signal, / P0_data {onp.round((D2 - m2) / D0, 3)}")
    out["points"][lab] = dict(p=p.tolist(), s8=s8, P0=m0.tolist(), P2=m2.tolist(), P0_seeds=r0.tolist())
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_aba1g_pkcheck{os.environ.get('PKC_TAG', '')}.json").write_text(json.dumps(out, indent=1))
