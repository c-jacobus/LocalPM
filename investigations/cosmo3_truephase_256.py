"""KNOWN phases at the Abacus-calibrated grid (256^3 / 500 Mpc/h, dx 1.95): the S3 collapse tracer (centrals unsmeared + satellites with per-level LOS
widths: bimodal by construction) against HEFT with each FoG form -- SAMPLING_RESULTS 9.148.

    HEFT: export RES=256b500; source cosmo3_sbi_env.sh; export OM_VIR_... ; python cosmo3_truephase_256.py TAG [boxes]
    S3:   the same environment + OM_TRACER=s3 OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_BM_MEAN1=0 OM_BM_FIX= OM_BM_MU / OM_BM_SD (7 entries)
Each box's 256^3 galaxy field and TRUE whitened cb phases (cosmo3_dm/sbc_data_ph<b>.npz), true theta; the tracer's channels; ALL free coefficients refit by
least squares in k <= 0.3 (HEFT: 4, constant held at 1; S3: 7). chi2 = sum |d - m|^2 x 4.62613e-4 / dof for BOTH tracers (the HEFT likelihood's white
level, so the numbers compare), for k <= 0.3 and k <= 0.2; dP2 / P0, r(k), P0 ratio per band. FK_PTS = "alpha:dp:wp;..." scans the HEFT FoG parameters.
-> results/cosmo3_truephase_256_<TAG>.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
TAG = sys.argv[1]; BOXES = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "3001,3000").split(",")]; sys.argv = sys.argv[:1]
os.environ.setdefault("OM_PARAM", "whitened"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3 as C3                                    # noqa: E402
M = C3.M; PO = M.Posterior(); T3 = C3.Theta3(); n = M.RES; BOX = M.BOX; NB = 4.62613e-4; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm"); TH = onp.asarray(T3.theta_of(M.OM_TRUE)); S3 = M.TRACER == "s3"
PTS = [tuple(float(v) for v in q.split(":")) for q in os.environ.get("FK_PTS", "0:0:0").split(";")]; ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]); nb = len(ed) - 1
k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
MU = onp.abs(k3)[None, None, :] / onp.where(KM > 0, KM, 1); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); ok2 = ok & (KM <= 0.2); IB = onp.digitize(KM, ed) - 1
nrm = BOX ** 3 / n ** 6; dof, dof2 = float(W[ok].sum()), float(W[ok2].sum()); L2 = 2.5 * (3 * MU ** 2 - 1); wm = W * ok; Sv, vf, tb = T3.pack(jnp.asarray(TH)); band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb)
out = dict(tag=TAG, tracer=M.TRACER, boxes=BOXES, pts=PTS, res={}); print(f"[{TAG}] tracer {M.TRACER}, RES {n}, box {BOX}, dx {BOX / n:.3f}; {len(PTS)} FoG point(s); theta {onp.round(TH, 4)}", flush=True)
for b in BOXES:
    z = onp.load(R / f"sbc_data_ph{b}.npz"); d = z["data"].astype(float); s = jnp.asarray(z["s"].astype(float)); Fd = onp.fft.rfftn(d - d.mean())
    if b == BOXES[0]:
        x_ = d - d.mean(); print(f"[{TAG}] ABSOLUTE: data ph{b} mean {d.mean():.4f} sigma {x_.std():.3f} skew {(x_ ** 3).mean() / x_.std() ** 3:.1f} max {d.max():.0f}; phases sd {float(jnp.std(s)):.4f}", flush=True)
    for a, dp, wp in PTS:
        t_ = tb if S3 else (dict(tb, vir_alpha=a, vir_dp=dp, vir_wp=wp) if dp > 0 else dict(tb, vir_alpha=a)); G = M.GALAXY_CH(s, Sv, vf, t_); Gf, dd = M.SPLIT_FIXED(G, jnp.zeros(M.SHAPE)); Gf = onp.asarray(Gf); dd = onp.asarray(dd)
        F0 = onp.fft.rfftn(-dd - (-dd).mean()); X = onp.fft.rfftn(Gf - Gf.mean(axis=(1, 2, 3), keepdims=True), axes=(1, 2, 3))
        A_ = onp.array([[(wm * (X[i] * onp.conj(X[j])).real).sum() for j in range(len(X))] for i in range(len(X))]); B_ = onp.array([(wm * (X[i] * onp.conj(Fd - F0)).real).sum() for i in range(len(X))]); c = onp.linalg.solve(A_, B_)
        Fm = F0 + onp.tensordot(c, X, 1); pr = onp.abs(Fd - Fm) ** 2 * nrm; pd, pm = onp.abs(Fd) ** 2 * nrm, onp.abs(Fm) ** 2 * nrm; gm = [float(g_.mean()) for g_ in Gf]
        out["res"].setdefault(f"{a}:{dp}:{wp}", []).append(dict(chi2=float((W * pr)[ok].sum() * NB / dof), chi2_k02=float((W * pr)[ok2].sum() * NB / dof2), R=(band(pr) * NB).tolist(), dP2=((band(pd * L2) - band(pm * L2)) / band(pd)).tolist(),
                                                                  r=(band((Fd * onp.conj(Fm)).real * nrm) / onp.sqrt(band(pd) * band(pm))).tolist(), P0=(band(pd) / (band(pm) + 1 / NB)).tolist(), c=c.tolist(), chan_mean=gm))
    print(f"[{TAG}] box {b} done", flush=True)
av = lambda k_, q: onp.mean([onp.asarray(m_[q]) for m_ in out["res"][k_]], 0)
print(f"\n[{TAG}] {M.TRACER}, {len(BOXES)} boxes at the TRUE phases, 256^3 / 500 Mpc/h, fits in k <= 0.3 ({'7' if S3 else '4'} coefficients); chi2 in units of 1 / 4.626e-4 = 2162\n"
      " alpha:DP:WP        chi2/dof (k<=.2)   R(k) per band                                dP2/P0 per band                              r(k) .2-.25 .25-.3   P0d/(P0m+N) .05-.1 .25-.3")
for k_ in out["res"]:
    print(f"  {k_:16s} {av(k_, 'chi2'):.4f}  {av(k_, 'chi2_k02'):.4f}   " + " ".join(f"{v:.3f}" for v in av(k_, "R")) + "   " + " ".join(f"{v:+.3f}" for v in av(k_, "dP2")) + f"   {av(k_, 'r')[4]:.4f} {av(k_, 'r')[5]:.4f}      {av(k_, 'P0')[1]:.3f} {av(k_, 'P0')[5]:.3f}")
    print(f"       coefficients {onp.round(av(k_, 'c'), 3)}" + (f"; galaxy weight per channel c_i <G_i>: {onp.round(av(k_, 'c') * av(k_, 'chan_mean'), 3)} (S3: 3 central hats, 3 satellite hats, matter)" if S3 else ""))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_truephase_256_{TAG}.json").write_text(json.dumps(out, indent=1))
