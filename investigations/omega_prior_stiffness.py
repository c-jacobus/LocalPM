"""SAMPLING_RESULTS.md sec 9 diagnostic (2026-10-15), CPU only, no forward model: the Omega_m curvature that the PARTIAL
parametrisation's prior term 1/2 |R^a u|^2 - sum a_k log R_k carries by itself, per k shell, against the k-diagonal mass
1 + F(k). Per real degree of freedom the expected curvature at equilibrium is 2 a_k^2 (d ln S_k / d Omega_m)^2 (S the
prior filter sqrt(P/dx^3) at fixed sigma_8). Its sum over the super-box is what the chains measured as the theta Schur
mass and as the 0.008 conditional width at fixed s' (7.33-7.37): 1.9e4 / 1.2e4 / 7.3e3 at Omega_m 0.26 / 0.3175 / 0.41
against 2.1e4 / 1.3e4 / 8e3 measured at release. The modes that carry it (k = 0.2-0.7, a_k 0.1-0.9) are mostly OUTSIDE
the data-constrained region, where they contribute nothing to the marginal, and they are over-massed by 1 + F_avg(k).
    JAX_PLATFORMS=cpu python omega_prior_stiffness.py [FISHER.npy ...]  -> results/omega_prior_stiffness.json
Env: OM_RES (128), OM_BOX (250), OM_NLEAP x OM_EPS_MAX (27 x 0.05) for the trajectory length, PS_OMS (0.26,0.3175,0.41)."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

RES, BOX = int(os.environ.get("OM_RES", 128)), float(os.environ.get("OM_BOX", 250.0)); DX = BOX / RES
T_TRAJ = int(os.environ.get("OM_NLEAP", 27)) * float(os.environ.get("OM_EPS_MAX", 0.05))
FILES = sys.argv[1:] or [f"/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_{RES}.npy", f"/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_{RES}_pool2.npy"]
OMS = [float(v) for v in os.environ.get("PS_OMS", "0.26,0.3175,0.41").split(",")]
k1 = 2 * np.pi * np.fft.fftfreq(RES, DX); kz = 2 * np.pi * np.fft.rfftfreq(RES, DX)
km = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = np.full(km.shape[-1], 2.0); wH[0] = 1.0; wH[-1] = 1.0
wH = np.broadcast_to(wH, km.shape) * (km > 0)                       # real degrees of freedom per rfft mode
EDGES = np.array([0, 0.075, 0.125, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 3.0])


def P_of(om):
    kw = dict(hc.QUIJOTE_COSMO_KWARGS); kw["Omega_c"] = om - kw["Omega_b"]        # fixed sigma_8, h, n_s, Omega_b
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=kw, precision="double").with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
    return np.where(km > 0, np.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(np.where(km > 0, km, 1.0)))), 0.0)


def shell(x, kk, w=0.0125):
    sel = (abs(km - kk) < w) & (km > 0); return float(np.average(x[sel], weights=wH[sel]))


out = dict(res=RES, box=BOX, T_traj=T_TRAJ, files=FILES, oms=[])
Fs = {f: np.load(f) for f in FILES}
print("F at k = 0.05/0.1/0.2/0.3/0.4/0.6: " + "; ".join(f"{Path(f).stem}: " + " ".join(f"{shell(F, k):.1f}" for k in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6)) for f, F in Fs.items()))
for om0 in OMS:
    h = 0.01
    Pp, Pm = P_of(om0 + h), P_of(om0 - h)
    Lp = np.where(km > 0, 0.5 * (np.log(np.where(Pp > 0, Pp, 1)) - np.log(np.where(Pm > 0, Pm, 1))) / (2 * h), 0.0)   # d ln S / d Om
    rec = dict(om=om0, dlnP_dOm={f"{k}": 2 * shell(Lp, k) for k in (0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)}, fisher=[])
    print(f"\n##### Omega_m = {om0}: d ln P / d Om at fixed sigma_8, k = 0.03/0.05/0.1/0.2/0.3/0.5/0.8/1.2: "
          + " ".join(f"{v:+.2f}" for v in rec["dlnP_dOm"].values()))
    for f, F in Fs.items():
        a = F / (1 + F)
        contrib = wH * 2 * a ** 2 * Lp ** 2
        tot = float(contrib.sum())
        r = dict(file=f, prior_Htt=tot, sigma_cond=1 / np.sqrt(tot), prior_Htt_if_a1=float((wH * 2 * Lp ** 2).sum()), bins=[])
        print(f"=== a_k = F/(1+F) from {Path(f).stem}: E[prior H_tt] = {tot:.3e} (sigma {1/np.sqrt(tot):.4f}); a = 1 everywhere would give {r['prior_Htt_if_a1']:.3e}")
        print("  k-bin        N_real   <a>      <F>   <dlnS/dOm>  prior H_tt  cum.frac  omega*T(unconstrained)  tau(traj)")
        cum = 0.0
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            sel = (km > lo) & (km <= hi)
            if not sel.any():
                continue
            n = float(wH[sel].sum()); c = float(contrib[sel].sum()); cum += c
            Fm = float(np.average(F[sel], weights=wH[sel])); am = float(np.average(a[sel], weights=wH[sel])); Lm = float(np.average(Lp[sel], weights=wH[sel]))
            wT = T_TRAJ / np.sqrt(1 + Fm)                              # a prior-dominated mode (curvature 1) under mass 1 + F
            tau = float(min(2 / wT ** 2, 9999)) if wT < 1.5 else 1.0
            r["bins"].append(dict(k_lo=float(lo), k_hi=float(hi), n_real=n, a_mean=am, F_mean=Fm, dlnS_dOm=Lm, prior_Htt=c, cum_frac=cum / tot, omega_T=float(wT), tau_traj=tau))
            print(f"  {lo:4.2f}-{hi:4.2f}  {n:8.0f}  {am:5.3f}  {Fm:8.1f}  {Lm:+8.3f}   {c:9.1f}    {cum/tot:5.2f}      {wT:8.3f}            {tau:6.0f}")
        rec["fisher"].append(r)
    out["oms"].append(rec)
res = Path(__file__).resolve().parents[1] / "results" / "omega_prior_stiffness.json"
res.write_text(json.dumps(out, indent=1)); print(f"-> {res}")
