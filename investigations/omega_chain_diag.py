"""Post-run health and drift diagnosis of omega_hmc_open.py `run` chains (SAMPLING_RESULTS 9.22-9.23). CPU only.

    python omega_chain_diag.py OUT.json TAG:CHAIN:FISHER[:SEED] [...]      (SEED = the mock's OM_SEED, default 0)

Per chain, after the release (the first trajectory that moves Omega_m):
  * the Omega_m trace: mean, sd, integrated autocorrelation time (Sokal window), ESS, the means of its first / second halves
    (drift), acceptance and step;
  * the per-band Stein statistic sum Re(u* dU/du) / n_dof (equilibrium 1), averaged over the trajectories with a batch-means error
    (per trajectory it is dominated by (1 + F) mu (u - mu) in constrained bands: only the average is informative);
  * from the snapshots (every OM_SNAP_EVERY): the state's PHYSICAL delta_L = irfft(rfft(u) x eff(Om)) per k band -- its power
    against the prior P(k; Om_state) and against the truth's realised power, and r(k) with the true delta_L. 9.20's mechanism: a
    state whose constrained modes are COLD (power below the truth's) reads Omega_m HIGH; this measures it on the chain itself.
P(k; Om) from the OM_FORWARD=split spline table (the same Eisenstein-Hu P that build_cosmo gives the chunk forward's packs).
"""
import json
import sys
from pathlib import Path

import numpy as onp
from scipy.interpolate import CubicSpline

RES, BOX, OM_TRUE, SEED = 128, 250.0, 0.3175, 0
DX = BOX / RES
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
TABLE = RUNS / "omega_split_table_r128_b250_np12_a0.1_0.0900_0.7100_h0.005.npz"
EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 10.0]

k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
WH = onp.full(KM.shape, 2.0); WH[..., 0] = 1.0; WH[..., -1] = 1.0
BAND = onp.digitize(KM, EDGES) - 1
z = onp.load(TABLE)
KU, KINV = onp.unique(KM.ravel(), return_inverse=True)
LNP = CubicSpline(z["nodes"], z["lnP"], axis=0)


def sqrt_var(om):
    P = onp.exp(LNP(om))[KINV].reshape(KM.shape)
    return onp.where(KM > 0, onp.sqrt(P / DX ** 3), 0.0)


S_FID = sqrt_var(OM_TRUE)


def eff(om, A):
    """partial coordinates: delta_L = S_fid^a S(om)^(1-a) u (omega_hmc_open make_model eff_sqrt_var)."""
    S = sqrt_var(om)
    R = onp.where(S > 0, S_FID / onp.where(S > 0, S, 1.0), 1.0)
    return S_FID / R ** (1.0 - A)


def band_sum(x):
    return onp.asarray([float((WH * x)[(BAND == b) & (KM > 0)].sum()) for b in range(len(EDGES) - 1)])


def tau_int(x):
    x = onp.asarray(x) - onp.mean(x); n = len(x)
    if n < 8 or x.std() == 0:
        return float("nan")
    f = onp.fft.rfft(x, 2 * n); ac = onp.fft.irfft(f * onp.conj(f))[:n]; ac /= ac[0]
    t = 1.0
    for m in range(1, n):
        t += 2 * ac[m]
        if m >= 5 * t:
            break
    return float(t)


def batch_err(x, nb=5):
    x = onp.asarray(x)
    if len(x) < 2 * nb:
        return float("nan")
    b = onp.array_split(x, nb)
    return float(onp.std([v.mean() for v in b], ddof=1) / onp.sqrt(nb))


def chain(tag, c, fisher, seed=SEED):
    d = RUNS / f"omega_hmc_{tag}" / f"chain{c}"
    h = json.loads(str(onp.load(d / "state.npz", allow_pickle=True)["hist"]))
    # the release is not a hist phase ("warm" -> "sample" is the step adaptation): it is the first trajectory that moved Omega_m
    i0 = next((i for i, r in enumerate(h) if r["om"] != h[0]["om"]), len(h))
    post = h[i0:]
    out = dict(tag=tag, chain=c, seed=seed, n_traj=len(h), n_post=len(post))
    if post:
        om = onp.asarray([r["om"] for r in post])
        t = tau_int(om); n = len(om)
        out.update(release_it=post[0]["it"], om_mean=float(om.mean()), om_sd=float(om.std()), tau=t, ess=float(n / t) if t == t else float("nan"),
                   om_first_half=float(om[: n // 2].mean()), om_second_half=float(om[n // 2:].mean()),
                   om_last10=float(om[-10:].mean()), acc=float(onp.mean([r["acc"] for r in post])),
                   eps=float(onp.median([r["eps"] for r in post])),
                   seconds_per_traj=float(onp.median(onp.diff([r["t"] for r in post]))) if n > 2 else float("nan"))
        st = onp.asarray([r["stein"] for r in post if r.get("stein")], float)
        if len(st):
            out["stein_mean"] = [float(v) for v in onp.nanmean(st, 0)]
            out["stein_err"] = [batch_err(st[:, j]) for j in range(st.shape[1])]
    # snapshots: the physical state's power per band vs prior and truth
    A = onp.load(fisher); A = A / (1.0 + A)
    s_true = onp.random.default_rng(seed).standard_normal((RES,) * 3)
    Ft = onp.fft.rfftn(s_true) * S_FID
    Pt = band_sum(onp.abs(Ft) ** 2)
    rows = []
    for f in sorted(d.glob("snap_*.npz")):
        zz = onp.load(f)
        o = float(zz["om"]); it = int(f.stem.split("_")[1])
        Fs = onp.fft.rfftn(onp.asarray(zz["s"], float)) * eff(o, A)
        Ps, Pc = band_sum(onp.abs(Fs) ** 2), band_sum((Fs * onp.conj(Ft)).real)
        Pp = band_sum(sqrt_var(o) ** 2 * RES ** 3)               # prior expectation of |F|^2 at the state's Omega_m
        rows.append(dict(it=it, om=o, pow_vs_prior=list(Ps / Pp), pow_vs_truth=list(Ps / Pt), r=list(Pc / onp.sqrt(Ps * Pt))))
    out["snaps"] = rows
    out["truth_pow_vs_prior"] = list(Pt / band_sum(S_FID ** 2 * RES ** 3))
    return out


def main():
    res = dict(bands=EDGES, chains=[])
    for spec in sys.argv[2:]:
        tag, c, fisher, *sd = spec.split(":")
        r = chain(tag, int(c), fisher, int(sd[0]) if sd else SEED)
        res["chains"].append(r)
        print(f"== {tag} chain {c}: {r['n_traj']} trajectories, {r['n_post']} after release")
        if r["n_post"]:
            print(f"   Omega_m {r['om_mean']:.4f} +- {r['om_sd']:.4f} (tau {r['tau']:.1f}, ESS {r['ess']:.1f}); halves "
                  f"{r['om_first_half']:.4f} / {r['om_second_half']:.4f}; last 10 {r['om_last10']:.4f}; acc {r['acc']:.2f} eps {r['eps']:.3f}"
                  f" ({r['seconds_per_traj']:.0f} s / traj)")
            if "stein_mean" in r:
                print("   Stein bands " + "  ".join(f"{m:+.2f}+-{e:.2f}" for m, e in zip(r["stein_mean"], r["stein_err"])))
        print("   truth power / prior per band: " + " ".join(f"{v:.3f}" for v in r["truth_pow_vs_prior"]))
        for s in r["snaps"][-6:]:
            print(f"   snap {s['it']:4d} Om {s['om']:.4f}  P/P_truth " + " ".join(f"{v:.3f}" for v in s["pow_vs_truth"])
                  + "  r " + " ".join(f"{v:.3f}" for v in s["r"]))
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
