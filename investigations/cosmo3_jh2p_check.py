"""Health checks of the two-phase joint HMC (slurm/cosmo3_jh2p_1node.sbatch, SAMPLING_RESULTS 9.140). CPU only: reads the chain records.

    python cosmo3_jh2p_check.py XRUN [--from T0]        # chains $PSCRATCH/hyppm_runs/cosmo3_muse_<XRUN>/jhmc/chain_b*.json ; T0 default 110 (end of adaptation)

Per chain: trajectories, phase, and over the trajectories from T0: acceptance, box-exit fraction (dH = inf), step, the position of every sampled parameter
in its box (0 = lower wall, 1 = upper wall), the drift of U between the two halves in units of its scatter. Pooled: mean, sd, split-R-hat, and pulls --
against the generating parameters for a self-mock, against the Abacus cosmology for Abacus data (b1 and the coefficients: distance from the table's
prior mean in prior sd). Each check prints PASS / FAIL against the expectations of 9.140; nothing here is a posterior claim until every line passes.
-> results/cosmo3_jh2p_check_<XRUN>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

a = sys.argv[1:]; XRUN = a[0]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 110
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); JD = R / f"cosmo3_muse_{XRUN}/jhmc"; ROOT = Path(__file__).resolve().parents[1]
ABA = "aba" in XRUN; tab = np.load(R / "noise_tab/tab_final.npz"); BMU, BSD = np.asarray(tab["heft_mean"], float), np.asarray(tab["heft_sd"], float)
LO = np.r_[0.115, 2.6, 0.56, 1.0, BMU[1:] - 30 * BSD[1:]]; HI = np.r_[0.175, 3.5, 0.80, 1.45, BMU[1:] + 30 * BSD[1:]]
NM = ["omega_m", "lnA", "h", "b1", "c_d2", "c_s2", "c_lap", "Omega_m", "sigma_8"]; S8 = 0.8076 if ABA else float(np.load(R / "cosmo3_sbi_jh128/sim_00000.npz")["s8"])
X, out, fails = {}, dict(run=XRUN, t0=T0, chains={}), []


def chk(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        fails.append(msg)


p0 = None
for f in sorted(JD.glob("chain_b*.json")):
    j = json.loads(f.read_text()); rec = j["rec"]; t = f.stem[6:]; p0 = np.array(j["p0"], float) if p0 is None else p0
    n = len(rec); n7 = sum(1 for r in rec if r["t"] >= 70); use = [r for r in rec if r["t"] >= T0]
    print(f"\n{t}: {n} trajectories ({'phase 2' if n > 70 else 'phase 1'}), {len(use)} from t = {T0}")
    if len(use) < 40:
        print("  too short to judge (need >= 40 trajectories after the adaptation)"); continue
    P = np.array([list(r["p"])[:7] + [0.0] * (7 - len(r["p"])) for r in use]); x = np.c_[P, [r["Om"] for r in use], [r["s8"] for r in use]]; X[t] = x
    dH = np.array([np.inf if r["dH"] is None else float(r["dH"]) for r in use]); acc = float(np.mean([r["acc"] for r in use])); ex = float(np.mean(~np.isfinite(dH)))
    eps = float(np.median([r["eps"] for r in use])); U = np.array([r["U"] for r in use]); h_ = len(U) // 2; drift = float((U[h_:].mean() - U[:h_].mean()) / max(U.std(), 1e-9))
    pos = (P.mean(0) - LO) / (HI - LO); wall = [(NM[i], round(float(pos[i]), 3)) for i in range(4) if pos[i] < 0.05 or pos[i] > 0.95]
    print(f"  acc {acc:.2f}  box exits {ex:.2f}  eps {eps:.4f}  U drift {drift:+.2f} sd  position in box " + " ".join(f"{NM[i]} {pos[i]:.2f}" for i in range(7)))
    chk(0.5 <= acc <= 0.95, f"{t} acceptance {acc:.2f} in [0.5, 0.95]"); chk(ex < 0.05, f"{t} box exits {ex:.2f} < 0.05"); chk(eps > 0.008, f"{t} step {eps:.4f} > 0.008 (not collapsed)")
    chk(not wall, f"{t} cosmology + b1 off the walls {wall if wall else ''}"); chk(abs(drift) < 1.0, f"{t} U stationary (drift {drift:+.2f} sd between halves)")
    cz = (P.mean(0)[4:] - BMU[1:]) / BSD[1:]; chk(bool(np.all(np.abs(cz) < 6)), f"{t} coefficients within 6 prior sd of the table mean ({np.round(cz, 1)})")
    out["chains"][t] = dict(n=n, acc=acc, exits=ex, eps=eps, drift=drift, pos=pos.tolist(), mean=x.mean(0).tolist(), sd=x.std(0).tolist())
if len(X) >= 2:
    n = min(len(x) for x in X.values()); A = np.stack([x[-n:] for x in X.values()]); nh = n // 2; S = np.concatenate([A[:, :nh], A[:, nh:2 * nh]])
    Wv = S.var(1, ddof=1).mean(0); Bv = nh * S.mean(1).var(0, ddof=1); rhat = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / np.maximum(Wv, 1e-300)); Pp = A.reshape(-1, 9); pm, ps = Pp.mean(0), Pp.std(0)
    if ABA:      # Abacus base cosmology; b1 and the coefficients against the table (refit at the true phases)
        truth = np.r_[0.14237, 3.0364, 0.6736, BMU, 0.14237 / 0.6736 ** 2, S8]
    else:
        truth = np.r_[p0[:4], BMU[1:] if len(p0) < 7 else p0[4:7], p0[0] / p0[2] ** 2, S8]
    pull = (pm - truth) / ps; print(f"\npooled {len(A)} chains x {n} trajectories (truth: {'Abacus cosmology, table coefficients' if ABA else 'the generating parameters'})\n      " + " ".join(f"{v:>9s}" for v in NM))
    for lab, v, f_ in [("truth", truth, "{:9.4f}"), ("mean", pm, "{:9.4f}"), ("sd", ps, "{:9.4f}"), ("pull", pull, "{:+9.2f}"), ("R-hat", rhat, "{:9.3f}")]:
        print(f"{lab:6s}" + " ".join(f_.format(x) for x in v))
    chk(bool(rhat[[0, 1, 2, 3, 7, 8]].max() < 1.1), f"split-R-hat of cosmology + b1 < 1.1 (max {rhat[[0, 1, 2, 3, 7, 8]].max():.2f})")
    chk(bool(np.abs(pull[[7, 8, 2]]).max() < 2.5), f"|pull| of Omega_m, sigma_8, h < 2.5 ({np.round(pull[[7, 8, 2]], 2)})" + ("" if not ABA else "   [Abacus: a FAIL here with every sampler check passing is a MODEL result, see 9.140]"))
    out.update(names=NM, truth=truth.tolist(), mean=pm.tolist(), sd=ps.tolist(), pull=pull.tolist(), rhat=rhat.tolist(), n=n)
out["fails"] = fails; (ROOT / "results" / f"cosmo3_jh2p_check_{XRUN}.json").write_text(json.dumps(out, indent=1))
print(f"\n{XRUN}: {'ALL CHECKS PASS' if (not fails and len(X) >= 2) else str(len(fails)) + ' check(s) failed' if fails else 'not enough trajectories yet'}  -> results/cosmo3_jh2p_check_{XRUN}.json")
