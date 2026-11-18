"""SAMPLING_RESULTS 9.108: exact joint HMC over (theta + b1, phases) on the k <= 0.3 self-mock, MAP-shifted vs plain whitened coordinates
(cosmo3_muse.py jhmc). Per chain after warm-up: acceptance, mean / sd of (Omega_m, sigma_8, h, c_delta) as pulls from the truth, the integrated
autocorrelation time (Sokal window) per parameter, ESS per hour, and the band temperatures (9.20 gate B: 1 at equilibrium).
    python cosmo3_jhmc_report.py [TAG ...] [--burn N]   (default tags shift_t plain_t shift_o plain_o)
"""
import json, sys
from pathlib import Path
import numpy as np
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jhmc_k03/jhmc"); a = sys.argv[1:]
BURN = int(a[a.index("--burn") + 1]) if "--burn" in a else 30; tags = [t for t in a if not t.startswith("--") and not t.isdigit()] or ["shift_t", "plain_t", "shift_o", "plain_o"]
TR = dict(Om=0.3152, s8=0.8079, h=0.6736, c_d=1.2222)   # p0 = the self-mock truth (c_d held value); NM = ["Om", "s8", "h", "c_d"]
NM = ["Om", "s8", "h", "c_d"]


def tau(x):
    x = np.asarray(x) - np.mean(x); n = len(x)
    if n < 8 or x.std() == 0:
        return np.nan
    f = np.fft.rfft(x, 2 * n); acf = np.fft.irfft(f * np.conj(f))[:n]; acf /= acf[0]; t = 1.0
    for m in range(1, n):
        t = 1 + 2 * acf[1:m + 1].sum()
        if m >= 5 * t:
            break
    return t


out = {}
for tg in tags:
    f = D / f"chain_{tg}.json"
    if not f.exists():
        print(tg, "no chain yet"); continue
    c = json.loads(f.read_text()); R = [r for r in c["rec"] if r["t"] >= BURN]
    if len(R) < 10:
        print(tg, f"only {len(R)} post-burn samples"); continue
    X = {"Om": [r["Om"] for r in R], "s8": [r["s8"] for r in R], "h": [r["h"] for r in R], "c_d": [r["p"][3] for r in R]}
    acc = np.mean([r["acc"] for r in R]); sec = 32.0; T = np.array([r["T"] for r in R if r["T"]])
    o = dict(n=len(R), acc=acc, shift=c["shift"])
    print(f"== {tg} (shift {'on' if c['shift'] else 'off'}): {len(R)} samples after {BURN}, acceptance {acc:.2f}, temperatures {np.round(T.mean(0), 3) if len(T) else '-'}")
    for k in NM:
        x = np.array(X[k]); t = tau(x); ess = len(x) / t if np.isfinite(t) else np.nan
        print(f"   {k:4s} mean {x.mean():.4f} sd {x.std(ddof=1):.4f}  tau {t:6.1f} traj  ESS {ess:6.1f}  ({ess / (len(x) * sec / 3600):.1f} / h)")
        o[k] = dict(mean=x.mean(), sd=x.std(ddof=1), tau=t, ess=ess)
    out[tg] = o
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_jhmc_k03_report.json").write_text(json.dumps(out, indent=1, default=float))
