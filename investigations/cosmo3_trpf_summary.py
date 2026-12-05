"""Truth-free chains of the default tracer case (SAMPLING_RESULTS 9.186 / 9.187): n 1e-3, b 0.3 sampled, Poisson pair, self-mocks, runs trpf_s<mock>/chain_c<i>.
    python cosmo3_trpf_summary.py [burn after the anneal reaches level 2, default 60]
Per mock: chains' lengths, sampling-stage (pyramid weight {2: 1}) samples after BURN, per-chain mean - truth and sd, split-R-hat over the chains, pooled
mean - truth in units of the pooled sd (the pull) and of the Fisher forecast. Over mocks: mean pull and its scatter. CPU only. -> results/cosmo3_trpf_summary.json"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]; BURN = int(sys.argv[1]) if len(sys.argv) > 1 else 60; PRE = sys.argv[2] if len(sys.argv) > 2 else "trpf"   # run prefix: trpf (free b), trpb (+ bias-amplitude move), trpA (calibrated mass), trpH (b held), trpM (b marginalised)
TR = np.array([0.3152, 0.8079, 0.6736, 0.3]); FSD = np.array([0.0204, 0.0128, 0.0320, 0.0142]); out = {}; pulls = []; offs = []


def tau(x):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac = ac / ac[0]; t = 1.0
    for m in range(1, n):
        t = 1.0 + 2.0 * ac[1:m + 1].sum()
        if m >= 5.0 * t:
            break
    return max(t, 1.0)


def rhat(ch):                                         # split R-hat (each chain halved)
    n = min(len(c) for c in ch) // 2
    if n < 10:
        return np.full(4, np.nan)
    h = np.array([c[-2 * n:][i * n:(i + 1) * n] for c in ch for i in (0, 1)]); W = h.var(1, ddof=1).mean(0); B = n * h.mean(1).var(0, ddof=1); return np.sqrt(((n - 1) / n * W + B / n) / W)


for sd in range(1000, 1012):
    ch = []; info = []
    for i in range(8):
        f = R / f"cosmo3_muse_{PRE}_s{sd}/jhmc/chain_c{i}.json"
        if not f.exists():
            continue
        rec = json.loads(f.read_text())["rec"]; q = np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in rec]); samp = np.array([bool(r.get("pyr")) and r["pyr"].get("2") == 1.0 for r in rec])
        t2 = int(np.argmax(samp)) if samp.any() else len(rec); x = q[t2 + BURN:]; info.append((i, len(rec), t2, len(x), float(np.mean([r["acc"] for r in rec[t2:]])) if samp.any() else np.nan))
        if len(x) >= 30:
            ch.append(x)
    if not info:
        continue
    print(f"== mock {sd}: chains (index, length, level-2 start, samples, acceptance) {[(a, b, c, d, round(e, 2)) for a, b, c, d, e in info]}")
    if not ch:
        continue
    for x in ch:
        print(f"     chain: n {len(x)} mean - truth {np.round(x.mean(0) - TR, 4)} sd {np.round(x.std(0), 4)} tau {np.round([tau(x[:, k]) if x[:, k].std() > 0 else np.nan for k in range(4)], 1)}")
    a = np.concatenate(ch); m = a.mean(0) - TR; s = np.maximum(a.std(0), 1e-12); rh = rhat(ch) if len(ch) > 1 else np.full(4, np.nan); ess = sum(len(x) / np.array([tau(x[:, k]) if x[:, k].std() > 0 else np.nan for k in range(4)]) for x in ch)
    print(f"   pooled {len(a)} samples of {len(ch)} chains: mean - truth {np.round(m, 4)}  sd {np.round(s, 4)} (Fisher forecast {FSD})  PULL {np.round(m / s, 2)}  split R-hat {np.round(rh, 2)}  ESS ~{np.round(ess, 0)}")
    out[sd] = dict(n=[len(x) for x in ch], mean_minus_truth=m.tolist(), sd=s.tolist(), pull=(m / s).tolist(), rhat=rh.tolist(), ess=ess.tolist()); pulls.append(m / s); offs.append(m)
if len(pulls) > 1:
    p = np.array(pulls); o = np.array(offs); print(f"== {len(p)} mocks: mean pull {np.round(p.mean(0), 2)} +- {np.round(p.std(0, ddof=1) / np.sqrt(len(p)), 2)} (expect 0 +- {1 / np.sqrt(len(p)):.2f}); rms pull {np.round(np.sqrt((p ** 2).mean(0)), 2)} (expect ~1); mean offset {np.round(o.mean(0), 4)} +- {np.round(o.std(0, ddof=1) / np.sqrt(len(o)), 4)}")
    out["all"] = dict(mean_pull=p.mean(0).tolist(), rms_pull=np.sqrt((p ** 2).mean(0)).tolist(), mean_offset=o.mean(0).tolist())
(ROOT / f"results/cosmo3_{PRE}_summary.json").write_text(json.dumps(out, indent=1))
