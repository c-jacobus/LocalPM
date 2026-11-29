"""Gate of LH_BK_COARSE=1 (the 2LPT lattice of the convf long-range reference B_k deposited on the 2x coarser mesh; DIFFPM_DESIGN.md 21.2)
against the default fine deposit, the C = 512 production tile with ICs (bench_lc_chunk512_full.py BENCH_SAVE outputs of both runs):
absolute moments of each light-cone matter field, k-resolved P ratio and 1 - r on the whole tile field (aggregate power per shell first),
and the gradient d/d eps (relative difference; the operator changes, so it is above the 1.5-1.8e-4 run-to-run floor).
    python gate_bk_coarse.py <ref prefix> <test prefix> [tag] -> results/gate_bk_coarse<tag>.json"""
import json, sys
from pathlib import Path
import numpy as onp
REPO = Path(__file__).resolve().parents[1]
A, B = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
ma, mb = onp.load(A + "_m.npy").astype(onp.float64), onp.load(B + "_m.npy").astype(onp.float64)
ga, gb = onp.load(A + "_ge.npy").astype(onp.float64), onp.load(B + "_ge.npy").astype(onp.float64)
mom = lambda x: dict(mean=float(x.mean()), sigma=float(x.std()), skew=float((((x - x.mean()) / x.std()) ** 3).mean()), max=float(x.max()))
rec = dict(shape=list(ma.shape), absolute=dict(ref=mom(ma), test=mom(mb)),
           field_rel_rms=float(onp.sqrt(((mb - ma) ** 2).mean() / ma.var())),
           grad_rel=float(onp.sqrt(((gb - ga) ** 2).sum() / (ga ** 2).sum())))
dx = 1000.0 / 512
n = ma.shape[0]
FA, FB = onp.fft.rfftn(ma / ma.mean() - 1), onp.fft.rfftn(mb / mb.mean() - 1)
k1 = 2 * onp.pi * onp.fft.fftfreq(n, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(ma.shape[2], dx)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
ed = [0.0063, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.6]
sh = []
for lo, hi in zip(ed[:-1], ed[1:]):
    q = (K >= lo) & (K < hi)
    pa, pb, x = (abs(FA[q]) ** 2).sum(), (abs(FB[q]) ** 2).sum(), (FA[q] * FB[q].conj()).real.sum()
    sh.append(dict(k_lo=lo, k_hi=hi, n_modes=int(q.sum()), P_ratio_minus_1=float(pb / pa - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb))))
rec["k_shells"] = sh
worst_P = max(abs(s["P_ratio_minus_1"]) for s in sh if s["k_hi"] <= 0.5)
worst_r = max(s["one_minus_r"] for s in sh if s["k_hi"] <= 0.5)
rec["verdict"] = "PASS" if worst_P < 1e-3 and worst_r < 1e-4 else "FAIL"      # the LH_LP_COARSE bar: P within 1e-4 .. 1e-3 to k 0.5
rec["worst_to_k0.5"] = dict(P=worst_P, one_minus_r=worst_r)
print(json.dumps(rec, indent=1))
(REPO / "results" / f"gate_bk_coarse{tag}.json").write_text(json.dumps(rec, indent=1))
