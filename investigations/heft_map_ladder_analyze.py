"""SAMPLING_RESULTS 9.117: direct target MAP vs resolution/step ladder -> target. Wall time (incl. per-rung process setup) to reach the target U within
dU of the direct arm's final value; per-shell agreement of the phases (snapshots every 25 target iterations) with the direct arm's converged MAP and with
the true phases; power of the MAP phases per shell (prior arbitrage check: amplitude ratio to the direct MAP).
    python heft_map_ladder_analyze.py DIR   -> results/heft_map_ladder.json, figures/heft_map_ladder.{png,pdf}"""
import glob, json, re, sys
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S   # noqa: E402
O = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[1]; BOX, N = 500.0, 256
log = (O / "log_map.txt").read_text(); walls = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"rung N (\d+) x\d+ NP \d+ k [\d.]+ its \d+ wall (\d+) s", log)]
Z = {t: onp.load(O / f"{t}.npz") for t in ("L1", "L2", "L3", "L4", "D") if (O / f"{t}.npz").exists()}
pre = sum(w for (n, w), t in zip(walls, ("L1", "L2", "L3")) if t in Z)          # ladder rungs before the target, wall incl. setup
setupL4, setupD = float(Z["L4"]["setup"]), float(Z["D"]["setup"])
trL, trD = Z["L4"]["trace"], Z["D"]["trace"]; uD = float(trD[-1, 1])
k1 = 2 * onp.pi * onp.fft.fftfreq(N, BOX / N); k3 = 2 * onp.pi * onp.fft.rfftfreq(N, BOX / N)
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
SH = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6)]


def corr(a, b):
    A, Bk = onp.fft.rfftn(a), onp.fft.rfftn(b); out = []
    for lo, hi in SH:
        m = (KM >= lo) & (KM < hi) & (KM > 0); x = (W[m] * (A[m].conj() * Bk[m]).real).sum()
        out.append((float(x / onp.sqrt((W[m] * abs(A[m]) ** 2).sum() * (W[m] * abs(Bk[m]) ** 2).sum())), float(onp.sqrt((W[m] * abs(A[m]) ** 2).sum() / (W[m] * abs(Bk[m]) ** 2).sum()))))
    return out


sD = Z["D"]["s"]; sT = onp.load(O.parent / "cycdata_N256.npz")["s"]; res = dict(pre_ladder_wall_s=pre, setup_target_s=[setupL4, setupD], U_direct_final=uD, U_ladder_final=float(trL[-1, 1]))
print(f"pre-target ladder wall (3 rungs incl. setup) {pre} s; target setup {setupL4:.0f} / {setupD:.0f} s; final U ladder {trL[-1, 1]:.1f} vs direct {uD:.1f}")
for dU in (100.0, 10.0, 1.0):
    tL = next((pre + setupL4 + t for _, u, t in trL if u <= uD + dU), None); tD = next((setupD + t for _, u, t in trD if u <= uD + dU), None)
    itL = next((int(k) for k, u, _ in trL if u <= uD + dU), None); itD = next((int(k) for k, u, _ in trD if u <= uD + dU), None)
    res[f"reach_U_within_{dU:g}"] = dict(ladder_wall_s=tL, direct_wall_s=tD, ladder_target_its=itL, direct_its=itD)
    print(f"  U <= U_direct_final + {dU:g}: ladder {tL and round(tL)} s ({itL} target its) vs direct {tD and round(tD)} s ({itD} its)" + (f" -> speed-up {tD / tL:.2f}x" if tL and tD else ""))
snaps = {}
for arm in ("L4", "D"):
    for f in sorted(glob.glob(str(O / f"{arm}_it*.npy"))):
        it = int(re.search(r"_it(\d+)", f).group(1)); s_ = onp.load(f).astype(float)
        snaps.setdefault(arm, []).append(dict(it=it, vs_direct=corr(s_, sD), vs_truth=corr(s_, sT)))
res["snapshots"] = snaps; res["final_vs_direct"] = corr(Z["L4"]["s"], sD); res["direct_vs_truth"] = corr(sD, sT); res["shells"] = SH
print("shells", SH)
for arm in ("L4", "D"):
    for r in snaps.get(arm, []):
        print(f"  {arm} it {r['it']:3d}: r vs direct-final " + " ".join(f"{c:.3f}" for c, _ in r["vs_direct"]) + " | r vs truth " + " ".join(f"{c:.3f}" for c, _ in r["vs_truth"]))
print("  ladder final vs direct final: r " + " ".join(f"{c:.4f}" for c, _ in res["final_vs_direct"]) + " | amplitude " + " ".join(f"{a:.3f}" for _, a in res["final_vs_direct"]))
json.dump(res, open(ROOT / "results" / "heft_map_ladder.json", "w"), indent=1)
S.use_prd_style(0.85); fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(setupD + trD[:, 2], trD[:, 1] - uD, color=S.SERIES[0], lw=1.8, label="direct (512/Gpc 2x, 12 steps)")
ax[0].plot(pre + setupL4 + trL[:, 2], trL[:, 1] - uD, color=S.SERIES[1], lw=1.8, label="ladder -> target")
ax[0].axvline(pre, color=S.SERIES[1], lw=0.8, ls=":"); ax[0].set_yscale("symlog", linthresh=1); ax[0].set_xlabel("wall time incl. setup [s]"); ax[0].set_ylabel(r"$U - U_{\rm direct,final}$"); ax[0].legend(fontsize=8)
kcen = [0.5 * (a + b) for a, b in SH]
for arm, col, lab in (("L4", S.SERIES[1], "ladder"), ("D", S.SERIES[0], "direct")):
    for r in snaps.get(arm, [])[::2]:
        ax[1].plot(kcen, [c for c, _ in r["vs_truth"]], color=col, alpha=0.3 + 0.7 * r["it"] / 200, lw=1.2)
    ax[1].plot([], [], color=col, label=f"{lab} (snapshots every 50 its)")
ax[1].set_xlabel(r"$k$ [$h$/Mpc]"); ax[1].set_ylabel("r(MAP phases, true phases)"); ax[1].legend(fontsize=8)
fig.suptitle("Phase MAP at fixed cosmology (ph3001, HEFT potential width, $k\\leq0.4$): direct at the target vs resolution / step ladder", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_map_ladder.{e}", dpi=140)
print("-> figures/heft_map_ladder.{png,pdf}, results/heft_map_ladder.json")
