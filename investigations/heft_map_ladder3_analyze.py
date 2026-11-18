"""SAMPLING_RESULTS 9.117: compare the phase-MAP ladder arms (heft_map_ladder.py; run dirs <ROOT>/<arm>/g{64,128,256}_*): cost, convergence of the target
stage, final phase quality, and SMOOTHNESS of the climb.
  cost: per grid process total wall (incl. import + data + per-stage model builds), the compute inside stages; cumulative wall at the target stage's start.
  target stage: U(it) and wall; U reached at it 10 / 25 / 50.
  final quality: per-shell r(MAP, true phases); r(MAP, best final MAP over arms); amplitude ratio to the best (prior-arbitrage check).
  smoothness, per handoff (stage -> next stage, also across grids):
    shock   = |g|_P of the NEW stage objective at the handed-up state / |g|_P of the OLD objective at that state (= how far the new problem's
              optimum moved; 1 = no change, large = a jolt that L-BFGS must absorb with a reset history);
    U_tgt   = the TARGET model's U at every stage end (eval json, if present): a smooth climb decreases it monotonically;
    disturb = 1 - r(stage end, next stage end) per shell, in shells the earlier stage had fitted (how much later stages undo earlier work).
    python heft_map_ladder3_analyze.py ROOT [arms]   -> results/heft_map_ladder3.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as onp
ROOTD = Path(sys.argv[1]); ARMS = sys.argv[2:] or ["B", "C", "D", "A", "E"]; BOX, N = 500.0, 256
k1 = 2 * onp.pi * onp.fft.fftfreq(N, BOX / N); k3 = 2 * onp.pi * onp.fft.rfftfreq(N, BOX / N)
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
SH = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6)]; MASKS = [(KM >= a) & (KM < b) & (KM > 0) for a, b in SH]


def up(s):
    n = s.shape[0]
    if n == N:
        return s.astype(float)
    F = onp.fft.rfftn(s.astype(float)); h = n // 2; out = onp.zeros((N, N, N // 2 + 1), complex); src = onp.r_[0:h, h + 1:n]; dst = onp.r_[0:h, N - h + 1:N]
    out[onp.ix_(dst, dst, onp.arange(h))] = F[onp.ix_(src, src, onp.arange(h))]; return onp.fft.irfftn(out * (N / n) ** 1.5, s=(N,) * 3)


def corr(Fa, Fb):
    return [float((W[m] * (Fa[m].conj() * Fb[m]).real).sum() / onp.sqrt((W[m] * abs(Fa[m]) ** 2).sum() * (W[m] * abs(Fb[m]) ** 2).sum())) for m in MASKS]


def amp(Fa, Fb):
    return [float(onp.sqrt((W[m] * abs(Fa[m]) ** 2).sum() / (W[m] * abs(Fb[m]) ** 2).sum())) for m in MASKS]


import os
FT = onp.fft.rfftn(onp.load(os.environ.get("LA_TRUTH", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_mapladder2/cycdata_N256.npz"))["s"])   # true phases of the box (LA_TRUTH for another box)
res = {}; finals = {}
for arm in ARMS:
    d = ROOTD / arm
    if not (d / "g256_trace.json").exists():
        print(f"{arm}: not finished"); continue
    grids = [g for g in (64, 128, 256) if (d / f"g{g}_trace.json").exists()]; T = {g: json.load(open(d / f"g{g}_trace.json")) for g in grids}
    stages = [dict(r, grid=g) for g in grids for r in T[g]["stages"]]
    tot = {g: T[g]["total_s"] for g in grids}; comp = {g: sum(r["wall_s"] for r in T[g]["stages"]) for g in grids}; build = {g: sum(r["build_s"] for r in T[g]["stages"]) for g in grids}
    last = T[256]["stages"][-1]; tr = [t for t in T[256]["trace"] if t[0] == last["stage"] and t[1] == last["sub"]]
    pre_wall = sum(tot[g] for g in grids if g != 256) + (T[256]["total_s"] - last["wall_s"] - last["build_s"])       # everything before the target stage's iterations
    Uat = {k: next((u for (_, _, it, u, _) in tr if it == k), None) for k in (1, 10, 25, 50)}
    ends = sorted(glob.glob(str(d / "g*_s*.npz")), key=lambda p: (int(re.search(r"g(\d+)_s", p).group(1)), int(re.search(r"_s(\d+)\.npz", p).group(1))))
    Fe = [onp.fft.rfftn(up(onp.load(p)["s"])) for p in ends]; finals[arm] = Fe[-1]
    disturb = [dict(frm=Path(a).name, to=Path(b).name, one_minus_r=[1 - c for c in corr(Fa, Fb)]) for a, b, Fa, Fb in zip(ends[:-1], ends[1:], Fe[:-1], Fe[1:])]
    shocks = []
    for a, b in zip(stages[:-1], stages[1:]):
        shocks.append(dict(to=f"g{b['grid']} {b['np']}st x{b['mf']} kv{b['kv']:.3f}", gnorm_out_prev=a["gnorm_out"], gnorm_in_next=b["gnorm_in"], shock=b["gnorm_in"] / max(a["gnorm_out"], 1e-30),
                           U_out_prev=a["U_out"], U_in_next=b["U_in"]))
    ev = {}
    if (d / "eval.json").exists():
        ev = json.load(open(d / "eval.json"))["states"]
    res[arm] = dict(wall_total_s=sum(tot.values()), wall_by_grid=tot, compute_by_grid=comp, build_by_grid=build, pre_target_wall_s=pre_wall, target_stage_wall_s=last["wall_s"],
                    U_target_at=Uat, U_final=last["U_out"], final_vs_truth=corr(Fe[-1], FT), shocks=shocks, disturb=disturb, eval=ev, stage_ends=[Path(p).name for p in ends])
    print(f"\n== arm {arm}: total wall {sum(tot.values()):.0f} s (grids {', '.join(f'{g}: {tot[g]:.0f} s [compute {comp[g]:.0f}, builds {build[g]:.0f}]' for g in grids)}); "
          f"before the target stage {pre_wall:.0f} s; target stage {last['wall_s']:.0f} s")
    print(f"   target U at it 1 / 10 / 25 / 50: " + " / ".join(f"{Uat[k]:.1f}" if Uat[k] else "-" for k in (1, 10, 25, 50)) + f" | final {last['U_out']:.1f}")
    print(f"   final r vs truth per shell {SH}: " + " ".join(f"{c:.3f}" for c in corr(Fe[-1], FT)))
    for s_ in shocks:
        print(f"   handoff -> {s_['to']:24s}: |g|_P {s_['gnorm_out_prev']:.3g} -> {s_['gnorm_in_next']:.3g} (shock x{s_['shock']:.3g}); U {s_['U_out_prev']:.1f} -> {s_['U_in_next']:.1f}")
    for x in disturb:
        print(f"   disturb {x['frm']} -> {x['to']}: 1 - r per shell " + " ".join(f"{v:.4f}" for v in x["one_minus_r"]))
    for p, r in ev.items():
        print(f"   target-model U at {Path(p).name:16s}: {r['U']:.1f}  e(0.08/0.15/0.3/0.4) " + " ".join(f"{r[f'e_{kc:g}']:.4f}" for kc in (0.08, 0.15, 0.3, 0.4)))
if finals:
    best = min((a for a in finals), key=lambda a: res[a]["U_final"]); print(f"\nbest final U: arm {best} ({res[best]['U_final']:.1f})")
    for a in finals:
        res[a]["final_vs_best"] = corr(finals[a], finals[best]); res[a]["amp_vs_best"] = amp(finals[a], finals[best])
        print(f"  {a}: U_final {res[a]['U_final']:.1f}, wall {res[a]['wall_total_s']:.0f} s | r vs best " + " ".join(f"{c:.4f}" for c in res[a]["final_vs_best"]) + " | amp vs best " + " ".join(f"{c:.3f}" for c in res[a]["amp_vs_best"]))
json.dump(res, open(Path(__file__).resolve().parents[1] / "results" / "heft_map_ladder3.json", "w"), indent=1)
