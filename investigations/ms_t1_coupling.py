"""T1 as a coupling test: does the distance between the chain from s_A and the chain from s_B shrink?

`hs_scale_pt.py` chains T1A and T1B share their random stream (momenta and accept draws): a
SYNCHRONOUS COUPLING (Heng & Jacob 2019). Under a contracting (unimodal, well-conditioned) target
the two states converge; if the planted configuration were a separate mode they would stay apart.
T1B_indep is the same chain as T1B on an independent stream, so `|x_A - x_B_indep|` gives the level
two INDEPENDENT chains sit at -- the reference the coupled distance must be read against.

Inputs: the state snapshots `t1_snap/{T1A,T1B,T1B_indep}_HHMMSS.npz` (copied every time a chain
wrote its npz, i.e. every 10 iterations) in the FISHER[0] run dir. The iteration of a snapshot is
the last entry of its `mean_patch_its`.

Metrics, per iteration, for each pair:
  * per k-shell, `sum |x_1 - x_2|^2` over the shell's modes divided by the same sum for two
    independent PRIOR draws (1 = as far apart as unrelated prior draws; the posterior level for two
    independent chains is below 1 wherever the data constrain the modes);
  * in the planted patch, the 6 Mpc/h-smoothed field difference `|sm(x_1) - sm(x_2)|` divided by
    the planted difference `|sm(s_A) - sm(s_B)|` (1 at iteration 0 for the pair A, B).
And late-window running means from the chains' cumulative `mean_patch` history.

usage: JAX_PLATFORMS=cpu python ms_t1_coupling.py
"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.tracer.hs_marginal_noise import FISHER
from hs_plot_statplots_style import FIG, plt

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RJ = Path(__file__).resolve().parent.parent / "results"
RES, BOX = 128, 250.0
EDGES = [0.0251, 0.0578, 0.1327, 0.3049, 0.6, 1.6085]
N_BURN = 5          # PT_BURN used for T1A/T1B/T1B_indep: mean over it >= 5, n_mean = it - 4


def main():
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    SH = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    run = R / FISHER[0]
    z = np.load(run / "T1_patch.npz")
    inside = z["w"] > 0.5
    g6 = jnp.asarray(np.exp(-0.5 * (kmag * 6.0) ** 2))

    def sm(x):
        return np.asarray(jnp.fft.irfftn(x2s(jnp.asarray(x)) * g6, s=(RES,) * 3))[inside]

    d1 = np.asarray(s2x(draw(np.random.default_rng(501))))
    d2 = np.asarray(s2x(draw(np.random.default_rng(502))))
    ref = np.array([np.sum(np.abs(d1 - d2)[m] ** 2) for m in SH])
    # s_A and s_B differ only in the patch, so the per-shell PLANTED distance is the natural unit
    ref_pl = np.array([np.sum(np.abs(z["x_A"] - z["x_B"])[m] ** 2) for m in SH])
    pA, pB = sm(z["x_A"]), sm(z["x_B"])
    planted = np.linalg.norm(pA - pB)

    snaps = {}
    starts = {"T1A": z["x_A"], "T1B": z["x_B"], "T1B_indep": z["x_B"], "CA": z["x_A"]}
    if (run / "band_hmc_T1W.npz").exists():
        starts["CW"] = np.load(run / "band_hmc_T1W.npz")["x_last"]
    for t in ("T1A", "T1B", "T1B_indep", "CA", "CW"):
        for f in sorted(glob.glob(str(run / "t1_snap" / f"{t}_*.npz"))):
            if not re.fullmatch(rf"{t}_\d{{6}}\.npz", Path(f).name):
                continue           # T1B_* also matches T1B_indep_*
            s = np.load(f)
            # the state is x_last at the write iteration; n_mean = it - (N_BURN - 1) once averaging
            # has started (mean_patch_its would under-read the final write, which is not a
            # multiple of 5)
            n_m = int(s["n_mean"])
            it = n_m + N_BURN - 1 if n_m > 0 else 0
            snaps.setdefault(t, {})[it] = f
    for t in snaps:
        print(f"  {t}: snapshots at iterations {sorted(snaps[t])}")

    def pair(t1, t2):
        rows = []
        # unit: the distance between the two chains' STARTS (per shell and in the patch); for two
        # chains from the same start (B vs B_indep) the planted distance instead
        s1, s2 = starts[t1], starts[t2]
        same = np.array_equal(s1, s2)
        u_sh = ref_pl if same else np.array([np.sum(np.abs(s1 - s2)[m] ** 2) for m in SH])
        u_p = planted if same else np.linalg.norm(sm(s1) - sm(s2))
        for it in sorted(set(snaps.get(t1, {})) & set(snaps.get(t2, {}))):
            x1 = np.load(snaps[t1][it])["x_last"]
            x2 = np.load(snaps[t2][it])["x_last"]
            dd = [float(np.sum(np.abs(x1 - x2)[m] ** 2)) for m in SH]
            shell = [v / r for v, r in zip(dd, ref)]
            shell_pl = [v / r for v, r in zip(dd, u_sh)]
            p = float(np.linalg.norm(sm(x1) - sm(x2)) / u_p)
            rows.append(dict(it=it, shell=shell, shell_planted=shell_pl, patch=p))
            print(f"    {t1} vs {t2} it {it:3d}: per shell / prior draws "
                  + " ".join(f"{v:.1e}" for v in shell) + " | / start distance "
                  + " ".join(f"{v:.3f}" for v in shell_pl) + f" | patch(6 Mpc/h) / start {p:.3f}")
        return rows

    out = dict(edges=EDGES, planted_patch_norm=float(planted))
    # how far is a single POSTERIOR state from s_A and s_B, in units of the planted distance? If a
    # state of the chain started at the truth is itself ~1 planted distance from s_A, the planted
    # start lies inside the posterior's own spread in the patch and T1 cannot separate modes there.
    print("\n  single states, patch distance (6 Mpc/h) in units of |s_A - s_B|:")
    for t in snaps:
        rows = []
        for it in sorted(snaps[t]):
            sx = sm(np.load(snaps[t][it])["x_last"])
            rows.append(dict(it=it, to_A=float(np.linalg.norm(sx - pA) / planted),
                             to_B=float(np.linalg.norm(sx - pB) / planted)))
        out[f"state_dist_{t}"] = rows
        print(f"    {t}: " + "  ".join(f"it {r['it']}: {r['to_A']:.2f}/{r['to_B']:.2f}" for r in rows)
              + "   (to s_A / to s_B)")
    late = [sm(np.load(snaps["T1A"][it])["x_last"]) for it in sorted(snaps.get("T1A", {})) if it >= 30]
    if len(late) >= 3:
        L = np.stack(late)
        spread = float(np.sqrt(np.mean(np.sum((L - L.mean(0)) ** 2, axis=1))) / planted)
        out["posterior_patch_spread_over_planted"] = spread
        print(f"  chain A posterior spread in the patch (its >= 30, {len(late)} states): "
              f"{spread:.2f} planted distances")
    print(f"\n  shells {EDGES}; 1 = two independent prior draws")
    out["coupled_A_B"] = pair("T1A", "T1B")
    out["uncoupled_A_Bindep"] = pair("T1A", "T1B_indep")
    out["B_vs_Bindep"] = pair("T1B", "T1B_indep")
    out["coupled_CA_CW"] = pair("CA", "CW")

    # late-window means in the patch from the cumulative mean_patch history
    def window_mean(t, lo):
        f = snaps[t][max(snaps[t])]
        s = np.load(f)
        if "mean_patch_its" not in s.files:
            return None, None
        its, mp = s["mean_patch_its"], s["mean_patch"].astype(np.float64)
        n = its - (N_BURN - 1)
        i0 = int(np.searchsorted(its, lo))
        if i0 >= len(its) - 1:
            return None, None
        m = (n[-1] * mp[-1] - n[i0] * mp[i0]) / (n[-1] - n[i0])
        return m, (int(its[i0]), int(its[-1]))
    wins = {}
    for t in snaps:
        if t not in ("T1A", "T1B", "T1B_indep"):
            continue
        m, span = window_mean(t, 40)
        if m is not None:
            wins[t] = m
            c = dict(r_A=float(np.corrcoef(m, pA)[0, 1]), r_B=float(np.corrcoef(m, pB)[0, 1]),
                     dist_A=float(np.linalg.norm(m - pA) / planted),
                     dist_B=float(np.linalg.norm(m - pB) / planted), span=span)
            out[f"window_mean_{t}"] = c
            print(f"  {t} mean over its {span[0]}-{span[1]}: r(s_A) {c['r_A']:+.3f} r(s_B) "
                  f"{c['r_B']:+.3f}  |m - s_A| {c['dist_A']:.3f}  |m - s_B| {c['dist_B']:.3f} "
                  f"(units of the planted difference)")
    names = list(wins)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = float(np.corrcoef(wins[a], wins[b])[0, 1])
            out[f"window_corr_{a}_{b}"] = v
            print(f"  corr(window mean {a}, {b}) = {v:+.3f}")
    RJ.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RJ / "T1_coupling.json", "w"), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = ["#2a78d6", "#1baf7a", "#eb6834", "#8a4fd0", "#555555"]
    rows = out["coupled_A_B"]
    it = [r["it"] for r in rows]
    for j in range(len(EDGES) - 1):
        axs[0].plot(it, [r["shell_planted"][j] for r in rows], "-", color=cols[j], lw=1.6,
                    label=f"k {EDGES[j]:.2f}-{EDGES[j+1]:.2f}")
    axs[0].axhline(1.0, color="0.6", lw=0.8, ls=":")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("iteration")
    axs[0].set_ylabel(r"coupled $\sum_{\rm shell}|x_A-x_B|^2$ / at start")
    axs[0].legend(frameon=False, fontsize=8, title="A vs B, shared stream", title_fontsize=8)
    for key, ls, lab in (("coupled_A_B", "-", "A vs B, shared stream"),
                         ("uncoupled_A_Bindep", "--", "A vs B, independent streams")):
        rr = out[key]
        if rr:
            axs[1].plot([r["it"] for r in rr], [r["patch"] for r in rr], ls, color="k", lw=1.8,
                        label=lab)
    axs[1].axhline(1.0, color="0.6", lw=0.8, ls=":")
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel("patch distance / planted distance")
    axs[1].legend(frameon=False, fontsize=8)
    fig.suptitle("T1: chains from the truth (A) and the displaced-peak start (B); "
                 "patch smoothed at 6 Mpc/h", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "ms_t1_coupling.png", dpi=140)
    print(f"  wrote {FIG / 'ms_t1_coupling.png'}, {RJ / 'T1_coupling.json'}")


if __name__ == "__main__":
    main()
