"""MULTISCALE_RESULTS.md T1 analysis: do the chains from s_A and from the planted s_B agree?

The unimodality test (plan §8.2): if the posterior is unimodal in the patch direction, the running
means of the chain started at the truth s_A and of the chain started at the displaced-peak start s_B
converge to the same patch field; if not, each stays near its start. Measured in the planted patch
at several smoothings (the displacement is 5.9 Mpc/h), from the saved full-field running means:
  corr(mean_A, s_A), corr(mean_A, s_B), corr(mean_B, s_A), corr(mean_B, s_B), corr(mean_A, mean_B)
and the same for the local-ladder PT's cold rung (started at s_B). Plus the per-iteration traces
`r(A) - r(B)` of single states, from the chains' JSON.

usage: python ms_t1_analysis.py
"""
import json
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


def main():
    s2x, x2s, _, _ = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    run = R / FISHER[0]
    z = np.load(run / "T1_patch.npz")
    inside = z["w"] > 0.5
    fields = {"s_A": z["x_A"], "s_B": z["x_B"]}
    for tag, f in (("chain A (plain HMC)", "scale_pt_T1A.npz"), ("chain B (plain HMC)", "scale_pt_T1B.npz"),
                   ("local PT from s_B, cold rung", "local_pt_T1B_local.npz")):
        if (run / f).exists():
            d = np.load(run / f)
            fields[tag] = d["mean"]
            print(f"  {tag}: running mean over {int(d['n_mean'])} samples")
    out = {}
    for sm in (0.0, 3.0, 6.0, 10.0):
        g = jnp.asarray(np.exp(-0.5 * (kmag * sm) ** 2))
        pat = {k: np.asarray(jnp.fft.irfftn(x2s(jnp.asarray(v)) * g, s=(RES,) * 3))[inside]
               for k, v in fields.items()}
        names = list(pat)
        C = {f"{a} | {b}": float(np.corrcoef(pat[a], pat[b])[0, 1])
             for i, a in enumerate(names) for b in names[i + 1:]}
        out[f"smooth_{sm:g}"] = C
        print(f"\n  patch smoothed at {sm:g} Mpc/h:")
        for k, v in C.items():
            print(f"    corr({k}) = {v:+.3f}")
    json.dump(out, open(RJ / "T1_analysis.json", "w"), indent=1)

    # traces
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = {"T1A": "#2a78d6", "T1B": "#eb6834"}
    for tag in ("T1A", "T1B"):
        p = RJ / f"scale_pt_{tag}.json"
        if not p.exists():
            continue
        h = json.load(open(p))["hist"]
        it = [r["it"] for r in h]
        axs[0].plot(it, [r["patch_r_A"] - r["patch_r_B"] for r in h], "-", color=cols[tag], lw=1.2,
                    label=f"{tag[-1]}: single state")
        mm = [(r["it"], r["mean_patch_r_A"] - r["mean_patch_r_B"]) for r in h if "mean_patch_r_A" in r]
        if mm:
            axs[0].plot(*zip(*mm), "-", color=cols[tag], lw=2.6, label=f"{tag[-1]}: running mean")
        axs[1].plot(it, [r["U"] for r in h], color=cols[tag], lw=1.5, label=f"chain {tag[-1]}")
    p = RJ / "local_pt_T1B_local.json"
    if p.exists():
        h = json.load(open(p))["hist"]
        axs[0].plot([r["sweep"] for r in h], [r["patch_r_A"][0] - r["patch_r_B"][0] for r in h],
                    ":", color="#1baf7a", lw=1.8, label="local PT (from B), cold rung")
    axs[0].axhline(0.0, color="0.6", lw=0.8, ls="--")
    axs[0].set_xlabel("iteration / sweep")
    axs[0].set_ylabel(r"$r(\cdot, s_A) - r(\cdot, s_B)$ in the patch (6 Mpc/h)")
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel(r"$U$")
    axs[0].legend(frameon=False, fontsize=8)
    axs[1].legend(frameon=False, fontsize=8)
    fig.suptitle("T1: chains from the truth (A) and from the displaced-peak start (B)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "ms_t1_traces.png", dpi=140)
    print(f"\n  wrote {FIG / 'ms_t1_traces.png'}, {RJ / 'T1_analysis.json'}")


if __name__ == "__main__":
    main()
