"""Mixing of the windowed HMC chains, band by band and region by region -- the diagnostic behind
"the very large scale modes on the unobserved side do not move very much".

For each run: the saved accepted states (sampling phase, every `STRIDE`-th) are band-passed on
the whole box (k-bands = the run's own Fisher shells), restricted to the observed / unobserved
region along the window axis, and the correlation coefficient between states `lag` iterations
apart is averaged over pairs. A band whose lag-correlation decays to ~0 has mixed; a band that
stays near 1 is either frozen or pinned (a narrow posterior around a nonzero mean gives a high
state-to-state correlation too -- the per-region Fisher in `history.json` says which).
Also printed: the correlation of the first and last states with the truth and with the start,
per band and region, and the per-band posterior std / prior std in each region (from the same
states).

Usage: python3 heft_hmc_window_mixing.py <run_dir> [<run_dir> ...]   (labels = run dir names)
       -> results/heft_hmc_window_mixing_res<RES>_L<BOX>.png + a printed table
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

os.environ.setdefault("JAX_PLATFORMS", "cpu")
RUNS = [Path(a) for a in sys.argv[1:]] or [Path("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_phases_win128")]
OUTDIR = Path(__file__).resolve().parent.parent / "results"
STRIDE = 4
LAGS = (4, 8, 20, 40, 80, 160)
COLORS = ["#eb6834", "#1b529a", "#1baf7a", "#8e44ad", "#c2185b", "#00838f"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.labelsize": 12, "legend.fontsize": 9, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "axes.linewidth": 1.1, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def kgrid(res, box):
    kf = 2 * onp.pi / box
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def corr(x, y):
    return float((x * y).mean() / onp.sqrt((x * x).mean() * (y * y).mean()))


def analyse(run):
    meta = json.loads((run / "meta.json").read_text())
    hist = json.loads((run / "history.json").read_text())
    res, box = meta["res"], meta["boxsize"]
    win = meta["window"]
    axis, x_edge = win["axis"], win["x_edge"]
    n_edge = int(round(x_edge / box * res))
    cube = win.get("kind") == "cube"
    if cube:
        # signed Chebyshev distance from the footprint cube's faces, as heft_hmc_open.py defines it
        O, NC, BUF = win["origin"], win["nc"], win["buf"]
        i = onp.arange(res)
        inside = (i >= O) & (i < O + NC)
        depth = onp.where(inside, onp.minimum(i - O, O + NC - 1 - i), 0)
        out1 = onp.where(inside, 0, onp.minimum((O - i) % res, (i - (O + NC - 1)) % res))
        D = onp.meshgrid(depth, depth, depth, indexing="ij"); Oo = onp.meshgrid(out1, out1, out1, indexing="ij")
        dout = onp.maximum(onp.maximum(Oo[0], Oo[1]), Oo[2])
        din = onp.minimum(onp.minimum(D[0], D[1]), D[2])
        dist = onp.where(dout > 0, dout, -(din + 1))
        regions = {"obs": dist < 0, "un": dist > 0, "un_near": (dist > 0) & (dist <= BUF),
                   "un_far": dist > 2 * BUF}
    kmag = kgrid(res, box)
    k_edges = onp.asarray(hist["k_edges"])
    bands = list(zip(k_edges[:-1], k_edges[1:]))
    n_warm = hist["n_warm"]
    files = sorted((run / "samples").glob("dL3d_*.npy"))
    sel = [f for f in files if int(f.stem.split("_")[1]) >= n_warm][::STRIDE]
    its = [int(f.stem.split("_")[1]) for f in sel]
    step = onp.median(onp.diff(its)) if len(its) > 1 else STRIDE
    dL_t = onp.load(run / "dL_true.npy").astype(onp.float64)
    # the start state, from s_start (whitened) if present
    try:
        from hyppm.inference import heft_common as hc
        from hyppm.inference.heft_prior import build_p_lin_grid
        p_lin, _, _ = build_p_lin_grid(res, box, hc.QUIJOTE_COSMO_KWARGS)
        dx = box / res
        sv = onp.where(kmag > 0, onp.sqrt(onp.where(kmag > 0, onp.asarray(p_lin), 1.0) / dx ** 3), 0.0)
        dL_s = onp.fft.irfftn(onp.fft.rfftn(onp.load(run / "s_start.npy")) * sv, s=(res,) * 3)
    except Exception:
        dL_s = None

    def band(a, lo, hi):
        ah = onp.fft.rfftn(a)
        return onp.fft.irfftn(onp.where((kmag >= lo) & (kmag < hi), ah, 0.0), s=(res,) * 3)

    def region(a, which):
        if cube:
            return a[regions[which]]
        a = onp.moveaxis(a, axis, 0)
        return a[:n_edge] if which == "obs" else a[n_edge:]

    which_list = ("un_far", "un_near", "un", "obs") if cube else ("un", "obs")

    fields = {b: [band(onp.load(f).astype(onp.float64), *b) for f in sel] for b in bands}
    tb = {b: band(dL_t, *b) for b in bands}
    sb = {b: band(dL_s, *b) for b in bands} if dL_s is not None else None
    out = {"res": res, "box": box, "bands": bands, "its": its, "step": step, "lag": {}, "table": {},
           "F": {k: v for k, v in hist["mass_shells"].items()}, "x_edge": x_edge}
    out["which"] = list(which_list)
    for which in which_list:
        for b in bands:
            F = [region(f, which) for f in fields[b]]
            lc = {}
            for lag in LAGS:
                nl = int(round(lag / step))
                if nl < 1 or nl >= len(F):
                    continue
                lc[lag] = onp.mean([corr(F[i], F[i + nl]) for i in range(len(F) - nl)])
            out["lag"][(which, b)] = lc
            prior_std = float(region(tb[b], which).std())
            std_post = float(onp.std(onp.stack(F), axis=0).mean())
            out["table"][(which, b)] = dict(
                first_last=corr(F[0], F[-1]), last_truth=corr(region(tb[b], which), F[-1]),
                start_last=(corr(region(sb[b], which), F[-1]) if sb is not None else onp.nan),
                mean_truth=corr(region(tb[b], which), onp.mean(F, axis=0)),
                std_ratio=std_post / prior_std, n=len(F))
    return out


def main():
    results = [(run.name.replace("hmc_phases_", ""), analyse(run)) for run in RUNS]
    for name, r in results:
        print(f"=== {name}: {r['table'][('un', r['bands'][0])]['n']} states, every ~{r['step']:.0f} its; "
              f"x_edge={r['x_edge']:.1f}")
        Fk = r["F"]
        for which in r.get("which", ("un", "obs")):
            print(f"  --- {which} region")
            for j, b in enumerate(r["bands"]):
                lc = r["lag"][(which, b)]
                t = r["table"][(which, b)]
                fis = ""
                for key in ("F_obs", "F_un", "F_un_near", "F_un_far"):
                    if key in Fk:
                        fis += f" {key}={Fk[key][j]:9.3g}"
                print(f"   k=[{b[0]:.3f},{b[1]:.3f}) lag-corr "
                      + " ".join(f"{lag}:{v:.2f}" for lag, v in lc.items())
                      + f" | first-last {t['first_last']:.2f} start-last {t['start_last']:.2f} "
                      f"last-truth {t['last_truth']:.2f} mean-truth {t['mean_truth']:.2f} "
                      f"std/prior {t['std_ratio']:.2f} |{fis}")
    # figure: lag-correlation curves for the unobserved region, one panel per band, one line per run
    bands = results[0][1]["bands"]
    nb = len(bands)
    fig, axes = plt.subplots(1, nb, figsize=(3.1 * nb, 3.3), dpi=170)
    for j, (ax, b) in enumerate(zip(axes, bands)):
        for c, (name, r) in enumerate(results):
            bj = r["bands"][j] if j < len(r["bands"]) else None   # runs may have different shells
            if bj is None:
                continue
            lc = r["lag"][("un_far", bj)] if ("un_far", bj) in r["lag"] else r["lag"][("un", bj)]
            ax.plot(list(lc.keys()), list(lc.values()), "o-", color=COLORS[c % len(COLORS)], lw=1.6,
                    ms=4, label=name)
            lco = r["lag"][("obs", bj)]
            ax.plot(list(lco.keys()), list(lco.values()), "s:", color=COLORS[c % len(COLORS)], lw=1.0,
                    ms=3, alpha=0.6)
        ax.set_xscale("log"); ax.set_ylim(-0.1, 1.05); ax.axhline(0, color="k", lw=0.6, alpha=0.4)
        ax.set_title(f"$k\\in[{b[0]:.3f},{b[1]:.3f})$" + (" (first run's shells)" if len(results) > 1 and any(r["bands"] != bands for _, r in results) else ""), fontsize=9.5)
        ax.set_xlabel("lag  [iterations]")
        if j == 0:
            ax.set_ylabel("state-to-state correlation")
    handles = [Line2D([0], [0], color=COLORS[c % len(COLORS)], lw=1.6, marker="o", ms=4, label=name)
               for c, (name, _) in enumerate(results)]
    handles += [Line2D([0], [0], color="0.4", lw=1.0, ls=":", marker="s", ms=3, label="observed region"),
                Line2D([0], [0], color="0.4", lw=1.6, marker="o", ms=4, label="unobserved region")]
    axes[0].legend(handles=handles, frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("Mixing of the windowed HMC chains: correlation between states a given number of "
                 "iterations apart, per k-band (whole-box band-pass, restricted to each region)",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    res, box = results[0][1]["res"], results[0][1]["box"]
    out = OUTDIR / f"heft_hmc_window_mixing_res{res}_L{box:.0f}{os.environ.get('MIX_TAG', '')}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
