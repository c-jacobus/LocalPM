"""Coupled-distance convergence analysis for `ms_msl_hmc.py` (MULTISCALE_RESULTS.md sec 7).

For each Wiener-start chain X and the truth-start (stationary) chain Y that shares its random stream,
per shell s and iteration t:

    D_s(t) = sum_{k in s} wH |X_t - Y_t|^2  /  sum_{k in s} wH * 4 var_post(k)

i.e. the squared coupled distance in units of the squared distance between two INDEPENDENT posterior
draws (`4 var_post` per complex mode: `2 var_post` per real component). Since Y is stationary, `D_s(t)` bounds
`W2(law X_t, posterior)^2 / (4 var_post)` from above; `D = 1` is two independent draws. `var_post(k)`: the analytic posterior variance
on T2; on the collapse model `1/(1 + F(k))` from the Fisher mass (the linear-response estimate,
labelled as such). `t_s(theta)` = first iteration after which `D_s` stays below `theta`.

Also: the exact-target potential `U_exact` against Y's stationary band, and (T2) the analytic z^2.

usage: python ms_msl_analysis.py MODE OUT_TAG Y_TAG X_TAG[:label] [X_TAG[:label] ...]
       python ms_msl_analysis.py peaks OUT_TAG TAG[:label] ...      (collapse; the first TAG must
           be the truth-start chain, whose record 0 IS the truth)

`peaks`: 8 Mpc/h Gaussian-smoothed initial-field peak height nu_8 = delta_8 / sigma_8 per record
(sigma_8 from independent prior draws, never from the chain) -- the sec 61.5 statistic -- with the
truth's value at the chain's highest peak, and the fraction of cells above nu_8 = 3.
"""
import json
import sys
from pathlib import Path

import numpy as onp

pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
RES, BOX = 128, 250.0
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTS = RUNS / "ms_msl_hmc"
OUTJ = Path(__file__).resolve().parents[2] / "results"
FIG = Path(__file__).resolve().parents[2] / "results"
SHELLS = onp.array([0.0251, 0.0578, 0.0934, 0.1327, 0.18, 0.25, 0.3049, 0.45, 0.7014, 1.6085])
THETAS = (0.5, 0.1, 0.01)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # validated categorical slots 1-4 (light)


def kgrid():
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    return kmag, onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))


def post_var(mode, kmag):
    if mode == "t2":
        from hyppm.inference import ms_msl_hmc as MH
        from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
        wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
        P = MH.build_t2(0, kmag, wH)
        return 1.0 / (1.0 + onp.asarray(P["F"]))
    from hyppm.tracer.hs_marginal_noise import FISHER
    sh = json.load(open(RUNS / FISHER[0] / "fisher_narrow.json"))["shells"]
    F = onp.zeros(kmag.shape)
    for r in sh:
        F[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    return 1.0 / (1.0 + F)


def load(tag):
    h = json.load(open(OUTJ / f"msl_hmc_{tag}.json"))
    n = len(h["hist"])                               # records: initial state + completed iterations
    st = onp.load(OUTS / f"{tag}_states.npy", mmap_mode="r")
    return h, st, n


def first_below(d, theta):
    """first index after which d stays below theta (None if it never does)."""
    above = onp.nonzero(d >= theta)[0]
    if len(above) == 0:
        return 0
    i = above[-1] + 1
    return int(i) if i < len(d) else None


def main():
    mode, out_tag, ytag = sys.argv[1], sys.argv[2], sys.argv[3]
    xs = [(a.split(":")[0], a.split(":")[1] if ":" in a else a.split(":")[0]) for a in sys.argv[4:]]
    kmag, wH = kgrid()
    vp = post_var(mode, kmag)
    masks = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(SHELLS[:-1], SHELLS[1:])]
    den = [float(onp.sum(wH[m] * 4.0 * vp[m])) for m in masks]
    hy, sty, ny = load(ytag)
    uy = onp.array([r["U_exact"] for r in hy["hist"]])
    burn = min(20, ny // 3)
    u_band = (float(onp.mean(uy[burn:])), float(onp.std(uy[burn:])))
    res = dict(mode=mode, Y=ytag, shells=SHELLS.tolist(), thetas=THETAS, U_Y_band=u_band,
               post_var_source="analytic" if mode == "t2" else "1/(1+F), Fisher mass (linear)",
               chains={})
    for tag, label in xs:
        h, st, n = load(tag)
        nn = min(n, ny)
        D = onp.zeros((nn, len(masks)))
        for t in range(nn):
            dx = onp.asarray(st[t], dtype=onp.complex128) - onp.asarray(sty[t], dtype=onp.complex128)
            a2 = wH * onp.abs(dx) ** 2
            D[t] = [float(onp.sum(a2[m])) / d for m, d in zip(masks, den)]
        hist = h["hist"]
        w0 = [r["w"][0] for r in hist[:nn]]
        sw = next((i for i, v in enumerate(w0) if v == 1.0), None)   # record index of the switch
        ux = onp.array([r["U_exact"] for r in hist[:nn]])
        # first entry into Y's 3-sigma U band (Y itself leaves a 2-sigma band 5% of the time, so a
        # "stays inside" criterion fails even for a chain that has coalesced with Y)
        inband = onp.abs(ux - u_band[0]) < 3 * u_band[1]
        t_u = int(onp.argmax(inband)) if inband.any() else None
        acc = [r["acc"] for r in hist[1:nn]]
        acc_y = [r["acc"] for r in hy["hist"][1:nn]]
        # a coupled pair that disagrees on accept/reject decouples for that step (the accepted chain
        # takes a fresh trajectory end, the rejected one stays): count them, before/after the switch
        dis = [i for i, (a1, a2) in enumerate(zip(acc, acc_y)) if a1 != a2]
        c = dict(label=label, n_records=nn, switch_record=sw, acc_rate=float(onp.mean(acc)) if acc else None,
                 D=D.tolist(), D_rel=(D / D[0]).tolist(), U_exact=ux.tolist(), t_U_in_band=t_u,
                 accept_disagreements=dis,
                 t_theta={str(th): [first_below(D[:, j], th) for j in range(len(masks))]
                          for th in THETAS})
        if "z2" in hist[0]:
            c["z2"] = [r["z2"] for r in hist[:nn]]
        res["chains"][tag] = c
        print(f"  [{label}] records {nn}, switch at record {sw}, acceptance {c['acc_rate']:.2f}, "
              f"U_exact first inside Y's 3-sigma band at record {t_u}; accept disagreements with Y "
              f"at iterations {dis[:12]}{' ...' if len(dis) > 12 else ''} ({len(dis)})", flush=True)
        for th in THETAS:
            print(f"      first record after which D_s < {th}: "
                  + " ".join(f"{v if v is not None else '-':>4}" for v in c["t_theta"][str(th)]),
                  flush=True)
        for t in sorted({0, 10, 25, 50, 75, 100, 125, 150, nn - 1}):
            if t < nn:
                print(f"      D_s(record {t:3d}) = " + " ".join(f"{v:9.2e}" for v in D[t]), flush=True)
    print("  shells: " + " ".join(f"{lo:.3f}-{hi:.3f}" for lo, hi in zip(SHELLS[:-1], SHELLS[1:])))
    window_means(res, xs, sty, ny, kmag, wH, masks, mode)
    json.dump(res, open(OUTJ / f"msl_convergence_{out_tag}.json", "w"))
    plot(res, out_tag)


def window_means(res, xs, sty, ny, kmag, wH, masks, mode):
    """Plan sec 8.3 on the POST-SWITCH window common to all arms: each arm's window mean m_X, and
    Y's over the same records. Per shell (aggregated before ratioing): r and A of m_X against the
    truth, sqrt(rA) (the ceiling estimate) and |r - A| (G5), and the mean-to-mean distance
    |m_X - m_Y|^2 / |m_Y|^2 -- how far the arm's posterior-mean estimate is from the stationary
    chain's over identical records."""
    from hyppm.inference import ms_msl_hmc as MH
    P = (MH.build_t2 if mode == "t2" else None)
    w0 = max([c["switch_record"] or 0 for c in res["chains"].values()] + [0]) + 5
    n_end = min([c["n_records"] for c in res["chains"].values()] + [ny])
    if n_end - w0 < 10:
        print(f"  window means: common post-switch window too short ({w0}..{n_end})", flush=True)
        return
    xt = onp.asarray(onp.load(OUTS / f"{res['Y']}_states.npy", mmap_mode="r")[0])  # Y starts AT the truth
    def wmean(st):
        m = onp.zeros(kmag.shape, complex)
        for t in range(w0, n_end):
            m += onp.asarray(st[t], dtype=onp.complex128)
        return m / (n_end - w0)
    mY = wmean(sty)
    def stats(m):
        out = []
        for msk in masks:
            a, b = m[msk], xt[msk]
            ww = wH[msk]
            xm = float(onp.sum(ww * (a * onp.conj(b)).real))
            pa, pb = float(onp.sum(ww * onp.abs(a) ** 2)), float(onp.sum(ww * onp.abs(b) ** 2))
            r, A = xm / onp.sqrt(pa * pb), onp.sqrt(pa / pb)
            out.append((r, A))
        return out
    res["window"] = dict(records=[w0, n_end], Y=[dict(r=r, A=A) for r, A in stats(mY)])
    print(f"  window means over records {w0}..{n_end - 1} (common post-switch window):", flush=True)
    for name, st in [("Y (truth start)", sty)] + [(lab, onp.load(OUTS / f"{tag}_states.npy", mmap_mode="r"))
                                                 for tag, lab in xs]:
        m = mY if st is sty else wmean(st)
        ss = stats(m)
        dmm = [float(onp.sum(wH[k] * onp.abs(m[k] - mY[k]) ** 2) / onp.sum(wH[k] * onp.abs(mY[k]) ** 2))
               for k in masks]
        print(f"    {name:26s} sqrt(rA) " + " ".join(f"{onp.sqrt(max(r * A, 0)):.3f}" for r, A in ss)
              + "  |r-A| " + " ".join(f"{abs(r - A):.2f}" for r, A in ss)
              + "  |m-m_Y|^2/|m_Y|^2 " + " ".join(f"{v:.1e}" for v in dmm), flush=True)
        if st is not sty:
            tag = [t for t, lab in xs if lab == name][0]
            res["chains"][tag]["window"] = dict(r=[r for r, A in ss], A=[A for r, A in ss], d_mean=dmm)


def plot(res, out_tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 9,
                         "xtick.direction": "in", "ytick.direction": "in"})
    sh = res["shells"]
    ns = len(sh) - 1
    fig, axs = plt.subplots(2, 5, figsize=(13.5, 5.4), sharex=True)
    axs = axs.ravel()
    chains = list(res["chains"].values())
    for j in range(ns):
        ax = axs[j]
        for i, c in enumerate(chains):
            D = onp.asarray(c["D"])[:, j]
            ax.plot(onp.arange(len(D)), onp.maximum(D, 1e-8), color=COLORS[i], lw=1.4, label=c["label"])
            if c["switch_record"] is not None:
                ax.axvline(c["switch_record"], color=COLORS[i], lw=0.8, ls=":")
        ax.axhline(1.0, color="0.55", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"$k$ {sh[j]:.3f}-{sh[j+1]:.3f}", fontsize=9)
        ax.grid(True, which="major", color="0.9", lw=0.5)
        if j % 5 == 0:
            ax.set_ylabel(r"$|X_t-Y_t|^2\,/\,4\sigma^2_{\rm post}$")
    ax = axs[ns]
    uy0, uys = res["U_Y_band"]
    for i, c in enumerate(chains):
        u = onp.asarray(c["U_exact"])
        ax.plot(onp.arange(len(u)), (u - uy0) / uys, color=COLORS[i], lw=1.4, label=c["label"])
    ax.axhspan(-2, 2, color="0.9")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(r"$(U_{\rm exact}-\langle U_Y\rangle)/\sigma_{U_Y}$", fontsize=9)
    for a in axs[5:]:
        a.set_xlabel("iteration")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle(f"Coupled distance to the stationary truth-start chain ({res['mode']}): "
                 "dotted = end of the multiscale warm-up; gray line = two independent posterior draws",
                 fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"ms_msl_convergence_{out_tag}.png", dpi=150)
    print(f"  wrote {FIG / f'ms_msl_convergence_{out_tag}.png'}", flush=True)


def peaks(out_tag, specs, stride=2):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_prior import build_whitening_heft
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s2x, x2s, _lp, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kmag, _ = kgrid()
    g8 = jnp.asarray(onp.exp(-0.5 * (kmag * 8.0) ** 2))

    def f8(x):
        return onp.asarray(jnp.fft.irfftn(x2s(jnp.asarray(x, dtype=jnp.complex128)).at[0, 0, 0].set(0.0)
                                          * g8, s=(RES,) * 3))
    sig = float(onp.sqrt(onp.mean([f8(s2x(draw(onp.random.default_rng(900 + i)))).var() for i in range(6)])))
    tags = [(a.split(":")[0], a.split(":")[1] if ":" in a else a) for a in specs]
    ft = f8(onp.load(OUTS / f"{tags[0][0]}_states.npy", mmap_mode="r")[0])
    out = dict(sigma_8=sig, truth=dict(max_nu=float(ft.max() / sig), frac3=float(onp.mean(ft > 3 * sig))),
               chains={})
    print(f"  sigma_8 = {sig:.4f}; truth max nu_8 {ft.max()/sig:.2f}, frac > 3: {onp.mean(ft > 3*sig):.2e}")
    for tag, label in tags:
        n = len(json.load(open(OUTJ / f"msl_hmc_{tag}.json"))["hist"])
        st = onp.load(OUTS / f"{tag}_states.npy", mmap_mode="r")
        recs = sorted(set(list(range(0, n, stride)) + [n - 1]))
        rows = []
        for r in recs:
            f = f8(st[r])
            c = onp.unravel_index(onp.argmax(f), f.shape)
            rows.append(dict(rec=r, max_nu=float(f.max() / sig), truth_there=float(ft[c] / sig),
                             where=[int(v) for v in c], frac3=float(onp.mean(f > 3 * sig)),
                             rms_over_truth=float(f.std() / ft.std())))
        out["chains"][tag] = dict(label=label, rows=rows)
        pick = [rw for rw in rows if rw["rec"] in (0, 24, 50, 100) or rw is rows[-1]]
        print(f"  [{label}] " + " | ".join(f"rec {rw['rec']}: max {rw['max_nu']:.2f} at {tuple(rw['where'])} "
                                           f"(truth {rw['truth_there']:.2f}) frac3 {rw['frac3']:.1e}"
                                           for rw in pick), flush=True)
    json.dump(out, open(OUTJ / f"msl_peaks_{out_tag}.json", "w"))
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 9,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (tag, label) in enumerate(tags):
        rows = out["chains"][tag]["rows"]
        col = ("0.25" if i == 0 else COLORS[0] if label.startswith("exact") else
               COLORS[1] if "multiscale, 50" in label else COLORS[2])     # colour = arm, dash = stream
        ls = "--" if "stream" in label else "-"      # stream 1000 solid, other streams dashed
        axs[0].plot([r["rec"] for r in rows], [r["max_nu"] for r in rows], color=col, lw=1.4, ls=ls, label=label)
        axs[1].plot([r["rec"] for r in rows], [r["frac3"] for r in rows], color=col, lw=1.4, ls=ls, label=label)
    axs[0].axhline(out["truth"]["max_nu"], color="0.6", lw=0.8, ls=":")
    axs[1].axhline(out["truth"]["frac3"], color="0.6", lw=0.8, ls=":")
    axs[0].set_ylabel(r"max $\nu_8$ in the box")
    axs[1].set_ylabel(r"fraction of cells with $\nu_8 > 3$")
    axs[1].set_yscale("log")
    for a in axs:
        a.set_xlabel("iteration")
        a.grid(True, color="0.9", lw=0.5)
    axs[0].legend(fontsize=7.5, frameon=False, loc="center right")
    fig.suptitle("Initial-field peaks along each chain (8 Mpc/h); dotted = the truth", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"ms_msl_peaks_{out_tag}.png", dpi=150)
    print(f"  wrote {FIG / f'ms_msl_peaks_{out_tag}.png'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "peaks":
        peaks(sys.argv[2], sys.argv[3:])
    else:
        main()
