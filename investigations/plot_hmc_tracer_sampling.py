"""REALISTIC_HALO_MODEL.md 7.12 -- the joint (phases, tracer coefficients) HMC on a self-consistent mock: the posterior
of the tracer parameters, and an animation of the phase convergence with the parameters as sliders (CPU).

Reads the run's `hmc/hmc_state.json` (per-trajectory theta, acceptance, the realisation's r / A in the observed region)
and the six-panel frames it wrote every trajectory (`ms_msl_movie_TAG/frames.npz` + `pending_*`). Parameters are shown
in their physical form: per mass hat the total weight (central + satellite) and the satellite fraction, and the O_1
coefficient. Truth (the mock's c0): weight 1, satellite fraction 0.30, O_1 0. Prior: the run's (LA_TP_* defaults).

    python plot_hmc_tracer_sampling.py TAG          -> results/hmc_tracer_posterior_TAG.png,
                                                       /pscratch/sd/c/cjacobus/hyppm_movies/hmc_tracer_sampling_TAG.mp4
FORMAT knobs are the constants below.
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES = Path(__file__).resolve().parents[1] / "results"
MOV = Path("/pscratch/sd/c/cjacobus/hyppm_movies")
# ---- FORMAT
NB = 3
HAT_LABELS = ["low-mass hat", "mid-mass hat", "high-mass hat"]
TRUTH = dict(amp=[1.0] * NB, fsat=[0.30] * NB, mat=0.0)
PRIOR = dict(amp_mu=[1.0] * NB, amp_sd=float(os.environ.get("LA_TP_AMP", 0.7)),
             fsat_lo=float(os.environ.get("LA_TP_FSAT_LO", 0.10)), fsat_hi=float(os.environ.get("LA_TP_FSAT_HI", 0.60)),
             fsat_sd=float(os.environ.get("LA_TP_FSAT", 1.0)), mat_sd=float(os.environ.get("LA_TP_MAT", 0.3)))
C_DATA, C_TRUTH, C_PRIOR = "#2a78d6", "#eb6834", "#c3c2b7"
FPS = 6
BURN_AFTER_RELEASE = int(os.environ.get("HT_BURN", 10))
sig = lambda v: 1.0 / (1.0 + onp.exp(-v))
PS = None
MODE = {"hod": False, "tp": None}
HOD_KEYS = [("a1", 0), ("a2", 0), ("flo", 0), ("fhi", 0), ("mat", 0)]
HOD_LABELS = {"a1": "occupation slope over mass (vs reference)", "a2": "occupation curvature over mass",
              "flo": "satellite fraction, lowest-mass level", "fhi": "satellite fraction, highest-mass level",
              "mat": "O_1 (matter) coefficient"}
HOD_RANGES = {"a1": (-2.0, 2.0), "a2": (-2.0, 2.0), "flo": (0.0, 1.0), "fhi": (0.0, 1.0), "mat": (-0.2, 0.8)}


def hod_phys(th, tp):
    """(a1, a2, f at the lowest / highest level, O_1 coefficient) from the run's hod theta."""
    a1, a2, b0, be, lm = (float(v) for v in th)
    R, gch, Nt = onp.asarray(tp["R"]), onp.asarray(tp["gch"]), float(tp["Ntot"])
    nb = int(tp["nb"])
    x = onp.linspace(-1, 1, nb)
    u = onp.concatenate([R[:nb] * onp.exp(a1 * x + a2 * x ** 2), [R[-1] * onp.exp(lm)]])
    W = u / u.sum()
    return dict(a1=a1, a2=a2, flo=float(sig(b0 - onp.exp(be))), fhi=float(sig(b0 + onp.exp(be))),
                mat=float(Nt * W[-1] / gch[-1]))


def keys_all():
    return HOD_KEYS if MODE["hod"] else [("amp", j) for j in range(NB)] + [("fsat", j) for j in range(NB)] + [("mat", 0)]


def truth_of(k):
    if MODE["hod"]:
        return TRUTH[k[0]]
    return TRUTH[k[0]][k[1]] if k[0] != "mat" else TRUTH["mat"]


def label_of(k):
    if MODE["hod"]:
        return HOD_LABELS[k[0]]
    return (f"{HAT_LABELS[k[1]]}: weight (cen + sat)" if k[0] == "amp" else
            f"{HAT_LABELS[k[1]]}: satellite fraction" if k[0] == "fsat" else "O_1 (matter) coefficient")


def physical(theta):
    th = onp.asarray(theta, float)
    return dict(amp=onp.exp(th[:NB]), fsat=sig(th[NB:2 * NB]), mat=th[2 * NB])


def load(tag):
    hd = RUNS / f"lightcone_map_sharded_{tag}" / "hmc"
    S = json.load(open(hd / "hmc_state.json"))
    hist = [h for h in S["hist"] if "theta" in h]
    if S.get("theta_released") is None and len(hist) > 1 and not onp.allclose(hist[0]["theta"], hist[1]["theta"]):
        S["theta_released"] = int(hist[0]["t"])          # a run that sampled theta from the start (pre-7.11)
    md = RUNS / f"ms_msl_movie_{tag}"
    frames = {}
    if (md / "frames.npz").exists():
        z = onp.load(md / "frames.npz")
        meta = json.load(open(md / "meta.json"))["meta"]
        for i, m in enumerate(meta):
            frames[int(m["it"])] = {k: z[f"six_{k}{i}"] for k in ("ic", "gsm", "tsm") if f"six_{k}{i}" in z.files}
        truth_ic = z["six_truth_ic"]
    else:
        truth_ic = None
    for f in sorted(md.glob("pending_*.json")):
        m = json.loads(f.read_text())
        zp = onp.load(str(f)[:-5] + ".npz")
        frames[int(m["it"])] = {k: zp[k] for k in ("ic", "gsm", "tsm") if k in zp.files}
    return S, hist, frames, truth_ic


def prior_pdf(kind, j, x):
    if kind == "amp":                       # a = log(amp) ~ N(log mu, sd): lognormal in amp
        mu, sd = onp.log(PRIOR["amp_mu"][j]), PRIOR["amp_sd"]
        return onp.exp(-0.5 * ((onp.log(x) - mu) / sd) ** 2) / (x * sd * onp.sqrt(2 * onp.pi))
    if kind == "fsat":                      # logit(f) ~ N(logit f_j, sd)
        fj = onp.linspace(PRIOR["fsat_lo"], PRIOR["fsat_hi"], NB)[j]
        mu, sd = onp.log(fj / (1 - fj)), PRIOR["fsat_sd"]
        l = onp.log(x / (1 - x))
        return onp.exp(-0.5 * ((l - mu) / sd) ** 2) / (x * (1 - x) * sd * onp.sqrt(2 * onp.pi))
    return onp.exp(-0.5 * (x / PRIOR["mat_sd"]) ** 2) / (PRIOR["mat_sd"] * onp.sqrt(2 * onp.pi))


def physical_c(c):
    c = onp.asarray(c, float)
    tot = c[:NB] + c[NB:2 * NB]
    return dict(amp=tot, fsat=c[NB:2 * NB] / onp.maximum(tot, 1e-12), mat=c[2 * NB])


def frac_c(th, tp):
    """the run's frac parametrisation (lightcone_map_sharded.py, LA_TRACER_PARAM=frac): theta -> c."""
    th = onp.asarray(th, float)
    nb = int(tp["nb"])
    z = onp.concatenate([th[:nb], [0.0]])
    W = onp.exp(z - z.max()); W = W / W.sum()
    f = onp.zeros(nb)
    for j in range(nb):
        f[j] = sig(th[nb + j]) if j == 0 else f[j - 1] + (1 - f[j - 1]) * sig(th[nb + j])
    n = onp.concatenate([W[:nb] * (1 - f), W[:nb] * f, W[-1:]])
    return float(tp["Ntot"]) * n / onp.asarray(tp["gch"])


def prior_samples(S, n=20000):
    """physical parameters of n draws from the run's prior (Monte Carlo through its parametrisation)."""
    tp = S.get("tracer_param")
    rng = onp.random.default_rng(5)
    if tp and tp.get("param") == "hod":
        th = onp.asarray(tp["mu"])[None, :] + onp.asarray(tp["sd"])[None, :] * rng.standard_normal((n, len(tp["mu"])))
        P = [hod_phys(t_, tp) for t_ in th]
        return {k: onp.array([p[k[0]] for p in P]) for k in HOD_KEYS}
    if tp and tp.get("param") == "frac":
        th = onp.asarray(tp["mu"])[None, :] + onp.asarray(tp["sd"])[None, :] * rng.standard_normal((n, len(tp["mu"])))
        P = [physical_c(frac_c(t_, tp)) for t_ in th]
    else:
        return None
    out = {}
    for j in range(NB):
        out[("amp", j)] = onp.array([p["amp"][j] for p in P])
        out[("fsat", j)] = onp.array([p["fsat"][j] for p in P])
    out[("mat", 0)] = onp.array([p["mat"] for p in P])
    return out


def set_truth(S):
    tp = S.get("tracer_param")
    if tp and tp.get("param") == "hod":
        MODE["hod"], MODE["tp"] = True, tp
        c0 = onp.asarray(tp["c0"]); nb = int(tp["nb"])
        f = c0[nb:2 * nb] / (c0[:nb] + c0[nb:2 * nb])
        TRUTH.clear(); TRUTH.update(a1=0.0, a2=0.0, flo=float(f[0]), fhi=float(f[-1]), mat=float(c0[-1]))
        return
    if tp and "c0" in tp:
        p = physical_c(tp["c0"])
        TRUTH.update(amp=list(p["amp"]), fsat=list(p["fsat"]), mat=float(p["mat"]))


def params_table(hist):
    if MODE["hod"]:
        P = [hod_phys(h["theta"], MODE["tp"]) for h in hist]
        return {k: onp.array([p[k[0]] for p in P]) for k in HOD_KEYS}
    P = [physical_c(h["tracer_c"]) if "tracer_c" in h else physical(h["theta"]) for h in hist]
    out = {}
    for j in range(NB):
        out[("amp", j)] = onp.array([p["amp"][j] for p in P])
        out[("fsat", j)] = onp.array([p["fsat"][j] for p in P])
    out[("mat", 0)] = onp.array([p["mat"] for p in P])
    return out


def posterior_figure(tag, S, hist):
    global PS
    PS = prior_samples(S)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = onp.array([h["t"] for h in hist])
    rel = S.get("theta_released")
    tab = params_table(hist)
    post = (t >= (rel if rel is not None else 10 ** 9) + BURN_AFTER_RELEASE)
    keys = keys_all()
    fig, ax = plt.subplots(len(keys), 2, figsize=(14, 2.1 * len(keys)), gridspec_kw=dict(width_ratios=[2.4, 1]))
    summary = {}
    for i, k in enumerate(keys):
        v = tab[k]
        tru = truth_of(k)
        lab = label_of(k)
        a0 = ax[i, 0]
        a0.plot(t, v, color=C_DATA, lw=1.6)
        a0.axhline(tru, color=C_TRUTH, lw=1.6, ls="--")
        if rel is not None:
            a0.axvspan(t.min(), rel, color=C_PRIOR, alpha=0.35, lw=0)
            a0.axvline(rel, color="0.35", lw=1)
        a0.set_ylabel(lab, fontsize=8)
        a1 = ax[i, 1]
        if post.sum() > 3:
            vv = v[post]
            lo, hi = min(vv.min(), tru), max(vv.max(), tru)
            pad = 0.25 * (hi - lo + 1e-3)
            xs = onp.linspace(max(lo - pad, 1e-3 if k[0] == "amp" else (1e-3 if k[0] == "fsat" else lo - pad)),
                              min(hi + pad, 0.999) if k[0] == "fsat" else hi + pad, 300)
            a1.hist(vv, bins=20, density=True, color=C_DATA, alpha=0.75)
            if PS is not None:
                a1.hist(PS[k], bins=onp.linspace(xs[0], xs[-1], 40), density=True, histtype="step", color="0.45",
                        lw=1.4, label="prior")
            else:
                a1.plot(xs, prior_pdf(k[0], k[1], xs), color="0.45", lw=1.4, label="prior")
            a1.axvline(tru, color=C_TRUTH, lw=1.8, ls="--", label="truth")
            m_, s_ = float(vv.mean()), float(vv.std(ddof=1))
            z = (tru - m_) / s_ if s_ > 0 else onp.nan
            a1.set_title(f"{m_:.3f} +- {s_:.3f}  (truth at {z:+.1f} sigma)", fontsize=8)
            summary[f"{k[0]}{k[1]}"] = dict(mean=m_, std=s_, truth=tru, z=float(z), n=int(post.sum()))
        a1.set_yticks([])
        for a in (a0, a1):
            a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].set_title(f"{tag}: tracer parameters along the chain (grey = warm-up, theta held; dashed = truth)", fontsize=10)
    ax[0, 1].legend(frameon=False, fontsize=8)
    ax[-1, 0].set_xlabel("HMC trajectory")
    ax[-1, 1].set_xlabel(f"posterior (trajectories >= release + {BURN_AFTER_RELEASE})")
    fig.tight_layout()
    fig.savefig(RES / f"hmc_tracer_posterior_{tag}.png", dpi=120)
    (RES / f"hmc_tracer_posterior_{tag}.json").write_text(json.dumps(dict(released=rel, summary=summary), indent=1))
    print(f"-> {RES / f'hmc_tracer_posterior_{tag}.png'}")
    for k_, v_ in summary.items():
        print(f"  {k_:6s} {v_['mean']:.3f} +- {v_['std']:.3f}  truth {v_['truth']:.2f}  z {v_['z']:+.2f}  (n {v_['n']})")


def animation(tag, S, hist, frames, truth_ic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    # the conda env's full ffmpeg (the system one has no h264 encoder; anneal_six_panel_format.ipynb)
    matplotlib.rcParams["animation.ffmpeg_path"] = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        import cmocean
        cm_ic = cmocean.cm.balance
    except Exception:
        cm_ic = "RdBu_r"
    try:
        from hyppm.balance_cmaps import balance_blue
        cm_g = balance_blue().to_mpl()
    except Exception:
        cm_g = "magma"
    by_t = {h["t"]: h for h in hist}
    ts = [t for t in sorted(frames) if t in by_t]
    rel = S.get("theta_released")
    tab = params_table(hist)
    t_all = onp.array([h["t"] for h in hist])
    keys = keys_all()
    if MODE["hod"]:
        ranges = {k: HOD_RANGES[k[0]] for k in keys}
    else:
        ranges = {("amp", j): (0.0, 2.5) for j in range(NB)}
        ranges.update({("fsat", j): (0.0, 1.0) for j in range(NB)})
        ranges[("mat", 0)] = (-0.6, 1.0)
    f0 = frames[ts[0]]
    ext = [0, 1, 0, 1]
    gt = lambda a: onp.log10(onp.clip(2.0 + a, 1.0, 12.0))      # (1 + delta) display: delta -1 .. 10
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], wspace=0.08, hspace=0.12, left=0.03, right=0.98, top=0.9, bottom=0.05)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]
    vic = 3.0 * float(onp.std(truth_ic)) if truth_ic is not None else 3.0 * float(onp.std(f0["ic"]))
    im_tic = axs[0][0].imshow((truth_ic if truth_ic is not None else f0["ic"]).T, origin="lower", cmap=cm_ic, vmin=-vic, vmax=vic)
    im_ic = axs[0][1].imshow(f0["ic"].T, origin="lower", cmap=cm_ic, vmin=-vic, vmax=vic)
    im_tg = axs[1][0].imshow(gt(f0["tsm"]).T, origin="lower", cmap=cm_g, vmin=0.0, vmax=onp.log10(12))
    im_g = axs[1][1].imshow(gt(f0["gsm"]).T, origin="lower", cmap=cm_g, vmin=0.0, vmax=onp.log10(12))
    for (r, c), ttl in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ["TRUTH: initial conditions", "SAMPLE: initial conditions",
                                                              "TRUTH: galaxies (redshift space)", "SAMPLE: galaxies"]):
        axs[r][c].set_title(ttl, fontsize=11)
        axs[r][c].set_xticks([]); axs[r][c].set_yticks([])
    # ---- the slider column
    sl = fig.add_subplot(gs[:, 2])
    sl.set_xlim(0, 1); sl.set_ylim(-1.0, len(keys) - 0.5)
    sl.axis("off")
    knobs, vals = [], []
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        lo, hi = ranges[k]
        tru = truth_of(k)
        nx = lambda v, lo=lo, hi=hi: 0.08 + 0.84 * (onp.clip(v, lo, hi) - lo) / (hi - lo)
        sl.plot([0.08, 0.92], [y, y], color="0.75", lw=5, solid_capstyle="round", zorder=1)
        # prior +-1 sigma band (16-84 percentiles of the run's prior, through its parametrisation)
        if PS is not None:
            pl, ph = (float(v) for v in onp.percentile(PS[k], [16, 84]))
        elif k[0] == "amp":
            pl, ph = PRIOR["amp_mu"][k[1]] * onp.exp(-PRIOR["amp_sd"]), PRIOR["amp_mu"][k[1]] * onp.exp(PRIOR["amp_sd"])
        elif k[0] == "fsat":
            fj = onp.linspace(PRIOR["fsat_lo"], PRIOR["fsat_hi"], NB)[k[1]]
            l0 = onp.log(fj / (1 - fj))
            pl, ph = sig(l0 - PRIOR["fsat_sd"]), sig(l0 + PRIOR["fsat_sd"])
        else:
            pl, ph = -PRIOR["mat_sd"], PRIOR["mat_sd"]
        sl.plot([nx(pl), nx(ph)], [y, y], color=C_PRIOR, lw=11, alpha=0.6, solid_capstyle="butt", zorder=0)
        sl.plot([nx(tru)] * 2, [y - 0.22, y + 0.22], color=C_TRUTH, lw=3, zorder=3)
        lab = label_of(k)
        sl.text(0.08, y + 0.3, lab, fontsize=10, va="bottom")
        sl.text(0.08, y - 0.28, f"{lo:g}", fontsize=8, va="top", color="0.4")
        sl.text(0.92, y - 0.28, f"{hi:g}", fontsize=8, va="top", ha="right", color="0.4")
        kn, = sl.plot([nx(tab[k][0])], [y], "o", ms=14, color=C_DATA, mec="white", mew=2, zorder=4)
        tx = sl.text(0.95, y, "", fontsize=10, va="center")
        knobs.append((kn, nx, k)); vals.append(tx)
    sl.text(0.08, -0.85, "knob = current sample   orange tick = truth   grey band = prior +-1 sigma", fontsize=9, color="0.35")
    head = fig.suptitle("", fontsize=13)

    def upd(t):
        f = frames[t]
        h = by_t[t]
        im_ic.set_data(f["ic"].T)
        im_g.set_data(gt(f["gsm"]).T)
        if "tsm" in f:
            im_tg.set_data(gt(f["tsm"]).T)
        i_ = int(onp.searchsorted(t_all, t))
        for (kn, nx, k), tx in zip(knobs, vals):
            v = tab[k][i_]
            kn.set_data([nx(v)], [kn.get_ydata()[0]])
            tx.set_text(f"{v:.2f}")
        warm_txt = ("warm-up (multiscale likelihood): theta sampled under a widening prior" if MODE["hod"]
                    else "warm-up: tracer parameters HELD at the prior mean")
        phase = (warm_txt if (rel is None or t < rel) else
                 "tracer parameters SAMPLED jointly with the phases" + (" (2 phase-only : 1 joint)" if S.get("tracer_param") else ""))
        rr = h.get("real_r")
        rtxt = f"   |   IC r(k) in the observed region: {' '.join(f'{v:.2f}' for v in rr[:6])}" if rr else ""
        head.set_text(f"joint HMC, trajectory {t}  ({'accepted' if h['acc'] else 'rejected'})  -  {phase}{rtxt}")
        return []
    anim = FuncAnimation(fig, upd, frames=ts, blit=False)
    out = MOV / f"hmc_tracer_sampling_{tag}.mp4"
    anim.save(out, writer=FFMpegWriter(fps=FPS, bitrate=4000), dpi=110)
    upd(ts[-1])
    fig.savefig(RES / f"hmc_tracer_sampling_lastframe_{tag}.png", dpi=110)
    print(f"-> {out} ({len(ts)} frames), {RES / f'hmc_tracer_sampling_lastframe_{tag}.png'}")


if __name__ == "__main__":
    tag = sys.argv[1]
    S, hist, frames, truth_ic = load(tag)
    set_truth(S)
    PS = prior_samples(S)
    print(f"[{tag}] {len(hist)} trajectories with theta, {len(frames)} frames, released at {S.get('theta_released')}")
    posterior_figure(tag, S, hist)
    if frames and (len(sys.argv) < 3 or sys.argv[2] != "nomovie"):
        animation(tag, S, hist, frames, truth_ic)
