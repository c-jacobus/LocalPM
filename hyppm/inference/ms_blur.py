"""Blurred (Gaussian-kernel) multiscale likelihood: tapers, schedules, the Fisher of a taper, and a
static capture test. Companion to `ms_msl_hmc.py` (which imports the taper/schedule/mass helpers).

Background (MULTISCALE_RESULTS sec 3): under A-avg, Doeser's pooled chi^2 at level l IS the
full-resolution chi^2 of the residual tapered by |W_l(k)|^2 at the ORIGINAL noise. Any taper
0 <= T(k) <= 1 therefore defines a normalisable posterior (noise inflated by 1/T), and "blurring
the field with a kernel K" is the taper T = |K_hat|^2. The box's |W_l|^2 is a product of squared
Dirichlet kernels: anisotropic, with exact ZEROS on the axes at k = 2 pi / (2^l dx) and sidelobes.
The Gaussian taper exp(-k^2 R^2) (K a Gaussian of std R/sqrt(2) per field, i.e. the residual blurred
by a Gaussian of std R/sqrt(2) and the chi^2 taken in real space) is isotropic, monotone and never
zero. R_l = 2^l dx / sqrt(12) matches the box level's k -> 0 curvature, so the two kernels are the
same at small k and differ only in how they cut off.

Why a blur should help, stated as the thing this measures: for two blobs of width s separated by
Delta the L2 misfit is ~ 1 - exp(-Delta^2 / 4 s_eff^2), whose gradient points along the separation
only while Delta <~ sqrt(2) s_eff. Blurring the residual raises s_eff, so the capture radius -- the
largest displacement at which the gradient still pulls a misplaced cluster back -- should grow ~R.
`capture` measures this in the actual collapse forward model (seed 0, RES 128, 250 Mpc/h): move a
proto-cluster in the initial field by Delta and trace U_T(Delta) for each taper.

Commands:
  python ms_blur.py fisher     -> results/fisher_taper.json  (per narrow shell, the
                                  likelihood Fisher at the truth under: exact, each Gaussian level,
                                  each box level; Rademacher probe + central FD, prior subtracted)
  python ms_blur.py capture    -> results/blur_capture.json
  python ms_blur.py plot       -> results/ms_blur_capture.png
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

L_LEVELS = 6
BOX, RES = 250.0, 128
DX = BOX / RES
R_LEVELS = [2 ** l * DX / onp.sqrt(12.0) for l in range(L_LEVELS)]   # 0.56 ... 18.0 Mpc/h
REPO = Path(__file__).resolve().parents[2]
FT_PATH = REPO / "results" / "fisher_taper.json"


# ----------------------------------------------------------------------------- tapers and schedules
def gauss_taper(kmag, R, beta=1.0):
    return beta * onp.exp(-(onp.asarray(kmag) * R) ** 2)


def level_tapers(kernel, kvb, dx):
    """|W_l|^2 for l = 0..5; level 0 exactly 1 for both kernels (the voxel level IS the exact term)."""
    from hyppm.tracer import hs_multiscale_lik as MSL
    kmag = onp.sqrt(sum(onp.asarray(k) ** 2 for k in kvb))
    out = []
    for l in range(L_LEVELS):
        if l == 0:
            out.append(onp.ones(kmag.shape))
        elif kernel == "box":
            out.append(onp.abs(MSL.box_window(l, kvb, dx)) ** 2)
        elif kernel == "gauss":
            out.append(gauss_taper(kmag, 2 ** l * dx / onp.sqrt(12.0)))
        else:
            raise ValueError(kernel)
    return out


def _parse(kind):
    f = kind.split(":")
    return f[0], [float(v) for v in f[1:]]


def sched_length(kind):
    name, a = _parse(kind)
    assert name in ("anneal", "cyclic", "temper"), kind
    return a[1]


def single_scale_weights(kind, n_acc):
    """(R,) for the current accepted count: R geometric from R0 down to R_END = R_1 / 2 (then the
    caller switches to exact). cyclic:R0:N:C repeats the ramp C times within N accepts."""
    name, a = _parse(kind)
    if name == "temper":                              # temper:b0:N -- UNIFORM noise inflation 1/beta,
        b0, N = a[0], a[1]                            # beta geometric from b0 to 1 over N accepts
        return (0.0, float(b0 ** (1.0 - min(n_acc / N, 1.0))))
    R0, N = a[0], a[1]
    C = int(a[2]) if name == "cyclic" else 1
    n_cyc = N / C
    t = (n_acc % n_cyc) / n_cyc
    R_end = R_LEVELS[1] / 2.0
    return (float(R0 * (R_end / R0) ** t), 1.0)


# ----------------------------------------------------------------------------- Fisher of a taper
def load_fisher_taper(kmag):
    d = json.load(open(FT_PATH))
    edges = onp.asarray(d["edges"])
    idx = onp.clip(onp.digitize(onp.asarray(kmag), edges) - 1, 0, len(edges) - 2)
    grid = lambda v: onp.maximum(onp.asarray(v), 0.0)[idx]
    FT = dict(exact=grid(d["exact"]),
              gauss=[grid(d["exact"])] + [grid(d["gauss"][str(l)]) for l in range(1, L_LEVELS)],
              box=[grid(d["exact"])] + [grid(d["box"][str(l)]) for l in range(1, L_LEVELS)])
    return FT


def fisher_of(FT, kernel, w):
    """F of the current taper. The likelihood Fisher is LINEAR in the taper (J^T diag(T) J), so a
    level mixture's is the same mixture of the level Fishers; a single Gaussian at R is interpolated
    linearly in log R between the measured Gaussian levels (R_0 ~ exact)."""
    if isinstance(w, tuple):
        if w[0] <= 0.0:                                # pure tempering: beta * F_exact, exactly
            return w[1] * FT["exact"]
        R = min(max(w[0], R_LEVELS[0]), R_LEVELS[-1])
        lr = onp.log(R_LEVELS)
        j = min(int(onp.searchsorted(lr, onp.log(R))), L_LEVELS - 1)
        j = max(j, 1)
        f = (onp.log(R) - lr[j - 1]) / (lr[j] - lr[j - 1])
        return w[1] * ((1 - f) * FT["gauss"][j - 1] + f * FT["gauss"][j])
    return sum(float(w[l]) * FT[kernel][l] for l in range(L_LEVELS))


# ----------------------------------------------------------------------------- measurements
def _setup():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from discodj.core.grids import get_fourier_grid
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    from hyppm.inference import ms_msl_hmc as H
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kvb = onp.broadcast_arrays(*kv)
    kmag = onp.sqrt(sum(k ** 2 for k in kvb))
    wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    P = H.build_collapse(0, kmag, wH)
    return jax, jnp, kvb, kmag, wH, P


def fisher():
    from hyppm.tracer.hs_fisher_narrow import shell_edges
    jax, jnp, kvb, kmag, wH, P = _setup()
    ev, x0 = P["ev"], P["x_true"]
    tapers = {"exact": onp.ones(kmag.shape), "prior": onp.zeros(kmag.shape)}
    for kern in ("gauss", "box"):
        for l, T in enumerate(level_tapers(kern, kvb, DX)):
            if l:
                tapers[f"{kern}{l}"] = T
    tj = {k: jnp.asarray(v) for k, v in tapers.items()}
    edges = shell_edges()
    prng = onp.random.default_rng(42)
    out = {k: [] for k in tapers}
    eps = 1e-2
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (kmag >= lo) & (kmag < hi)
        n = int(m.sum())
        v = onp.zeros(kmag.shape)
        v[m] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
        v = jnp.asarray(v)
        t0 = time.time()
        for k, T in tj.items():
            gp, gm = ev(x0 + eps * v, T)[1], ev(x0 - eps * v, T)[1]
            # ev returns conj(dU/dx) of U = -log p; its curvature along v, FD
            out[k].append(float(jnp.sum(jnp.real(jnp.conj(v) * (gp - gm)))) / (2 * eps))
        pr = out["prior"][-1]
        print(f"  k [{lo:.3f},{hi:.3f}) n={n:7d}  exact {out['exact'][-1] - pr:10.4g}  " +
              " ".join(f"g{l} {out[f'gauss{l}'][-1] - pr:9.3g}" for l in range(1, L_LEVELS)) +
              f"   ({time.time() - t0:.0f}s)", flush=True)
    pr = onp.asarray(out.pop("prior"))
    res = dict(edges=edges.tolist(), note="likelihood Fisher per real dof at the truth, seed 0, "
               "prior curvature subtracted; F of a taper mixture = the same mixture of these",
               exact=(onp.asarray(out["exact"]) - pr).tolist(),
               gauss={str(l): (onp.asarray(out[f"gauss{l}"]) - pr).tolist() for l in range(1, L_LEVELS)},
               box={str(l): (onp.asarray(out[f"box{l}"]) - pr).tolist() for l in range(1, L_LEVELS)},
               R_levels=R_LEVELS)
    FT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(FT_PATH) + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, FT_PATH)
    print("wrote", FT_PATH)


def capture():
    """Move one proto-cluster of the TRUE initial field by Delta and trace the likelihood along the
    path, for every taper. delta_Delta = (1 - w) delta + shift(w delta, Delta), w a Gaussian window
    (std SIG_W) at a peak of the truth's initial field smoothed at 4 Mpc/h: the model has the cluster
    Delta away from where the data put it, the rest of the field exact. A taper 'captures' a
    displacement if U_T increases monotonically out to it: the gradient along the path then points
    back along the separation vector. Also the full-space gradient's alignment with the separation
    vector v = x_true - x_Delta at a few Delta."""
    jax, jnp, kvb, kmag, wH, P = _setup()
    ev, s2x, x2s, x_true = P["ev"], P["s2x"], P["x2s"], P["x_true"]
    SIG_W = float(os.environ.get("CAP_SIGW", 6.0))
    DELTAS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 17, 20, 24, 28, 34, 40]
    tapers = {"exact": onp.ones(kmag.shape)}
    for kern in ("gauss", "box"):
        for l, T in enumerate(level_tapers(kern, kvb, DX)):
            if l:
                tapers[f"{kern}{l}"] = T
    delta = onp.asarray(jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3))
    ds = onp.real(onp.fft.irfftn(onp.fft.rfftn(delta) * onp.exp(-(kmag * 4.0) ** 2 / 2),
                                 s=(RES,) * 3))
    # peaks: greedy maxima of the 4 Mpc/h-smoothed field, >= 40 Mpc/h apart (periodic)
    order = onp.argsort(ds.ravel())[::-1]
    peaks = []
    for i in order[:20000]:
        p = onp.array(onp.unravel_index(i, ds.shape))
        if all(onp.linalg.norm(((p - q + RES / 2) % RES) - RES / 2) * DX > 40 for q in peaks):
            peaks.append(p)
        if len(peaks) == int(os.environ.get("CAP_NPEAK", 5)):
            break
    # noiseless data: the landscape's GEOMETRY without the data-noise floor (with noise, U_T is not
    # minimal at Delta = 0 at the ~1-nat level and "first local maximum" measures noise)
    fwd_g = lambda xx: jnp.fft.rfftn(P["fwd_fields"](xx)[0])
    Dc = jnp.fft.rfftn(P["d_clean"])
    wHj = jnp.asarray(wH)

    def lik_clean(xx, T):
        r = fwd_g(xx) - Dc
        return 0.5 * P["norm_ll"] * jnp.sum(T * wHj * jnp.abs(r) ** 2)
    rpow_clean = jax.jit(lambda xx: wHj * jnp.abs(fwd_g(xx) - Dc) ** 2)
    grad_clean = jax.jit(jax.grad(lik_clean))
    ax = onp.arange(RES) * DX
    kx = [onp.asarray(k) for k in kvb]
    rng = onp.random.default_rng(0)
    rows = []
    x0j = x_true
    u0 = None
    for ip, pk in enumerate(peaks):
        c = pk * DX
        dr = [((a - ci + BOX / 2) % BOX) - BOX / 2 for a, ci in zip(onp.meshgrid(ax, ax, ax, indexing="ij"), c)]
        w = onp.exp(-sum(d ** 2 for d in dr) / (2 * SIG_W ** 2))
        wd_k = onp.fft.rfftn(w * delta)
        for ia, axis in enumerate((0, 2)):            # x (transverse) and z (the line of sight)
            e = onp.zeros(3)
            e[axis] = 1.0
            land = {k: [] for k in tapers}
            landc = {k: [] for k in tapers}
            align = []
            for D_ in DELTAS:
                ph = onp.exp(-1j * sum(kk * D_ * ee for kk, ee in zip(kx, e)))
                dD = (1 - w) * delta + onp.real(onp.fft.irfftn(wd_k * ph, s=(RES,) * 3))
                xD = s2x(jnp.fft.rfftn(jnp.asarray(dD))).at[0, 0, 0].set(0.0)
                u, g, rpow = ev(xD, jnp.ones(kmag.shape))
                rp = onp.asarray(rpow)
                rc = onp.asarray(rpow_clean(xD))
                for k, T in tapers.items():
                    land[k].append(0.5 * P["norm_ll"] * float((T * rp).sum()))
                    landc[k].append(0.5 * P["norm_ll"] * float((T * rc).sum()))
                if D_ in (2, 4, 10, 20) and ia == 0:
                    v = x0j - xD
                    row = dict(Delta=D_)
                    ip_ = lambda a, b: float(jnp.sum(wHj * jnp.real(jnp.conj(a) * b)))
                    for k in ("exact", "gauss2", "gauss3", "gauss4", "gauss5", "box3", "box4", "box5"):
                        gl = jnp.conj(grad_clean(xD, jnp.asarray(tapers[k])))       # noiseless likelihood
                        row[k] = ip_(-gl, v) / onp.sqrt(ip_(gl, gl) * ip_(v, v))
                    align.append(row)
            rows.append(dict(peak=pk.tolist(), axis="xz"[ia], deltas=DELTAS,
                             dU={k: [a - v[0] for a in v] for k, v in land.items()},
                             dU_clean={k: list(v) for k, v in landc.items()}, align=align))
            cap = {k: _capture_radius(DELTAS, rows[-1]["dU_clean"][k]) for k in ("exact", "gauss2", "gauss3",
                                                                                  "gauss4", "gauss5", "box3", "box5")}
            print(f"  sigw {SIG_W:g} peak {ip} {pk.tolist()} axis {'xz'[ia]}: noiseless capture radius [Mpc/h] " +
                  " ".join(f"{k} {v:g}" for k, v in cap.items()), flush=True)
            for a in align:
                print("     cos(-grad, v) at Delta", a["Delta"], " ".join(f"{k} {a[k]:+.3f}" for k in a if k != "Delta"),
                      flush=True)
    out = REPO / "results" / f"blur_capture_sigw{SIG_W:g}.json"
    json.dump(dict(sig_w=SIG_W, R_levels=R_LEVELS, rows=rows), open(str(out) + ".tmp", "w"))
    os.replace(str(out) + ".tmp", out)
    print("wrote", out)


def _capture_radius(deltas, dU):
    """Largest Delta out to which dU rises monotonically (the first local maximum)."""
    for i in range(1, len(dU)):
        if dU[i] <= dU[i - 1]:
            return deltas[i - 1]
    return deltas[-1]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "axes.labelsize": 14, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    d = json.load(open(REPO / "results" / f"blur_capture_sigw{os.environ.get('CAP_SIGW', '3')}.json"))
    rows = d["rows"]
    Dl = onp.asarray(rows[0]["deltas"], float)
    fig, axs2 = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    axs = [axs2[0, 0], axs2[0, 1], axs2[1, 0], axs2[1, 1]]
    blues = ["#86b6ef", "#2a78d6", "#0f3f80"]
    oranges = ["#f4b183", "#eb6834", "#8a3108"]
    for ax, axis in zip(axs[:2], "xz"):
        sel = [r for r in rows if r["axis"] == axis]
        for k, col, ls in [("exact", "k", "-")] + [(f"gauss{l}", blues[i], "-") for i, l in enumerate((3, 4, 5))] + \
                          [(f"box{l}", oranges[i], "--") for i, l in enumerate((3, 4, 5))]:
            y = onp.median([onp.asarray(r["dU_clean"][k]) / max(onp.max(r["dU_clean"][k]), 1e-30) for r in sel], axis=0)
            lab = k if k == "exact" else (f"Gaussian, R = {R_LEVELS[int(k[-1])]:.1f}" if k.startswith("g")
                                          else f"box level {k[-1]} ({2 ** int(k[-1]) * DX:.1f} Mpc/h side)")
            ax.plot(Dl, y, color=col, ls=ls, lw=2, label=lab)
        ax.set_xlabel(r"cluster displacement $\Delta$ [$h^{-1}$Mpc]" + (" (transverse)" if axis == "x" else " (line of sight)"))
        ax.set_ylabel(r"$U_T(\Delta)/\max$ (noiseless, median)")
        ax.set_xlim(0, Dl[-1])
    axs[0].legend(frameon=False, fontsize=9, loc="lower right")
    # alignment
    ks = ["exact", "gauss3", "gauss4", "gauss5", "box3", "box4", "box5"]
    al = [a for r in rows for a in r["align"]]
    for j, D_ in enumerate((2, 10, 20)):
        vals = [onp.mean([a[k] for a in al if a["Delta"] == D_]) for k in ks]
        axs[2].bar(onp.arange(len(ks)) + (j - 1) * 0.27, vals, width=0.27,
                   color=["#9ec5f4", "#2a78d6", "#0f3f80"][j], label=rf"$\Delta$ = {D_}")
    axs[2].set_xticks(onp.arange(len(ks)), ks, rotation=30)
    axs[2].set_ylabel(r"cos($-\nabla U_{\rm lik}$, separation vector)")
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].legend(frameon=False)
    # the pull: evolved-cluster motion toward the data per unit IC step along -grad (pull())
    pf = REPO / "results" / "blur_pull_sigw4.json"
    if pf.exists():
        pr = json.load(open(pf))["rows"]
        Ds = sorted({r["Delta"] for r in pr})
        for k, col, ls in [("exact", "k", "-")] + [(f"gauss{l}", blues[i], "-") for i, l in enumerate((3, 4, 5))] + \
                          [(f"box{l}", oranges[i], "--") for i, l in enumerate((3, 4, 5))] + [("ideal", "0.5", ":")]:
            axs[3].plot(Ds, [onp.median([r[k] for r in pr if r["Delta"] == D_]) for D_ in Ds], color=col, ls=ls,
                        lw=2, marker="o", ms=4, label="literal shift back" if k == "ideal" else k)
        axs[3].axhline(0, color="k", lw=0.8)
        axs[3].set_xlabel(r"cluster displacement $\Delta$ [$h^{-1}$Mpc]")
        axs[3].set_ylabel(r"cluster pull toward data [Mpc/$h$ per unit step]")
        axs[3].legend(frameon=False, fontsize=9, ncol=2)
        axs[3].set_title(r"step along $-\nabla U_T$: median over 4 clusters (4 Mpc/$h$ window)", fontsize=11)
    fig.suptitle("Likelihood along a displaced proto-cluster (3 Mpc/h window, 4 clusters): exact vs Gaussian-blurred vs box-pooled residual", y=1.03)
    out = REPO / "results" / "ms_blur_capture.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("wrote", out)


def mobility(out_tag, ytag, specs):
    """Per shell and iteration: (i) the coupled squared distance to the stationary chain Y in units of
    two independent posterior draws (ms_msl_analysis's D_s(t)), and (ii) the MOBILITY -- the squared
    move |x_t - x_{t-1}|^2 in units of the posterior variance per mode. A shell whose mobility is
    ~0 while its distance is >> 1 is frozen: the chain is not moving it, whatever the target says."""
    from hyppm.inference import ms_msl_analysis as MA
    kmag, wH = MA.kgrid()
    vp = MA.post_var("collapse", kmag)
    masks = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(MA.SHELLS[:-1], MA.SHELLS[1:])]
    den = [float((wH[m] * 4 * vp[m]).sum()) for m in masks]
    hy, sy, ny = MA.load(ytag)
    res = {}
    for spec in specs:
        tag, label = (spec.split(":") + [spec])[:2]
        h, st, n = MA.load(tag)
        nn = min(n, ny)
        D = onp.zeros((nn, len(masks)))
        mob = onp.zeros((max(n - 1, 0), len(masks)))
        prev = None
        for t in range(n):
            x = onp.asarray(st[t]).astype(onp.complex128)
            if t < nn:
                y = onp.asarray(sy[t]).astype(onp.complex128)
                d2 = wH * onp.abs(x - y) ** 2
                D[t] = [float(d2[m].sum()) / den[j] for j, m in enumerate(masks)]
            if prev is not None:
                m2 = wH * onp.abs(x - prev) ** 2
                mob[t - 1] = [float(m2[m].sum()) / (den[j] / 4) for j, m in enumerate(masks)]
            prev = x
        sw = next((i for i, e in enumerate(h["hist"]) if e["w"] and e["w"][0] == 1.0 and len(e["w"]) > 1
                   and i > 0), None)
        res[tag] = dict(label=label, D=D.tolist(), mob=mob.tolist(), switch=sw,
                        r=[e["r"] for e in h["hist"]], A=[e["A"] for e in h["hist"]])
        print(f"{tag:8s} switch {sw}  D(end) " + " ".join(f"{v:.3g}" for v in D[-1]) +
              "  | mobility over first 50 " + " ".join(f"{v:.2g}" for v in mob[:50].mean(0)), flush=True)
    out = REPO / "results" / f"blur_mobility_{out_tag}.json"
    json.dump(dict(shells=MA.SHELLS.tolist(), ytag=ytag, res=res), open(str(out) + ".tmp", "w"))
    os.replace(str(out) + ".tmp", out)
    print("wrote", out)


def pull():
    """The operational version of 'does the gradient point along the separation vector': the model
    has a proto-cluster displaced by Delta (capture()'s construction); take a small step along the
    NEGATIVE likelihood gradient of each taper (noiseless data, unit norm in whitened x), re-run the
    forward model, and measure how far the EVOLVED cluster moves toward the data's cluster.

    Eulerian cluster shift from a density change drho: for a blob rho_c translated by eps e,
    drho = -eps e.grad rho_c, so eps = -<drho, e.grad rho_c> / <e.grad rho_c, e.grad rho_c>, rho_c the
    model's evolved matter density windowed (Gaussian, 8 Mpc/h) at the model's cluster. Reported per
    unit IC step: the pull toward the data (positive = the separation shrinks), and the same for the
    IDEAL unit direction v/|v| (v = x_true - x_Delta) as the reference -- their ratio is how much of a
    step's cluster motion a taper's gradient achieves compared with the literal shift back."""
    jax, jnp, kvb, kmag, wH, P = _setup()
    s2x, x2s, x_true = P["s2x"], P["x2s"], P["x_true"]
    SIG_W = float(os.environ.get("CAP_SIGW", 4.0))
    DELTAS = [4, 8, 12, 16, 24]
    KS = ["exact", "gauss2", "gauss3", "gauss4", "gauss5", "box3", "box4", "box5"]
    tapers = {"exact": onp.ones(kmag.shape)}
    for kern in ("gauss", "box"):
        for l, T in enumerate(level_tapers(kern, kvb, DX)):
            if l:
                tapers[f"{kern}{l}"] = T
    wHj = jnp.asarray(wH)
    fields = jax.jit(lambda xx: P["fwd_fields"](xx))
    Dc = jnp.fft.rfftn(P["d_clean"])

    def lik_clean(xx, T):
        r = jnp.fft.rfftn(P["fwd_fields"](xx)[0]) - Dc
        return 0.5 * P["norm_ll"] * jnp.sum(T * wHj * jnp.abs(r) ** 2)
    grad_clean = jax.jit(jax.grad(lik_clean))
    ip_ = lambda a, b: float(jnp.sum(wHj * jnp.real(jnp.conj(a) * b)))
    delta = onp.asarray(jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3))
    ds = onp.real(onp.fft.irfftn(onp.fft.rfftn(delta) * onp.exp(-(kmag * 4.0) ** 2 / 2), s=(RES,) * 3))
    order = onp.argsort(ds.ravel())[::-1]
    peaks = []
    for i in order[:20000]:
        p = onp.array(onp.unravel_index(i, ds.shape))
        if all(onp.linalg.norm(((p - q + RES / 2) % RES) - RES / 2) * DX > 40 for q in peaks):
            peaks.append(p)
        if len(peaks) == int(os.environ.get("CAP_NPEAK", 4)):
            break
    ax = onp.arange(RES) * DX
    grid = onp.meshgrid(ax, ax, ax, indexing="ij")
    kx = [onp.asarray(k) for k in kvb]
    rho_true = onp.asarray(fields(x_true)[2])
    H = 1e-3                                           # FD step in whitened IC norm
    rows = []
    for ip, pk in enumerate(peaks):
        c = pk * DX
        dr = [((a - ci + BOX / 2) % BOX) - BOX / 2 for a, ci in zip(grid, c)]
        w = onp.exp(-sum(d ** 2 for d in dr) / (2 * SIG_W ** 2))
        wd_k = onp.fft.rfftn(w * delta)
        # the truth's Eulerian cluster: the densest 4 Mpc/h-smoothed cell within 25 Mpc/h of the peak
        rs = onp.real(onp.fft.irfftn(onp.fft.rfftn(rho_true) * onp.exp(-(kmag * 4.0) ** 2 / 2), s=(RES,) * 3))
        near = sum(d ** 2 for d in dr) < 25.0 ** 2
        cE = onp.array(onp.unravel_index(onp.argmax(onp.where(near, rs, -onp.inf)), rs.shape)) * DX
        for D_ in DELTAS:
            e = onp.array([1.0, 0.0, 0.0])
            ph = onp.exp(-1j * kx[0] * D_)
            dD = (1 - w) * delta + onp.real(onp.fft.irfftn(wd_k * ph, s=(RES,) * 3))
            xD = s2x(jnp.fft.rfftn(jnp.asarray(dD))).at[0, 0, 0].set(0.0)
            rho = onp.asarray(fields(xD)[2])
            cm = cE + D_ * e                            # the model's cluster (Eulerian), approximately
            dm = [((a - ci + BOX / 2) % BOX) - BOX / 2 for a, ci in zip(grid, cm)]
            win = onp.exp(-sum(d ** 2 for d in dm) / (2 * 8.0 ** 2))
            rc = onp.real(onp.fft.irfftn(onp.fft.rfftn(rho * win) * 1j * kx[0], s=(RES,) * 3))   # d/dx
            nrm = float((rc * rc).sum())

            def shift_along(direction):
                u = direction / onp.sqrt(ip_(direction, direction))
                dp = onp.asarray(fields(xD + H * u)[2]) - onp.asarray(fields(xD - H * u)[2])
                eps_x = -float((dp / (2 * H) * rc).sum()) / nrm
                return -eps_x                          # toward the data = negative x shift
            v = x_true - xD
            row = dict(peak=pk.tolist(), Delta=D_, ideal=shift_along(v))
            for k in KS:
                g = jnp.conj(grad_clean(xD, jnp.asarray(tapers[k])))
                row[k] = shift_along(-g)
                row[k + "_cos"] = ip_(-g, v) / onp.sqrt(ip_(g, g) * ip_(v, v))
            rows.append(row)
            print(f"  sigw {SIG_W:g} peak {ip} Delta {D_:2d}: pull [Mpc/h per unit IC step] ideal {row['ideal']:+.1f} | " +
                  " ".join(f"{k} {row[k]:+.1f}" for k in KS), flush=True)
    out = REPO / "results" / f"blur_pull_sigw{SIG_W:g}.json"
    json.dump(dict(sig_w=SIG_W, R_levels=R_LEVELS, rows=rows), open(str(out) + ".tmp", "w"))
    os.replace(str(out) + ".tmp", out)
    print("wrote", out)


def plot_chains(out_tag):
    """Figure for `mobility` output: rows = shells 1-3 (the large scales); columns = coupled squared
    distance to the stationary chain Y (units: two independent posterior draws), per-iteration
    mobility (units: posterior variance), and the shell correlation r with the truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 11, "axes.labelsize": 12, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    d = json.load(open(REPO / "results" / f"blur_mobility_{out_tag}.json"))
    sh = d["shells"]
    cols = ["#000000", "#eb6834", "#2a78d6", "#1baf7a", "#eda100", "#8e44ad", "#7f7f7f"]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True, sharex=True)
    for j, (tag, r) in enumerate(d["res"].items()):
        D, mob, rr = onp.asarray(r["D"]), onp.asarray(r["mob"]), onp.asarray(r["r"])
        for i in range(3):
            axs[i, 0].semilogy(D[:, i], color=cols[j % 7], lw=1.8, label=r["label"])
            if len(mob):
                k = onp.ones(5) / 5
                axs[i, 1].semilogy(onp.convolve(mob[:, i], k, mode="same"), color=cols[j % 7], lw=1.5)
            axs[i, 2].plot(rr[:, i], color=cols[j % 7], lw=1.5)
            if r["switch"] and r["switch"] > 1:
                for a in axs[i]:
                    a.axvline(r["switch"], color=cols[j % 7], lw=0.7, ls=":")
    for i in range(3):
        axs[i, 0].set_ylabel(f"$k$ {sh[i]:.3f}-{sh[i+1]:.3f}\n" + r"$|X_t-Y_t|^2$ / (2 indep. draws)")
        axs[i, 1].set_ylabel(r"move$^2$ per iteration / post. var.")
        axs[i, 2].set_ylabel(r"state's $r$ with truth, $k$ " + ["0.025-0.058", "0.058-0.133", "0.133-0.305"][i])
    for a in axs[-1]:
        a.set_xlabel("iteration")
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Large-scale convergence of Wiener-start HMC chains under different warm-ups (coupled to the "
                 "truth-start chain, stream 1000)")
    out = REPO / "results" / f"ms_blur_chains_{out_tag}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "mobility":
        mobility(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "plot_chains":
        plot_chains(sys.argv[2])
    else:
        {"fisher": fisher, "capture": capture, "plot": plot, "pull": pull}[sys.argv[1]]()
