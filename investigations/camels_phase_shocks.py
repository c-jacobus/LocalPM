"""Gas phase diagrams and shocks of our model vs the CAMELS codes (TNG / SIMBA / Astrid, shared CV_0 ICs), applied IDENTICALLY to every code on
the same 256^3 mesh (FLUID_RESULTS sec 17).

Phase diagram: mass-weighted histogram of (log10(1 + delta_gas), log10 T) and the standard four-phase split (Dave et al. 2010):
  diffuse T < 1e5 K and 1 + delta < 1000; condensed T < 1e5 K and 1 + delta >= 1000; WHIM 1e5-1e7 K; hot > 1e7 K.
Shocks (Ryu et al. 2003 on the mesh): a cell is a shock cell where div v < 0, grad T . grad S > 0 (S = T / rho^(2/3)), and the temperature
jumps by > 0.11 dex across it along an axis; its Mach number from the Rankine-Hugoniot temperature ratio (gamma = 5/3) of its largest
jump, T2 / T1 = (5 M^2 - 1)(M^2 + 3) / (16 M^2). Velocities: the codes' gas momentum deposits (truth `gmom`), ours the Godunov momentum.
Field level: the shock map M (0 outside shocks) of ours vs the code's -- r(k) of the maps and the fraction of the code's M > 2 shock cells
that ours has within one cell.

usage: python camels_phase_shocks.py OURS_TAG_FOR_TNG OURS_TAG_FOR_SIMBA OURS_TAG_FOR_ASTRID [LABEL]
        (tags of fitfields_<tag>.npz; e.g. TNG SIMBA Astrid; LABEL names the output)
-> results/gate_camels_phase_shocks.json (key LABEL), code-comp/camels_phase_<LABEL>.{pdf,png}, code-comp/camels_shocks_<LABEL>.{pdf,png}
"""
from __future__ import annotations

import json
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_tng_bench as cb  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "gate_camels_phase_shocks.json")
LX = onp.linspace(-1.5, 3.5, 101)
LT = onp.linspace(2.5, 8.5, 101)
SUITES = ("TNG", "SIMBA", "Astrid")


SMOOTH = 1.0    # Gaussian sigma in cells applied IDENTICALLY to mass, mass x T and momentum of every code and of ours before T and v are
                # formed: particle codes leave cells EMPTY in voids under CIC at 1 particle per cell (T = 0 there), which the shock finder
                # flagged as Mach > 30 "shocks" across the voids (first version)


def _smooth(f):
    n = f.shape[-1]
    k = 2 * onp.pi * onp.fft.fftfreq(n)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n)
    G = onp.exp(-0.5 * SMOOTH ** 2 * (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2))
    return onp.fft.irfftn(onp.fft.rfftn(f) * G, s=f.shape)


def _prep(mass, massT, mom):
    m = _smooth(mass)
    m = onp.maximum(m, 1e-12 * m.mean())
    T = onp.maximum(_smooth(massT), 0.0) / m              # FFT smoothing rings slightly negative at sharp edges
    v = onp.stack([_smooth(mom[a]) for a in range(3)]) / m[None]
    return m / m.mean(), T, v


def load_code(s):
    t = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[s][2]))
    g = t["gas"].astype(onp.float64)
    return _prep(g, g * t["T_mw"].astype(onp.float64), t["gmom"].astype(onp.float64))


def load_ours(tag):
    d = onp.load(os.path.join(cb.RUNDIR, f"fitfields_{tag}.npz"))
    rho = d["gas"].astype(onp.float64)
    return _prep(rho, rho * d["T"].astype(onp.float64), d["mom"].astype(onp.float64))


def phases(rho, T):
    w = rho / rho.sum()
    cold = T < 1e5
    return dict(diffuse=float(w[cold & (rho < 1000)].sum()), condensed=float(w[cold & (rho >= 1000)].sum()),
                whim=float(w[(T >= 1e5) & (T < 1e7)].sum()), hot=float(w[T >= 1e7].sum()))


def hist2(rho, T):
    ok = (T > 0) & (rho > 0)
    H, _, _ = onp.histogram2d(onp.log10(rho[ok]), onp.log10(T[ok]), bins=(LX, LT), weights=rho[ok])
    return H / rho[ok].sum()


def mach_from_tratio(r):
    """invert T2/T1 = (5 M^2 - 1)(M^2 + 3) / (16 M^2) for M >= 1 (gamma 5/3): quadratic in x = M^2."""
    r = onp.maximum(r, 1.0)
    # 5 x^2 + (14 - 16 r) x - 3 = 0
    b = 14.0 - 16.0 * r
    x = (-b + onp.sqrt(b * b + 60.0)) / 10.0
    return onp.sqrt(onp.maximum(x, 1.0))


def shocks(rho, T, vel):
    lT = onp.log10(onp.maximum(T, 1.0))
    S = T / onp.maximum(rho, 1e-6) ** (2.0 / 3.0)
    lS = onp.log10(onp.maximum(S, 1e-30))
    div = sum(onp.roll(vel[a], -1, a) - onp.roll(vel[a], 1, a) for a in range(3))
    gdot = sum((onp.roll(lT, -1, a) - onp.roll(lT, 1, a)) * (onp.roll(lS, -1, a) - onp.roll(lS, 1, a)) for a in range(3))
    jump = onp.zeros_like(lT)
    for a in range(3):
        jump = onp.maximum(jump, onp.abs(onp.roll(lT, -1, a) - onp.roll(lT, 1, a)))
    flag = (div < 0) & (gdot > 0) & (jump > 0.11)
    M = onp.where(flag, mach_from_tratio(10.0 ** jump), 0.0)
    return M


def _pk_cross(a, b):
    return cb._pk(a / max(a.mean(), 1e-30) - 1 if a.mean() > 0 else a, b / max(b.mean(), 1e-30) - 1 if b.mean() > 0 else b)


def main(tags, label):
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res = dict(codes={}, ours={})
    fields = {}
    for s, tag in zip(SUITES, tags):
        rc, Tc, vc = load_code(s)
        ro, To, vo = load_ours(tag)
        Mc = shocks(rc, Tc, vc) if vc is not None else onp.zeros_like(rc)
        Mo = shocks(ro, To, vo)
        bins = onp.array([1.0, 1.5, 2, 3, 5, 10, 30, 100])
        hc = onp.histogram(Mc[Mc > 0], bins)[0] / Mc.size
        ho = onp.histogram(Mo[Mo > 0], bins)[0] / Mo.size
        strong_c, strong_o = Mc > 2, Mo > 2
        near = strong_o.copy()
        for a in range(3):
            near |= onp.roll(strong_o, 1, a) | onp.roll(strong_o, -1, a)
        match = float((strong_c & near).sum() / max(strong_c.sum(), 1))
        sp = cb._pk((Mc > 2).astype(float) - (Mc > 2).mean(), (Mo > 2).astype(float) - (Mo > 2).mean())
        ph_c, ph_o = phases(rc, Tc), phases(ro, To)
        res["codes"][s] = dict(phases=ph_c, shock_cell_frac=float((Mc > 0).mean()), mach_hist=hc.tolist(),
                               T_mw=float((rc * Tc).sum() / rc.sum()))
        res["ours"][s] = dict(tag=tag, phases=ph_o, shock_cell_frac=float((Mo > 0).mean()), mach_hist=ho.tolist(),
                              T_mw=float((ro * To).sum() / ro.sum()), strong_shock_match=match,
                              shockmap_r={k: v for k, v in cb._band(sp, (0.5, 1, 2, 4, 8)).items()})
        fields[s] = (rc, Tc, Mc, ro, To, Mo)
        print(f"[{label} {s}] phases code " + " ".join(f"{k} {v:.3f}" for k, v in ph_c.items()) + " | ours "
              + " ".join(f"{k} {v:.3f}" for k, v in ph_o.items()), flush=True)
        print(f"      T_mw code {res['codes'][s]['T_mw']:.3g} ours {res['ours'][s]['T_mw']:.3g} K; shock cells code "
              f"{(Mc > 0).mean():.4f} ours {(Mo > 0).mean():.4f}; M>2 matched within 1 cell {match:.3f}; shock-map r(k) "
              + " ".join(f"k={a}: {b[1]:.3f}" for a, b in cb._band(sp, (0.5, 1, 2, 4)).items()), flush=True)
    res["bins"] = [1.0, 1.5, 2, 3, 5, 10, 30, 100]
    rec[label] = res
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
    figs(fields, res, label)


def figs(fields, res, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    os.makedirs(os.path.join(ROOT, "code-comp"), exist_ok=True)
    # ---- phase diagrams: row 1 codes, row 2 our fit to each
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, sharey=True, layout="constrained")
    for j, s in enumerate(SUITES):
        rc, Tc, _, ro, To, _ = fields[s]
        for i, (r, T, who) in enumerate(((rc, Tc, s), (ro, To, f"ours, fit to {s}"))):
            H = hist2(r, T)
            im = ax[i, j].pcolormesh(LX, LT, H.T, norm=LogNorm(1e-5, 3e-2), cmap="magma_r", rasterized=True)
            ph = res["codes" if i == 0 else "ours"][s]["phases"]
            ax[i, j].text(0.03, 0.97, who + "\n" + "\n".join(f"{k} {100 * v:.0f}%" for k, v in ph.items()),
                          transform=ax[i, j].transAxes, va="top", fontsize=6)
            ax[i, j].axhline(5, c="0.5", lw=0.4); ax[i, j].axhline(7, c="0.5", lw=0.4); ax[i, j].axvline(3, c="0.5", lw=0.4)
    for a in ax[1]:
        a.set_xlabel(r"$\log_{10}(1+\delta_{\rm gas})$")
    for a in ax[:, 0]:
        a.set_ylabel(r"$\log_{10} T\ [{\rm K}]$")
    fig.colorbar(im, ax=ax, shrink=0.8, label=r"gas mass fraction per bin")
    out = os.path.join(ROOT, "code-comp", f"camels_phase_{label}")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
    # ---- shocks at field level: per code a row: code T | ours T | code Mach | ours Mach ; last column Mach PDFs
    fig = plt.figure(figsize=(7.0, 5.6), layout="constrained")
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 1.25])
    n = fields["TNG"][0].shape[0]
    sl = slice(n // 2 - 2, n // 2 + 2)
    ext = (0, 25, 0, 25)
    bins = onp.array(res["bins"])
    bc = onp.sqrt(bins[:-1] * bins[1:])
    for i, s in enumerate(SUITES):
        rc, Tc, Mc, ro, To, Mo = fields[s]
        slab = lambda f, w: ((f[:, :, sl] * w[:, :, sl]).sum(2) / onp.maximum(w[:, :, sl].sum(2), 1e-30)).T
        panels = ((slab(Tc, rc), "inferno", LogNorm(1e3, 3e7), f"{s} $T$"), (slab(To, ro), "inferno", LogNorm(1e3, 3e7), r"ours $T$"),
                  (Mc[:, :, sl].max(2).T, "viridis", LogNorm(1.0, 30.0), f"{s} Mach"), (Mo[:, :, sl].max(2).T, "viridis", LogNorm(1.0, 30.0),
                                                                                         r"ours Mach"))
        for j, (img, cm, nm, tl) in enumerate(panels):
            a = fig.add_subplot(gs[i, j])
            im = a.imshow(onp.where(img > 0, img, onp.nan) if "Mach" in tl else onp.clip(img, nm.vmin, None), origin="lower", extent=ext, cmap=cm, norm=nm,
                          interpolation="nearest")
            a.set_xticks([]); a.set_yticks([]); a.set_title(tl, fontsize=7)
        a = fig.add_subplot(gs[i, 4])
        a.loglog(bc, onp.asarray(res["codes"][s]["mach_hist"]) + 1e-9, "o-", c="k", ms=3, lw=0.9, label=s)
        a.loglog(bc, onp.asarray(res["ours"][s]["mach_hist"]) + 1e-9, "s--", c="#b2182b", ms=3, lw=0.9, label="ours")
        a.set_ylim(1e-6, 0.3); a.legend(frameon=False, fontsize=6)
        a.text(0.04, 0.05, f"M$>$2 matched {100 * res['ours'][s]['strong_shock_match']:.0f}%", transform=a.transAxes, fontsize=6)
        if i == 2:
            a.set_xlabel(r"Mach $M$")
        a.set_ylabel(r"shock-cell fraction", fontsize=7)
    out = os.path.join(ROOT, "code-comp", f"camels_shocks_{label}")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
    print("->", out + ".{pdf,png}", "and", out.replace("shocks", "phase") + ".{pdf,png}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[:3], a[3] if len(a) > 3 else "fits")
