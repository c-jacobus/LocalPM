"""Force accuracy against the exact Newtonian force, as a function of separation (2026-11-19, user: "The standard plot is the error
relative to brute force N body force as function of radius. See gadget or many other code papers. Try making a plot like this for our
code and others, using same style").

The classic PM/TreePM force test (Hockney & Eastwood; Springel 2005 fig. 2 style): one unit point mass at a random sub-cell position,
massless test particles at log-uniform separations r and isotropic directions; each code's OWN deposit -> force -> gather pipeline,
configured as in the matched-IC benchmark, against the exact force of that point mass. Separations in units of the force-mesh cell.

  ours      the production convf force of the lightcone tile (open boundaries, 1x mesh): CIC deposit -> multilevel Gaussian-sum short
            range + far field (lc_convf.field_lin, B_k = 0: for any density beyond the 2LPT reference the force is short + far of its
            deposit) -> CIC gather. Exact = free-space Newton (the tile is open: no images). Grid of the 512 / Gpc tier.
  DISCO-DJ  CIC, exact -1/k^2, 4th-order finite-difference gradient kernel, CIC gather, no deconvolution, no interlacing
            (bench_discodj_matched.py: method "pm", worder 2, grad_kernel_order 4, laplace order 0, antialias 0); its own kernels and
            scatter / gather.
  pmwd      CIC, -1/k^2, spectral -ik gradient (Nyquist zeroed), CIC gather: pmwd.gravity's own laplace / neg_grad / scatter / gather.
  JaxPM     jaxpm.pm.pm_forces(test positions, delta = the painted source): CIC, -1/k^2, 4th-order FD gradient (order 1 kernel).
  Periodic codes: a 256^3 box, exact = the Ewald sum of the point mass and its images with the neutralising background (what an FFT
  Poisson solve computes). Force normalisation: grad^2 phi = delta, F = -grad phi, unit mass = deposit weight 1 -> |F| = 1 / (4 pi r^2)
  in cell units; every field divided by its own deposited mass (mesh sum), so the mass convention of a code's scatter cannot enter.
Float32 fields (as the codes run), float64 reference.

    python force_accuracy_codes.py ours | discodj | pmwd | jaxpm   -> results/force_accuracy_<code>.npz
    (jaxpm: PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2; pmwd: PYTHONPATH=~/pmwd)
    python force_accuracy_codes.py plot                             -> code-comp/force_accuracy_codes.{pdf,png}
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
MODE = sys.argv[1]
NSRC, NTEST, RMIN, RMAX = int(os.environ.get("FA_NSRC", 256)), 6000, 0.05, 100.0  # separations in cells; ours ran with FA_NSRC=1024
# every source at a uniformly random point inside a mesh cell; every test point at a log-uniform r and an isotropic direction, i.e. at a
# random point in ITS cell too (2026-11-19, user: "particles placed at random points in cells")
NPER = 256                                               # periodic box (cells)
OUT = REPO / "results"
ARR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/force_accuracy")   # the per-sample arrays (hundreds of MB): scratch, not the repo


def samples(seed=7):
    """(sources (NSRC, 3) in [0, 1) cell offsets, unit separation vectors (NSRC, NTEST, 3) in cells); the same for every code."""
    rng = onp.random.default_rng(seed)
    src = rng.random((NSRC, 3))
    r = onp.exp(rng.uniform(onp.log(RMIN), onp.log(RMAX), (NSRC, NTEST)))
    u = rng.standard_normal((NSRC, NTEST, 3))
    u /= onp.linalg.norm(u, axis=-1, keepdims=True)
    return src, u * r[..., None]


def newton(d):
    """free-space force at separation d (cells) from a unit mass, grad^2 phi = delta: F = -d / (4 pi |d|^3)."""
    r = onp.linalg.norm(d, axis=-1, keepdims=True)
    return -d / (4 * onp.pi * r ** 3)


def ewald(d, L, alpha=None, nreal=2, kmax=6):
    """periodic force of a unit mass + neutralising background (box L): F = (1 / 4 pi) grad psi, psi the Ewald potential of
    grad^2 psi = -4 pi (delta - 1 / L^3)."""
    from scipy.special import erfc
    alpha = alpha or 2.0 / L
    F = onp.zeros_like(d)
    rng = range(-nreal, nreal + 1)
    for i in rng:
        for j in rng:
            for k in rng:
                x = d + L * onp.array([i, j, k], float)
                r = onp.linalg.norm(x, axis=-1, keepdims=True)
                F -= x / r ** 3 * (erfc(alpha * r) + 2 * alpha * r / onp.sqrt(onp.pi) * onp.exp(-(alpha * r) ** 2))
    V = L ** 3
    hs = onp.array([(a, b, c) for a in range(-kmax, kmax + 1) for b in range(-kmax, kmax + 1) for c in range(-kmax, kmax + 1)
                    if (a, b, c) != (0, 0, 0)], float)
    kv = 2 * onp.pi / L * hs
    k2 = (kv ** 2).sum(1)
    w = onp.exp(-k2 / (4 * alpha ** 2)) / k2
    for s in range(0, d.shape[0], 4096):
        ph = d[s:s + 4096] @ kv.T                                     # (n, nk)
        F[s:s + 4096] -= (4 * onp.pi / V) * (onp.sin(ph) * w) @ kv
    return F / (4 * onp.pi)


def save(code, d, F, Fex, info):
    ARR.mkdir(parents=True, exist_ok=True)
    onp.savez(ARR / f"force_accuracy_{code}.npz", d=d.reshape(-1, 3), F=F.reshape(-1, 3), Fex=Fex.reshape(-1, 3), info=json.dumps(info))
    r = onp.linalg.norm(d.reshape(-1, 3), axis=-1)
    Fe = Fex.reshape(-1, 3)
    rad = (F.reshape(-1, 3) * Fe).sum(-1) / (Fe ** 2).sum(-1)
    err = onp.linalg.norm(F.reshape(-1, 3) - Fe, axis=-1) / onp.linalg.norm(Fe, axis=-1)
    for lo, hi in ((0.1, 0.3), (0.3, 1), (1, 3), (3, 10), (10, 30), (30, 80)):
        m = (r >= lo) & (r < hi)
        print(f"[{code}] r {lo:5.1f}-{hi:4.0f} cells: F_rad / F_N median {onp.median(rad[m]):.4f}; |dF| / F median {onp.median(err[m]):.2e}, "
              f"84% {onp.percentile(err[m], 84):.2e}", flush=True)


def run_periodic(code):
    import jax
    import jax.numpy as jnp
    N = NPER
    src, sep = samples()
    c0 = N / 2
    F_all, Fex_all, d_all = [], [], []
    if code == "pmwd":
        from pmwd import Configuration, Particles
        from pmwd.scatter import scatter
        from pmwd.gather import gather
        from pmwd.gravity import laplace, neg_grad
        from pmwd.pm_util import fftfreq, fftfwd, fftinv
        conf = Configuration(ptcl_spacing=1.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1, float_dtype=jnp.float32)
        kvec = fftfreq(conf.mesh_shape, conf.cell_size, dtype=jnp.float32)

        def P(x):
            x = jnp.asarray(x, jnp.float32)
            return Particles(conf, jnp.zeros(x.shape, jnp.int32), x)

        @jax.jit
        def force(s, t):
            m = scatter(P(s[None]), conf, val=1.0)
            mass = m.sum()
            pot = laplace(kvec, fftfwd(m))
            return jnp.stack([gather(P(t), conf, fftinv(neg_grad(k, pot, conf.cell_size), shape=conf.mesh_shape)) for k in kvec], -1) / mass
    elif code == "jaxpm":
        # JaxPM 0.1.6's cic_read / cic_paint reshape the particles to the MESH's shape (one particle per cell): route both through its own
        # flat-list kernels, arithmetic unchanged -- the same patch as bench_codes_matched_ic.py run_jaxpm
        import jaxpm.painting as _JP
        import jaxpm.pm as _JPM
        _JPM.cic_read = lambda g, p, halo_size=0, sharding=None: _JP._cic_read_impl(g, p.reshape(-1, 3)).reshape(p.shape[:-1])
        _JPM.cic_paint = lambda g, p, weight=1., halo_size=0, sharding=None: _JP._cic_paint_impl(g, p.reshape(-1, 3), weight)
        from jaxpm.pm import pm_forces
        cic_paint = _JPM.cic_paint

        @jax.jit
        def force(s, t):
            m = cic_paint(jnp.zeros((N,) * 3, jnp.float32), s[None].astype(jnp.float32))
            return pm_forces(t.astype(jnp.float32), delta=m) / m.sum()
    elif code == "discodj":
        from discodj.core.scatter_and_gather import scatter, gather
        from discodj.core.kernels import gradient_kernel, inv_laplace_kernel
        k1 = 2 * onp.pi * onp.fft.fftfreq(N, 1.0)
        kz = 2 * onp.pi * onp.fft.rfftfreq(N, 1.0)
        k_vecs = [jnp.asarray(k1[:, None, None], jnp.float32), jnp.asarray(k1[None, :, None], jnp.float32),
                  jnp.asarray(kz[None, None, :], jnp.float32)]
        il = inv_laplace_kernel(k_vecs, order=0)
        gk = [gradient_kernel(k_vecs, a, order=4) for a in range(3)]

        @jax.jit
        def force(s, t):
            m = scatter(jnp.zeros((N,) * 3, jnp.float32), s[None].astype(jnp.float32), 1, N, float(N), dtype_num=32, worder=2)
            fd = jnp.fft.rfftn(m).at[0, 0, 0].set(0.0)
            out = [gather(jnp.fft.irfftn(-g * il * fd, s=(N,) * 3).astype(jnp.float32), t.astype(jnp.float32), n_part_tot=t.shape[0],
                          res=N, boxsize=float(N), dtype_num=32, worder=2) for g in gk]
            return jnp.stack(out, -1).reshape(t.shape) / float(N) ** 3     # DISCO-DJ's scatter returns delta = N^3 / n_part x counts - 1
    for i in range(NSRC):
        s = c0 + src[i]
        t = onp.mod(s + sep[i], N)
        F = onp.asarray(force(jnp.asarray(s), jnp.asarray(t)), onp.float64)
        F_all.append(F); d_all.append(sep[i]); Fex_all.append(ewald(sep[i], float(N)))
    save(code, onp.stack(d_all), onp.stack(F_all), onp.stack(Fex_all), dict(code=code, box_cells=N, exact="Ewald"))


def run_ours():
    os.environ.setdefault("LH_TRACER", "none"); os.environ.setdefault("LH_NCH", "1"); os.environ.setdefault("LH_NZ", "1")
    os.environ.setdefault("LH_NDEV", "1"); os.environ.setdefault("CH_GHOST", "16"); os.environ.setdefault("LH_LR", "lptbc")
    os.environ.setdefault("LH_DEVCACHE", "full"); os.environ.setdefault("LH_IC", "fftfree")
    from hyppm.lightcone import lc_convf
    cap = {}
    _b = lc_convf.build

    def grab(*a, **k):
        o = _b(*a, **k)
        cap.update(o)
        return o
    lc_convf.build = grab
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    import jax.numpy as jnp
    C, B = int(os.environ.get("FA_C", 128)), 16
    LH.build(C, B)
    DX = float(LH.DX)
    Lp = int(round(float(cap["BOXLp"]) / DX))
    G = int(LH.M.GHOST) if hasattr(LH.M, "GHOST") else 16
    print(f"[ours] dx {DX} Mpc/h, Lp {Lp} cells, tile local frame starts {G} cells into the force mesh; far / short from lc_convf", flush=True)
    dep_nf, field_lin, GDL = cap["dep_nf"], cap["field_lin"], float(cap["GDL"])
    gp = jnp.zeros((0, 3), LH.DT)

    @jax.jit
    def force(s, t):
        m = dep_nf(s[None].astype(LH.DT), gp)
        F = field_lin(m, jnp.asarray(0.0, LH.DT))
        pos = t.astype(LH.DT) + GDL
        return LH.M.gather_multi(F, pos, Lp, float(cap["BOXLp"]), cap["chs"], LH.M.PM_ORDER) / m.sum()
    src, sep = samples()
    c0 = (Lp / 2 - G) * DX                                   # local frame: the force mesh's centre
    F_all, Fex_all, d_all = [], [], []
    for i in range(NSRC):
        s = c0 + src[i] * DX
        t = s + sep[i] * DX
        F = onp.asarray(force(jnp.asarray(s), jnp.asarray(t)), onp.float64)
        F_all.append(F / DX)                                # a unit (count) mass is dx^3: |F| = dx / (4 pi r_cells^2) -> cell units
        d_all.append(sep[i]); Fex_all.append(newton(sep[i]))
    d = onp.stack(d_all)
    assert (onp.abs(d).max() + 2) * DX < (Lp / 2 - 2) * DX, "test particles beyond the force mesh"
    save("ours" + os.environ.get("FA_TAG", ""), d, onp.stack(F_all), onp.stack(Fex_all), dict(code="ours", dx=DX, Lp=Lp, C=C, exact="Newton (open)"))


def run_gadget():
    """Gadget-4 (public, gitlab.mpcdf.mpg.de/vrs/gadget4) built with its own force-law test (FORCETEST=1.0, FORCETEST_TESTFORCELAW=1):
    TreePM, PMGRID 512 on the 1 Gpc/h box, ASMTH 1.25 / RCUT 4.5 (defaults), relative opening criterion ErrTolForceAcc 0.005, softening
    50 kpc/h (Quijote's), 12288 massless tracers at log-uniform r around one massive particle (run8k), 40 placements. Its reference column is its
    own direct summation with Ewald (GravAccelDirect); its force = tree short range + PM long range (GravAccel + GravPM).
    Run directory /pscratch/sd/c/cjacobus/bench_codes/gadget4_forcelaw/run8k (Config.sh, param.txt, run.log)."""
    T = onp.loadtxt("/pscratch/sd/c/cjacobus/bench_codes/gadget4_forcelaw/run8k/output/forcetest.txt")
    T = T[(T[:, 2] != 1) & (T[:, 7] > 0)]
    dx = 1000.0 / 512                                       # r in units of the 512 / Gpc spacing (= the 1x mesh cell of the other codes)
    r = T[:, 7] / dx
    Fex = T[:, 8:11]
    F = T[:, 14:17] + T[:, 17:20]
    d = onp.zeros((len(r), 3)); d[:, 0] = r
    save("gadget", d, F, Fex, dict(code="Gadget-4 TreePM", pmgrid=512, eps_mpc=0.05, ErrTolForceAcc=0.005, exact="direct summation + Ewald"))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())                                 # Computer Modern text + math (house style, 2026-11-19)
    plt.rcParams.update({"axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2})
    RED = "#c8102e"
    # same codes, greys and dash styles as codes_Tk_rk_matched (plot_codes_tk_rk.py)
    # ours = the production C = 512 tile (its far-field window sets the error beyond ~30 cells: 1.1e-3 at C = 128, 5.5e-4 at 256, 3.8e-4
    # at 512, median at 30-80 cells); Gadget-4 TreePM = the N-body reference (light grey, solid)
    # ours = the production kernel (the CIC-compensated variant was rejected 2026-11-19: ringing and force error far larger; set
    # FA_SHOW_CICC=1 to overlay it as a thin red dashed line)
    CODES = [("Ours", "ours_c512", None, "-")] + ([("Ours, CIC-compensated", "ours_sr_cicc1", "R", (0, (5, 2.5)))]
                                                  if os.environ.get("FA_SHOW_CICC") == "1" else []) + [("DISCO-DJ", "discodj", 0.15, (0, (9, 3))),
             ("JaxPM", "jaxpm", 0.35, (0, (4.5, 2.5))), ("pmwd", "pmwd", 0.50, (0, (1.6, 1.8))),
             ("Gadget-4 TreePM", "gadget", "0.65", "-")]               # light grey solid, as the reference lines of the T(k) figures
    edges = onp.geomspace(RMIN, RMAX, 81)
    rc = onp.sqrt(edges[1:] * edges[:-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.6), dpi=300, gridspec_kw=dict(wspace=0.36))
    summ = {}
    for lab, tag, grey, ls in CODES[::-1]:
        f = ARR / f"force_accuracy_{tag}.npz"
        if not f.exists():
            print("missing", f); continue
        z = onp.load(f)
        d, F, Fe = z["d"], z["F"], z["Fex"]
        r = onp.linalg.norm(d, axis=-1)
        rad = (F * Fe).sum(-1) / (Fe ** 2).sum(-1)
        err = onp.linalg.norm(F - Fe, axis=-1) / onp.linalg.norm(Fe, axis=-1)
        idx = onp.digitize(r, edges) - 1
        q = lambda v, p: onp.array([onp.percentile(v[idx == b], p) if (idx == b).any() else onp.nan for b in range(len(rc))])
        col = RED if grey in (None, "R") else str(grey)
        lw = 2.6 if grey is None else (1.2 if grey == "0.65" else (1.3 if grey == "R" else 1.7))
        zo = 5 if grey is None else 3
        # spread (16-84%) as a band and the mean as dots, for every code (user, 2026-11-19: "also add the spread and the mean")
        mean = lambda v: onp.array([v[idx == b].mean() if (idx == b).any() else onp.nan for b in range(len(rc))])
        ba = 0.15 if grey is None else 0.10
        if grey != "R":
            a1.fill_between(rc, q(rad, 16), q(rad, 84), color=col, alpha=ba, lw=0, zorder=2)
            a2.fill_between(rc, q(err, 16), q(err, 84), color=col, alpha=ba, lw=0, zorder=2)
        # curves = the MEAN per bin (user, 2026-11-19: "plot curves as the mean"); band = 16-84%
        a1.semilogx(rc, mean(rad), color=col, ls=ls, lw=lw, zorder=zo, label=lab)
        a2.loglog(rc, mean(err), color=col, ls=ls, lw=lw, zorder=zo, label=lab)
        summ[tag] = dict(r=rc.tolist(), rad_median=q(rad, 50).tolist(), rad_mean=mean(rad).tolist(), rad_16=q(rad, 16).tolist(),
                         rad_84=q(rad, 84).tolist(), err_median=q(err, 50).tolist(), err_mean=mean(err).tolist(),
                         err_16=q(err, 16).tolist(), err_84=q(err, 84).tolist())
    for v, s_, a_ in ((1.0, "-", 0.35), (1.01, "--", 0.6), (0.99, "--", 0.6)):
        a1.axhline(v, color="k" if v == 1 else "grey", ls=s_, alpha=a_, lw=0.8 if v == 1 else 0.6)
    for v in (1e-2, 1e-3):
        a2.axhline(v, color="grey", ls="--", alpha=0.6, lw=0.6)
    for ax in (a1, a2):
        ax.set_xlim(0.1, RMAX); ax.set_box_aspect(1)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(r"$r \;/\; \Delta x$" + "    " + r"($\Delta x = 1.95\,h^{-1}$Mpc)", fontsize=13)
    a1.set_ylim(0.0, 1.12); a1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_ylabel(r"$F_{\mathrm{radial}}\,/\,F_{\mathrm{Newton}}$")
    a2.set_ylim(1e-4, 2.0)
    a2.set_ylabel(r"$|\mathbf{F} - \mathbf{F}_{\mathrm{Newton}}|\,/\,|\mathbf{F}_{\mathrm{Newton}}|$")
    a1.set_title("Radial force (mean, 16-84%)", loc="left", fontsize=11)
    a2.set_title("Force error (mean, 16-84%)", loc="left", fontsize=11)
    a2.set_ylim(1e-7, 2.0)
    hs, ls_ = a2.get_legend_handles_labels()
    order = [ls_.index(c[0]) for c in CODES if c[0] in ls_]
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs_ = [hs[i] for i in order] + [Patch(facecolor="0.3", alpha=0.15, lw=0)]
    lb_ = [ls_[i] for i in order] + ["16-84%"]
    leg = a2.legend(hs_, lb_, loc="lower right", frameon=False, fontsize=9, handlelength=3.0)
    leg._legend_box.align = "left"
    a1.text(0.96, 0.04, "1x mesh, CIC; one point mass\nexact: Newton / Ewald / direct sum",
            transform=a1.transAxes, ha="right", va="bottom", fontsize=8.5, linespacing=1.4)
    odir = REPO / "code-comp"
    for ext in ("pdf", "png"):
        plt.savefig(odir / f"force_accuracy_codes.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=300)
    (OUT / "force_accuracy_codes.json").write_text(json.dumps(summ, indent=1))
    print("saved", odir / "force_accuracy_codes.{pdf,png}")


if __name__ == "__main__":
    if MODE == "ours":
        run_ours()
    elif MODE in ("pmwd", "jaxpm", "discodj"):
        run_periodic(MODE)
    elif MODE == "gadget":
        run_gadget()
    elif MODE == "plot":
        plot()
