"""SAMPLING_RESULTS.md 9.15 (user, 2026-10-23): Omega_m from the galaxy POWER SPECTRUM ALONE, by simulation, on exactly the
forward and mock of the field-level S3 chains (slurm/omega_periodic_s3_1node.sbatch): same box, tracer, FoG kernel, TSC, noise
model, mock realisation. Omega_m enters through the ICs (P_lin shape at fixed sigma_8) and the dynamics; everything else fixed.

Summary: the redshift-space monopole and quadrupole (LOS = the harness's axis 2) of delta = d / mean(d) - 1, where d is the
galaxy field plus the harness's white noise of variance 1 / (n_bar dx^3) per cell -- computed identically for the mock
(Posterior().data) and the simulations. Bins of width k_f from k_f to K_MAX (0.4: the reach of the level-2 field likelihood).

Likelihood (a Gaussian SYNTHETIC likelihood): mean mu(Omega_m) per bin = a cubic polynomial in Omega_m fitted to every
simulation; covariance pooled from all simulations' residuals about mu, Hartlap-corrected; posterior on a fine grid under the
chains' prior U[0.1, 0.7]. Calibration: each of N_HOLD held-out simulations (not used in mu or C) as pseudo-data -> the rank of
its true Omega_m in its posterior (uniform if calibrated) and the 68 / 95% coverage.

    OM_... python omega_pk_sbi.py sims WORKER N_WORKERS     (GPU; round-robin over the (Omega_m, seed) design)
    OM_... python omega_pk_sbi.py analyze [TAG]              (CPU)  -> results/omega_pk_sbi_<TAG>.{json,png}"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

OUT = Path(os.environ.get("PK_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/omega_pk_sbi_per128s3x"))
RES_DIR = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
OMS = onp.round(onp.linspace(0.10, 0.70, 25), 4)
NSEED = int(os.environ.get("PK_NSEED", 32))
K_MAX = float(os.environ.get("PK_KMAX", 0.4))
log = lambda *a: print(*a, flush=True)


def multipoles(d, box, kmax, los=2):
    """P_0, P_2 of delta = d / mean(d) - 1 in shells of width k_f (rfft, half-plane weights)."""
    n = d.shape[0]
    dl = d / d.mean() - 1.0
    F = onp.fft.rfftn(dl)
    kf = 2 * onp.pi / box
    k1 = onp.fft.fftfreq(n, 1.0 / n) * kf; k3 = onp.fft.rfftfreq(n, 1.0 / n) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij", sparse=True)
    km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    mu = onp.where(km > 0, [kx, ky, kz][los] / onp.where(km > 0, km, 1.0), 0.0)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0
    if n % 2 == 0:
        w[..., -1] = 1.0
    edges = kf * (onp.arange(1, int(kmax / kf) + 2) - 0.5)
    ib = onp.digitize(km, edges) - 1; ok = (ib >= 0) & (ib < len(edges) - 1)
    P = onp.abs(F) ** 2 * box ** 3 / n ** 6
    nb = len(edges) - 1
    cnt = onp.bincount(ib[ok], w[ok], nb)
    P0 = onp.bincount(ib[ok], (w * P)[ok], nb) / cnt
    L2 = 0.5 * (3 * mu ** 2 - 1)
    P2 = 5 * onp.bincount(ib[ok], (w * P * L2)[ok], nb) / cnt
    kc = onp.bincount(ib[ok], (w * km)[ok], nb) / cnt
    return kc, P0, P2, cnt


def sims(worker, nw):
    sys.argv = sys.argv[:1]
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import omega_hmc_open as OH
    assert OH.TRACER == "s3" and OH.NC == OH.RES, "the S3 periodic configuration of the field-level chains"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    PO = OH.Posterior()
    if worker == 0 and not (OUT / "data.npz").exists():
        kc, P0, P2, cnt = multipoles(onp.asarray(PO.data, onp.float64), OH.BOX, K_MAX)
        onp.savez(OUT / "data.npz", k=kc, P0=P0, P2=P2, modes=cnt, om_true=OH.OM_TRUE, box=OH.BOX, res=OH.RES)
        log(f"[sbi] mock summary saved ({len(kc)} bins to k {kc[-1]:.3f})")
    sig = 1.0 / onp.sqrt(OH.N_BAR * OH.DX ** 3)
    design = [(om, sd) for sd in range(NSEED) for om in OMS]
    for i, (om, sd) in enumerate(design):
        if i % nw != worker:
            continue
        f = OUT / f"sim_om{om:.4f}_s{sd:03d}.npz"
        if f.exists():
            continue
        p = OH.pack(float(om))
        s = jnp.asarray(onp.random.default_rng(10_000 + sd).standard_normal(OH.SHAPE))
        g = onp.asarray(PO.galaxy(s, p["sqrt_var"], p["vfac"], p["tab"]), onp.float64)
        d = g + onp.random.default_rng(20_000 + sd).standard_normal(g.shape) * sig
        kc, P0, P2, cnt = multipoles(d, OH.BOX, K_MAX)
        if i < nw:                               # absolute check on each worker's first simulation (CLAUDE.md READ FIRST)
            dg = g / g.mean() - 1
            log(f"[sbi] w{worker} om {om} seed {sd}: galaxy mean {g.mean():.3f} sigma(delta) {dg.std():.3f} "
                f"skew {((dg - dg.mean()) ** 3).mean() / dg.std() ** 3:+.2f} max {dg.max():.1f}")
        tmp = f.with_suffix(".tmp.npz")
        onp.savez(tmp, k=kc, P0=P0, P2=P2, om=om, seed=sd)
        os.replace(tmp, f)
        if i % (10 * nw) == worker:
            log(f"[sbi] w{worker}: {i + 1}/{len(design)} (om {om}, seed {sd})  ({time.time() - t0:.0f}s)")
    log(f"[sbi] w{worker} done ({time.time() - t0:.0f}s)")


def analyze(tag="per128s3x"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = onp.load(OUT / "data.npz")
    files = sorted(OUT.glob("sim_om*_s*.npz"))
    rows = [onp.load(f) for f in files if not f.name.endswith(".tmp.npz")]
    om = onp.array([float(r["om"]) for r in rows]); sd = onp.array([int(r["seed"]) for r in rows])
    X02 = onp.array([onp.concatenate([r["P0"], r["P2"]]) for r in rows])
    nb = len(D["k"])
    n_hold = int(os.environ.get("PK_NHOLD", 4))
    hold = sd >= NSEED - n_hold                  # the last seeds at every Omega_m: calibration pseudo-data
    rec = dict(tag=tag, n_sims=len(rows), n_train=int((~hold).sum()), n_hold=int(hold.sum()), k=D["k"].tolist(),
               om_true=float(D["om_true"]), k_max=K_MAX, prior=[0.1, 0.7])
    grid = onp.linspace(0.1, 0.7, 1201)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, cols, colr in (("P0", slice(0, nb), "#2a78d6"), ("P0+P2", slice(0, 2 * nb), "#eb6834")):
        X = X02[:, cols]
        tr = ~hold
        V = onp.vander(om[tr], 4)                # cubic in Omega_m
        coef, *_ = onp.linalg.lstsq(V, X[tr], rcond=None)
        mu = lambda o: onp.vander(onp.atleast_1d(o), 4) @ coef
        Rr = X[tr] - mu(om[tr]); n, p = Rr.shape
        C = Rr.T @ Rr / (n - 4)
        h = (n - p - 2) / (n - 1)                # Hartlap
        Ci = h * onp.linalg.inv(C)
        Mg = mu(grid)

        def post(x):
            r = x[None, :] - Mg
            ll = -0.5 * onp.einsum("gi,ij,gj->g", r, Ci, r)
            pp = onp.exp(ll - ll.max()); return pp / onp.trapezoid(pp, grid)
        pd = post(onp.concatenate([D["P0"], D["P2"]])[cols])
        m = onp.trapezoid(grid * pd, grid); s = onp.sqrt(onp.trapezoid((grid - m) ** 2 * pd, grid))
        cdf = onp.cumsum(pd) / onp.sum(pd)
        q = [float(onp.interp(v, cdf, grid)) for v in (0.16, 0.5, 0.84, 0.025, 0.975)]
        # calibration on the held-out simulations (prior-interior Omega_m only: a grid edge truncates the posterior)
        ranks, c68, c95 = [], [], []
        for i in onp.nonzero(hold & (om > 0.12) & (om < 0.68))[0]:
            pi = post(X[i]); ci = onp.cumsum(pi) / pi.sum()
            u = float(onp.interp(om[i], grid, ci)); ranks.append(u)
            c68.append(0.16 <= u <= 0.84); c95.append(0.025 <= u <= 0.975)
        rec[name] = dict(mean=float(m), sd=float(s), median=q[1], q16=q[0], q84=q[2], q025=q[3], q975=q[4],
                         hartlap=float(h), n_dim=int(p), cover68=float(onp.mean(c68)), cover95=float(onp.mean(c95)),
                         n_cal=len(ranks), ranks=ranks)
        log(f"[sbi] {name:6s} ({p} dims): Omega_m = {m:.4f} +- {s:.4f} (median {q[1]:.4f}, 68% [{q[0]:.4f}, {q[2]:.4f}]); "
            f"truth {float(D['om_true'])}; calibration on {len(ranks)} held-out sims: 68% coverage {onp.mean(c68):.2f}, "
            f"95% {onp.mean(c95):.2f}")
        axs[0].plot(grid, pd, color=colr, lw=2, label=f"{name}: {m:.3f} +- {s:.3f}")
        axs[2].hist(ranks, bins=10, range=(0, 1), histtype="step", lw=2, color=colr, label=f"{name} (n {len(ranks)})")
        if name == "P0":
            k = D["k"]
            for o_, c_ in ((0.2, "0.7"), (0.3175, "0.35"), (0.45, "0.0")):
                axs[1].plot(k, k * mu(o_)[0, :nb], color=c_, lw=1.2, label=f"mean, Omega_m {o_}")
            axs[1].plot(k, k * D["P0"], "o", color=colr, ms=4, label="mock")
    axs[0].axvline(float(D["om_true"]), color="k", ls="--", lw=1, label="truth")
    axs[0].set_xlabel(r"$\Omega_m$"); axs[0].set_ylabel("posterior"); axs[0].legend(frameon=False, fontsize=8.5)
    axs[1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); axs[1].set_ylabel(r"$k P_0(k)$"); axs[1].legend(frameon=False, fontsize=8)
    axs[2].set_xlabel("rank of the true Omega_m in its posterior (uniform = calibrated)"); axs[2].legend(frameon=False, fontsize=8.5)
    for a in axs:
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Omega_m from the galaxy power spectrum alone (Gaussian synthetic likelihood; {rec['n_train']} training sims, "
                 f"k <= {K_MAX}); same S3 forward and mock as the field-level chains", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / f"omega_pk_sbi_{tag}.png", dpi=150)
    (RES_DIR / f"omega_pk_sbi_{tag}.json").write_text(json.dumps(rec, indent=1))
    log(f"[sbi] -> {FIG / f'omega_pk_sbi_{tag}.png'}")


def analyze2(tag="per128s3x"):
    """9.15 v2, after the v1 calibration failed (68% coverage 0.33-0.50): the summaries' variance changes ~10x over the prior,
    the cubic mean misfits by up to 9 sem, and the bins are heavy-tailed (excess kurtosis 4-14). Two likelihoods, both
    calibrated on held-out simulations (the last PK_NHOLD seeds at every Omega_m):
      A  Omega_m-DEPENDENT Gaussian on (log P0, P2): per grid node the sample mean and the covariance shrunk to its diagonal
         (OAS), Hartlap-corrected, both interpolated linearly between nodes (a convex mix stays positive definite); log det
         included.
      B  MOPED score compression at the FIDUCIAL Omega_m (the truth's 0.3175; node mean / covariance there, dmu/dOm from the
         neighbouring nodes) to ONE number t, whose distribution per node is a Gaussian KDE (Silverman bandwidth) -- no
         Gaussianity assumed; log L interpolated with a cubic spline between nodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicSpline
    from scipy.stats import gaussian_kde
    D = onp.load(OUT / "data.npz")
    rows = [onp.load(f) for f in sorted(OUT.glob("sim_om*_s*.npz")) if not f.name.endswith(".tmp.npz")]
    om = onp.array([float(r["om"]) for r in rows]); sd = onp.array([int(r["seed"]) for r in rows])
    nseed = sd.max() + 1
    feat = lambda P0, P2: onp.concatenate([onp.log(P0), P2])
    X = onp.array([feat(r["P0"], r["P2"]) for r in rows]); x_obs = feat(D["P0"], D["P2"])
    nb = len(D["k"]); n_hold = int(os.environ.get("PK_NHOLD", 8))
    hold = sd >= nseed - n_hold
    nodes = onp.unique(om)
    grid = onp.linspace(nodes[0], nodes[-1], 1201)
    om_t = float(D["om_true"])
    rec = dict(tag=tag, version=2, n_sims=len(rows), seeds_per_node=int(nseed), n_hold_per_node=n_hold, k=D["k"].tolist(),
               om_true=om_t, k_max=K_MAX)

    def oas(Z):
        n, p = Z.shape
        S = onp.cov(Z, rowvar=False)
        mu = onp.trace(S) / p; tr2 = onp.trace(S @ S); trs2 = onp.trace(S) ** 2
        rho = min(1.0, ((1 - 2 / p) * tr2 + trs2) / ((n + 1 - 2 / p) * (tr2 - trs2 / p)))
        T = onp.diag(onp.diag(S))
        return (1 - rho) * S + rho * T, rho

    out = {}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, cols, colr in (("P0", slice(0, nb), "#2a78d6"), ("P0+P2", slice(0, 2 * nb), "#eb6834")):
        Xc, xo = X[:, cols], x_obs[cols]
        MU, CI, LD, RHO = [], [], [], []
        for o in nodes:
            Z = Xc[(om == o) & ~hold]
            C, rho = oas(Z); n, p = Z.shape
            h = (n - p - 2) / (n - 1)
            MU.append(Z.mean(0)); CI.append(h * onp.linalg.inv(C)); LD.append(onp.linalg.slogdet(C)[1]); RHO.append(rho)
        MU, CI, LD = onp.array(MU), onp.array(CI), onp.array(LD)

        def logL_A(x):
            r = x[None, :] - MU
            ll_nodes = -0.5 * onp.einsum("gi,gij,gj->g", r, CI, r) - 0.5 * LD
            return CubicSpline(nodes, ll_nodes)(grid)
        # B: MOPED at the fiducial node
        i_f = int(onp.argmin(onp.abs(nodes - om_t)))
        dmu = (MU[i_f + 1] - MU[i_f - 1]) / (nodes[i_f + 1] - nodes[i_f - 1])
        bvec = CI[i_f] @ dmu
        T_tr = {o: (Xc[(om == o) & ~hold] - MU[i_f]) @ bvec for o in nodes}
        kdes = {o: gaussian_kde(T_tr[o]) for o in nodes}

        def logL_B(x):
            t = float((x - MU[i_f]) @ bvec)
            return CubicSpline(nodes, onp.log(onp.array([max(float(kdes[o](t)[0]), 1e-300) for o in nodes])))(grid)

        def summarise(ll):
            pp = onp.exp(ll - ll.max()); pp /= onp.trapezoid(pp, grid)
            m = onp.trapezoid(grid * pp, grid); s_ = onp.sqrt(onp.trapezoid((grid - m) ** 2 * pp, grid))
            cdf = onp.cumsum(pp) / pp.sum()
            return pp, m, s_, cdf
        for meth, fn, ls in (("A_gauss_omdep", logL_A, "-"), ("B_moped_kde", logL_B, "--")):
            pp, m, s_, cdf = summarise(fn(xo))
            q = [float(onp.interp(v, cdf, grid)) for v in (0.16, 0.5, 0.84)]
            ranks, c68, c95 = [], [], []
            for i in onp.nonzero(hold & (om > nodes[1]) & (om < nodes[-2]))[0]:
                _, _, _, ci = summarise(fn(Xc[i]))
                u = float(onp.interp(om[i], grid, ci)); ranks.append(u)
                c68.append(0.16 <= u <= 0.84); c95.append(0.025 <= u <= 0.975)
            key = f"{name}/{meth}"
            out[key] = dict(mean=float(m), sd=float(s_), median=q[1], q16=q[0], q84=q[2], cover68=float(onp.mean(c68)),
                            cover95=float(onp.mean(c95)), n_cal=len(ranks), ranks=ranks)
            log(f"[sbi2] {key:22s}: Omega_m = {m:.4f} +- {s_:.4f} (68% [{q[0]:.4f}, {q[2]:.4f}]); truth {om_t}; calibration "
                f"({len(ranks)} held-out): 68% {onp.mean(c68):.2f}, 95% {onp.mean(c95):.2f}")
            axs[0].plot(grid, pp, color=colr, ls=ls, lw=2, label=f"{name}, {meth.split('_')[0]}: {m:.3f} +- {s_:.3f}")
            axs[2].hist(ranks, bins=10, range=(0, 1), histtype="step", lw=2, color=colr, ls=ls, label=f"{name}, {meth.split('_')[0]}")
        rec[f"{name}/oas_shrinkage"] = [float(v) for v in RHO]
        if name == "P0":
            sdv = onp.array([Xc[(om == o) & ~hold].std(0, ddof=1) for o in nodes])
            for j, c_ in zip((1, 5, 10, 14), ("0.75", "0.55", "0.35", "0.0")):
                axs[1].plot(nodes, sdv[:, j], color=c_, lw=1.6, label=f"k = {D['k'][j]:.2f}")
    rec["results"] = out
    axs[0].axvline(om_t, color="k", ls=":", lw=1.2, label="truth")
    axs[0].set_xlabel(r"$\Omega_m$"); axs[0].set_ylabel("posterior"); axs[0].legend(frameon=False, fontsize=8)
    axs[1].set_xlabel(r"$\Omega_m$"); axs[1].set_ylabel(r"sd of $\log P_0$ over simulations"); axs[1].legend(frameon=False, fontsize=8)
    axs[1].set_title("why one pooled covariance fails", fontsize=9.5)
    axs[2].set_xlabel("rank of the true Omega_m in its posterior (flat = calibrated)"); axs[2].legend(frameon=False, fontsize=8)
    for a in axs:
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Omega_m from the galaxy power spectrum alone, v2 ({int(nseed)} sims per Omega_m node, {n_hold} held out; "
                 f"A: Omega_m-dependent Gaussian on (log P0, P2); B: MOPED + KDE)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / f"omega_pk_sbi_v2_{tag}.png", dpi=150)
    (RES_DIR / f"omega_pk_sbi_v2_{tag}.json").write_text(json.dumps(rec, indent=1))
    log(f"[sbi2] -> {FIG / f'omega_pk_sbi_v2_{tag}.png'}")


if __name__ == "__main__":
    if sys.argv[1] == "sims":
        sims(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "analyze2":
        analyze2(*(sys.argv[2:3]))
    else:
        analyze(*(sys.argv[2:3]))
