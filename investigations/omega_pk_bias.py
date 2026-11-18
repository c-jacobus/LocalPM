"""SAMPLING_RESULTS 9.31: Omega_m from the galaxy POWER SPECTRUM alone with the HEFT bias coefficients FREE -- the 9.16 `pkchain`
experiment (phases held at the truth, P0 + P2 likelihood, noise-only covariance at the fiducial, data normalised by the MODEL's
mean) on the split forward, with (Omega_m, c_delta, c_delta2, c_s2, c_lap) sampled and c_1 held at 1 (project default).

Why it is cheap: g = sum_i c_i G_i, so every multipole of the model is a quadratic form in c over the channels' cross-multipoles
P_l,ij(k; Omega_m) (and the mean gbar = c . m). The GPU computes those once per Omega_m node (one channel forward each); the posterior
over (Omega_m, c) is then sampled in numpy (adaptive Metropolis, cross-spectra cubic-interpolated in Omega_m).

    python omega_pk_bias.py build OUT.npz      (GPU: fiducial covariance + cross-multipoles on the Omega_m grid at the true phases)
    python omega_pk_bias.py sample OUT.npz RES.json [prior: wide|phys]
Env as the joint chains (HEFT, split, OM_SEED / OM_NOISE_SEED pick the mock); OM_PKB_GRID (default 0.15:0.70:0.005), OM_PK_KMAX 0.4.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE, OUTF = sys.argv[1], sys.argv[2]
KMAX = float(os.environ.get("OM_PK_KMAX", 0.4))


def bins(RES, BOX, LOS=2):
    kf = 2 * onp.pi / BOX
    k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij")
    km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    mu = onp.where(km > 0, [kx, ky, kz][LOS] / onp.where(km > 0, km, 1.0), 0.0)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    ed = kf * (onp.arange(1, int(KMAX / kf) + 2) - 0.5)
    ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1)
    nb = len(ed) - 1
    cnt = onp.bincount(ib[ok], w[ok], nb)
    L2 = 0.5 * (3 * mu ** 2 - 1)
    return dict(ib=onp.where(ok, ib, nb), w=onp.where(ok, w, 0.0), L2=L2, cnt=cnt, nb=nb, kc=0.5 * (ed[1:] + ed[:-1]),
                mL2=onp.bincount(ib[ok], (w * L2)[ok], nb) / cnt, mL22=onp.bincount(ib[ok], (w * L2 ** 2)[ok], nb) / cnt)


if MODE == "build":
    os.environ.setdefault("OM_BIAS_MARG", "1"); os.environ.setdefault("OM_LIK_GPYR", "2")
    os.environ["OM_PARAM"] = "whitened"            # delta_L = S(Om) s_true: 9.16's convention (phases held, no Fisher needed)
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
    import jax
    import jax.numpy as jnp
    import omega_hmc_open as M
    t0 = time.time()
    PO = M.Posterior()
    B = bins(M.RES, M.BOX, M.LOS)
    ibj, wj, L2j = jnp.asarray(B["ib"]), jnp.asarray(B["w"]), jnp.asarray(B["L2"])
    nb = B["nb"]; norm = M.BOX ** 3 / M.RES ** 6

    @jax.jit
    def cross(G):
        """raw cross-multipoles of the channels (K, ...) : (2, nb, K, K) and their means (K,)."""
        F = jax.vmap(jnp.fft.rfftn)(G)
        K = G.shape[0]
        def one(i, j):
            P = (F[i] * jnp.conj(F[j])).real * norm * wj
            p0 = jax.ops.segment_sum(P.ravel(), ibj.ravel(), nb + 1)[:-1]
            p2 = 5 * jax.ops.segment_sum((P * L2j).ravel(), ibj.ravel(), nb + 1)[:-1]
            return jnp.stack([p0, p2])
        out = jnp.stack([jnp.stack([one(i, j) for j in range(K)], -1) for i in range(K)], -1)   # (2, nb, K, K)
        return out / jnp.asarray(B["cnt"])[None, :, None, None], jnp.mean(G, axis=(1, 2, 3))

    s_true = PO.s_true
    grid = onp.arange(*[float(v) for v in os.environ.get("OM_PKB_GRID", "0.15:0.7001:0.005").split(":")])
    Xs, ms = [], []
    for o in grid:
        p = M.pack(float(o))
        X, m = cross(M.GALAXY_CH(s_true, p["sqrt_var"], p["vfac"], p["tab"]))
        Xs.append(onp.asarray(X)); ms.append(onp.asarray(m))
    M.log(f"[pkb] channel cross-multipoles at {len(grid)} Omega_m nodes ({time.time() - t0:.0f}s)")
    D = PO.data
    Xd, md = cross(D[None])
    # fiducial (noise-free, held truth coefficients) P0 for the noise-only covariance, as pkfid: mean over 16 prior draws at Om_true
    p = M.pack(M.OM_TRUE); c_true = jnp.asarray(M.COEF)
    P0f = []
    for i in range(16):
        z = jnp.asarray(onp.random.default_rng(70_000 + i).standard_normal(M.SHAPE))
        X, m = cross(M.GALAXY_CH(z, p["sqrt_var"], p["vfac"], p["tab"]))
        gm = float(c_true @ m); P0f.append(float(1) * onp.asarray(jnp.einsum("bij,i,j->b", X[0], c_true, c_true)) / gm ** 2)
    P0g = onp.mean(P0f, 0)
    gbar = float(onp.asarray(D).mean()); N = 1.0 / (M.N_BAR * gbar ** 2)
    onp.savez(OUTF, grid=grid, X=onp.array(Xs), m=onp.array(ms), Xd=onp.asarray(Xd)[:, :, 0, 0], md=float(onp.asarray(md)[0]),
              P0g=P0g, N=N, cnt=B["cnt"], mL2=B["mL2"], mL22=B["mL22"], kc=B["kc"], n_bar=M.N_BAR, c_true=onp.asarray(M.COEF),
              om_true=M.OM_TRUE, seed=M.SEED)
    M.log(f"[pkb] fiducial P0g/N first/last bin {P0g[0] / N:.1f} / {P0g[-1] / N:.2f}; saved {OUTF}  ({time.time() - t0:.0f}s)")
    sys.exit(0)

# ============================================================================== sample (numpy)
from scipy.interpolate import CubicSpline  # noqa: E402

z = onp.load(OUTF)
grid, X, m, Xd, md = z["grid"], z["X"], z["m"], z["Xd"], float(z["md"])
n_bar, c_true, OMT = float(z["n_bar"]), z["c_true"], float(z["om_true"])
Mi = z["cnt"] / 2.0
v = 2 * z["P0g"] * z["N"] + z["N"] ** 2
c00, c22, c02 = v / Mi, 25 * v * z["mL22"] / Mi, 5 * v * z["mL2"] / Mi
det = c00 * c22 - c02 ** 2
i00, i22, i02 = c22 / det, c00 / det, -c02 / det
spX = CubicSpline(grid, X, axis=0); spm = CubicSpline(grid, m, axis=0)
FREE = [1, 2, 3, 4]                                       # c_1 held at 1 (project default)
prior = sys.argv[4] if len(sys.argv) > 4 else "wide"
MU = dict(wide=onp.array([1, 0, 0, 0.]), phys=c_true[FREE])[prior]
SD = dict(wide=onp.array([5, 1, 1, 5.]), phys=onp.array([0.2, 0.1, 0.1, 0.5]))[prior]
LO, HI = 0.1, 0.7


def nlp(th, held=False):
    """-ln posterior of th = (Om, c_delta, c_delta2, c_s2, c_lap) (held: c fixed at the truth's, th = (Om,))."""
    om = th[0]
    if not (grid[0] <= om <= grid[-1]):
        return onp.inf
    c = onp.array(c_true, float)
    if not held:
        c[FREE] = th[1:]
    Xo, mo = spX(om), spm(om)
    gm = c @ mo
    if gm <= 0:
        return onp.inf
    P = onp.einsum("lbij,i,j->lb", Xo, c, c) / gm ** 2
    d0, d2 = Xd[0] / gm ** 2, Xd[1] / gm ** 2
    r0, r2 = d0 - 1.0 / (n_bar * gm ** 2) - P[0], d2 - P[1]
    chi = 0.5 * onp.sum(i00 * r0 ** 2 + i22 * r2 ** 2 + 2 * i02 * r0 * r2)
    return chi if held else chi + 0.5 * onp.sum(((th[1:] - MU) / SD) ** 2)


def am_chain(start, n, seed, held=False):
    """adaptive Metropolis (Haario): proposal covariance from the chain's own history after a burn-in."""
    rng = onp.random.default_rng(seed)
    d = len(start); x = onp.array(start, float); f = nlp(x, held)
    C = onp.diag(onp.r_[0.01, 0.02 * onp.ones(d - 1)][:d] ** 2)
    out = onp.empty((n, d)); acc = 0
    for t in range(n):
        if t > 2000 and t % 500 == 0:
            C = onp.cov(out[t // 2:t].T).reshape(d, d) * 2.38 ** 2 / d + 1e-12 * onp.eye(d)
        y = x + rng.multivariate_normal(onp.zeros(d), C)
        fy = nlp(y, held)
        if onp.log(rng.uniform()) < f - fy:
            x, f = y, fy; acc += 1
        out[t] = x
    return out, acc / n


t0 = time.time()
res = dict(prior=prior, mu=MU.tolist(), sd=SD.tolist(), seed=int(z["seed"]), om_true=OMT)
# held coefficients: exact 1-D grid
fine = onp.linspace(grid[0], grid[-1], 2001)
Uh = onp.array([nlp([o], held=True) for o in fine]); ph = onp.exp(-(Uh - Uh.min())); ph /= onp.trapezoid(ph, fine)
mh = onp.trapezoid(fine * ph, fine); sh = onp.sqrt(onp.trapezoid((fine - mh) ** 2 * ph, fine))
res["held"] = dict(mean=mh, sd=sh, chi2_min=2 * float(Uh.min()))
print(f"[pkb] seed {res['seed']}: HELD c (truth) grid posterior Omega_m {mh:.4f} +- {sh:.4f}; chi2 min {2 * Uh.min():.1f}", flush=True)
# free coefficients: 4 adaptive-Metropolis chains from both sides
chains = []
for k, om0 in enumerate((0.20, 0.27, 0.41, 0.55)):
    ch, a = am_chain(onp.r_[om0, MU], 60000, 100 + k)
    chains.append(ch[20000:]); print(f"[pkb]   chain {k} from {om0}: acc {a:.2f}, Omega_m {ch[20000:, 0].mean():.4f} +- {ch[20000:, 0].std():.4f}", flush=True)
allc = onp.concatenate(chains)
w = onp.array([c[:, 0].mean() for c in chains]); B_ = len(chains[0]) * w.var(ddof=1); W_ = onp.mean([c[:, 0].var(ddof=1) for c in chains])
rhat = float(onp.sqrt(((len(chains[0]) - 1) / len(chains[0]) * W_ + B_ / len(chains[0])) / W_))
q = onp.quantile(allc[:, 0], [0.16, 0.5, 0.84])
res["free"] = dict(mean=float(allc[:, 0].mean()), sd=float(allc[:, 0].std()), q16_50_84=q.tolist(), rhat=rhat,
                   c_mean=allc[:, 1:].mean(0).tolist(), c_sd=allc[:, 1:].std(0).tolist(),
                   corr_om_c=[float(onp.corrcoef(allc[:, 0], allc[:, i])[0, 1]) for i in range(1, 5)])
print(f"[pkb] FREE c ({prior} prior): Omega_m {res['free']['mean']:.4f} +- {res['free']['sd']:.4f} (median {q[1]:.4f}, 68% {q[0]:.4f}-{q[2]:.4f}), "
      f"R-hat {rhat:.3f}; c (delta, delta2, s2, lap) {onp.round(allc[:, 1:].mean(0), 3)} +- {onp.round(allc[:, 1:].std(0), 3)} "
      f"(truth {c_true[FREE]}); corr(Om, c) {onp.round(res['free']['corr_om_c'], 2)}  ({time.time() - t0:.0f}s)", flush=True)
res["hist"] = onp.histogram(allc[:, 0], bins=60, range=(LO, HI))[0].tolist()
Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=float))
onp.save(Path(sys.argv[3]).with_suffix(".chains.npy"), onp.array(chains)[:, ::10])
