"""Score compression + simulation-based inference (user, 2026-11-11: "Attempt A on a box with much lower resolution, cheap forward").

The MUSE ingredients (phase MAP at a fixed theta, the score there; cosmo3_muse.py runc / rune) used as a COMPRESSION instead of an estimating
equation: for simulations drawn over the theta PRIOR (phases, noise and theta all redrawn), t = dU/dp at the phase MAP of U(s, p0, d), with p0 ONE
fixed fiducial point and the MAP ONE fixed procedure (cold start s = 0, a fixed number of L-BFGS iterations). The posterior p(theta | t(d)) is then
fitted to the (theta, t) pairs. No H, no J, no theta iteration, no sampling of the phase-theta ridge; a truncated or non-Gaussian theta posterior is
handled by the fit; the compression may use a CHEAPER model than the simulator (only optimality is lost, not validity), so the MAP need not be
converged nor run on the full forward.

    SB_RUN=name SB_WORKER=k SB_NW=n python cosmo3_sbi_score.py gen     # simulate at prior draws -> $RUN/sim_{i}.npz (data float32, p)
    SB_RUN=name SB_WORKER=k SB_NW=n python cosmo3_sbi_score.py comp    # compress every sim of SB_SRC (default: this run) -> $RUN/t_{i}.npz
    ... python cosmo3_sbi_score.py both                                  # gen + comp in one process (same model)
env: SB_N (number of simulations), SB_P0 (7 numbers: omega_m, lnA, h, c_delta, c_delta2, c_s2, c_lap; default the truth + OM_BM_MU), SB_LO / SB_HI
     (uniform prior box on the 4 free parameters), SB_CHECK "20,40,80" (L-BFGS iterations at which the score is recorded; the last is the MAP's
     length), SB_SRC (run whose simulations to compress: a different OM_NP / OM_RES than this process = cross-fidelity compression), SB_SAVE_S=1
     (keep the MAPs), SB_RESTART (cold iterations before a fresh L-BFGS of SB_CHECK iterations), SB_I0 (first index to touch), SB_PROP (npz mean, cov: draw theta from this Gaussian inside the box, not uniformly), SB_WARM (run whose MAPs to start from: the simulation-quality anneal), SB_SEED0.
Environment as cosmo3_muse.py (cosmo3_muse_env.sh + OM_LIK_KMASK). Analysis: cosmo3_sbi_score_fit.py.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1] if len(sys.argv) > 1 else "both"
sys.argv = sys.argv[:1]
os.environ.setdefault("OM_PARAM", "whitened")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import cosmo3 as C3                                    # noqa: E402
from hyppm.inference import joint_shear as JS        # noqa: E402

M = C3.M; log = M.log; t0 = time.time()
PO = M.Posterior(); T3 = C3.Theta3()
assert M.BIAS_MARG and os.environ.get("OM_BM_MEAN1") == "1" and M.BM_FIX == [0] and M.NOISE_SHAPE is None and PO.Tk is not None, "HEFT mean-1 form, white noise, OM_LIK_KMASK"
GCH, SPF = M.GALAXY_CH, M.SPLIT_FIXED
BMU = onp.asarray(M.BM_MU)[M.BM_FREE]
TH_TRUE = onp.asarray(T3.theta_of(M.OM_TRUE))
RUN = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_{os.environ['SB_RUN']}"); RUN.mkdir(parents=True, exist_ok=True)
SRC = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_{os.environ.get('SB_SRC', os.environ['SB_RUN'])}")
K, NW, N = int(os.environ.get("SB_WORKER", 0)), int(os.environ.get("SB_NW", 1)), int(os.environ.get("SB_N", 64))
P0 = onp.array([float(v) for v in os.environ["SB_P0"].split(",")]) if os.environ.get("SB_P0") else onp.r_[TH_TRUE, BMU]
LO = onp.array([float(v) for v in os.environ.get("SB_LO", "0.115,2.6,0.56,1.0").split(",")])
HI = onp.array([float(v) for v in os.environ.get("SB_HI", "0.175,3.5,0.80,1.45").split(",")])
CHECK = [int(v) for v in os.environ.get("SB_CHECK", "20,40,80").split(",")]
NUIS = [float(v) for v in os.environ["SB_NOISE_NUIS"].split(",")] if os.environ.get("SB_NOISE_NUIS") else None; CNUIS = [float(v) for v in os.environ["SB_COEF_NUIS"].split(",")] if os.environ.get("SB_COEF_NUIS") else None; UID = f"{os.uname().nodename}_{os.getpid()}"; SEED0 = int(os.environ.get("SB_SEED0", 50000)); RESTART = int(os.environ.get("SB_RESTART", 0)); PROP = onp.load(os.environ["SB_PROP"]) if os.environ.get("SB_PROP") else None; I0 = int(os.environ.get("SB_I0", 0)); end_t = float(os.environ.get("OM_END_TIME", 1e18))
KMG = M.kgrid(); KC = float(os.environ["OM_LIK_KMASK"]); TK = PO.Tk
Mk = jnp.asarray(1.0 + onp.load(M.FISHER_FILE) * (KMG <= KC)); pre = lambda gx, gt: (JS.kfilter(gx, 1.0 / Mk, M.SHAPE), gt)


def Uc(s, p, d, Tk):                                   # cosmo3_muse.py runc: explicit chi^2 at fixed coefficients, whitened phases
    th, c = p[:3], p[3:]; Sv, vf, tb = T3.pack(th); G = GCH(s, Sv, vf, tb)
    A, B, C = M.BIAS_NORMAL_TK(G, d, Tk)
    return 0.5 * jnp.sum(s * s) + 0.5 * (C - 2 * c @ B + c @ A @ c)


vgc = jax.jit(jax.value_and_grad(Uc, argnums=(0, 1)))
gpc = jax.jit(jax.value_and_grad(Uc, argnums=1))


def prior_draw(i):
    """Simulation i's parameters: the 4 free ones uniform in the box, the held coefficients at P0 (deterministic in i, worker-independent)."""
    rng = onp.random.default_rng(SEED0 + 7 * i + 1); p = P0.copy()
    if PROP is None:
        p[:4] = LO + (HI - LO) * rng.uniform(size=4)
    else:                                               # targeted round (SB_PROP = npz with mean, cov): Gaussian proposal truncated to the prior box;
        while True:                                     # the fit weights each simulation by prior / proposal = 1 / q(theta)
            if "rad" in PROP.files:                     # UNIFORM inside the ellipsoid (th - mean)^T cov^-1 (th - mean) <= rad^2: the truncated prior, weights 1
                v = rng.standard_normal(4); th = PROP["mean"] + onp.linalg.cholesky(PROP["cov"]) @ (float(PROP["rad"]) * rng.uniform() ** 0.25 * v / onp.linalg.norm(v))
            else:
                th = rng.multivariate_normal(PROP["mean"], PROP["cov"])
            if ((th > LO) & (th < HI)).all():
                break
        p[:4] = th
    if CNUIS:                                           # held HEFT coefficients (c_delta2, c_s2, c_lap) as nuisances: uniform within +- CNUIS of P0 (own stream)
        p[4:7] = P0[4:7] + onp.array(CNUIS) * (2 * onp.random.default_rng(SEED0 + 7 * i + 3).uniform(size=3) - 1)
    return p


def noise_nuis(i):
    """SB_NOISE_NUIS = "a_lo,a_hi,b_lo,b_hi": simulation i's noise power = a (1 + b (k / 0.3)^2) / N_BAR, (a, b) uniform (own random stream, so theta is unchanged)."""
    u = onp.random.default_rng(SEED0 + 7 * i + 2).uniform(size=2); return NUIS[0] + (NUIS[1] - NUIS[0]) * u[0], NUIS[2] + (NUIS[3] - NUIS[2]) * u[1]


def sim_at(seed, p, nn=None):                                   # cosmo3_muse.py sim_at (phases, noise from the seed; coefficients = p[3:])
    rng = onp.random.default_rng(seed); s = jnp.asarray(rng.standard_normal(M.SHAPE))
    Sv, vf, tb = T3.pack(jnp.asarray(p[:3])); G = GCH(s, Sv, vf, tb); Gf, dd = SPF(G, jnp.zeros(M.SHAPE))
    n = rng.standard_normal(M.SHAPE) / onp.sqrt(M.N_BAR * M.DX ** 3)
    if nn is not None:                                  # coloured stochasticity (nuisance): power a (1 + b (k / 0.3)^2) / N_BAR
        n = onp.fft.irfftn(onp.fft.rfftn(n) * onp.sqrt(nn[0] * (1 + nn[1] * (onp.asarray(KMG) / 0.3) ** 2)), s=M.SHAPE)
    n = jnp.asarray(n)
    return -dd + jnp.tensordot(jnp.asarray(p[3:]), Gf, 1) + n, s


def pk_summary(d):
    """Band powers of the data to the cut (width 2 k_f): the P(k)-only compression of the same field, for the comparison fit."""
    D = onp.fft.rfftn(onp.asarray(d)); kf = 2 * onp.pi / M.BOX; mu = onp.abs(2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX))[None, None, :] / onp.where(KMG > 0, KMG, 1.0)   # LOS = axis 2 (omega_hmc_open.LOS)
    P = onp.abs(D) ** 2; w = onp.broadcast_to(onp.where(onp.arange(D.shape[-1])[None, None, :] % (M.RES // 2) == 0, 1.0, 2.0), D.shape); mu = onp.broadcast_to(mu, D.shape)
    edges = onp.arange(kf, KC + 1e-9, 2 * kf); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (KMG > a) & (KMG <= b); L2 = 0.5 * (3 * mu[m] ** 2 - 1)
        out += [float((w[m] * P[m]).sum() / w[m].sum()), float(5 * (w[m] * P[m] * L2).sum() / w[m].sum())]
    return onp.array(out) * (M.BOX ** 3 / M.RES ** 6)


def compress(d, s0=None, CHECK=CHECK):
    pj = jnp.asarray(P0); x = jnp.zeros(M.SHAPE) if s0 is None else s0; rec = {}

    def fg(x_, _t):
        u, (gs, _gp) = vgc(x_, pj, d, TK); return float(u), gs, onp.zeros(1)

    def cb(k_, x_, f_):
        if k_ in CHECK:
            u, (_gs, gp) = vgc(x_, pj, d, TK); rec[k_] = (float(u), onp.asarray(gp)[:4], float(jnp.mean(x_ * x_)))
    if 0 in CHECK:
        u, (_gs, gp) = vgc(x, pj, d, TK); rec[0] = (float(u), onp.asarray(gp)[:4], float(jnp.mean(x * x)))
    n_it = max(CHECK)
    if n_it > 0:
        x, _t, _f, _tr = JS.lbfgs(fg, x, onp.zeros(1), pre, n_it, move_theta=False, log=None, callback=cb)
    return x, rec


log(f"[sbi] {MODE} worker {K}/{NW}: N {N}, RES {M.RES}, box {M.BOX}, NP {M.SPLIT_NP}, k_cut {KC}; P0 {onp.round(P0, 4)}; prior box {LO} .. {HI}; checkpoints {CHECK}; "
    f"src {SRC.name} -> {RUN.name}  ({time.time() - t0:.0f}s)")
for i in range(K, N, NW):
    if time.time() > end_t:
        break
    if i < I0:
        continue
    fs, ft = SRC / f"sim_{i:05d}.npz", RUN / f"t_{i:05d}.npz"
    if MODE in ("gen", "both") and not fs.exists():
        t1 = time.time(); p = prior_draw(i); nn = noise_nuis(i) if NUIS else None; d, s = sim_at(SEED0 + 7 * i, p, nn); d = onp.asarray(d)
        if i == K:                                      # ABSOLUTE CHECK (CLAUDE.md READ FIRST): the first simulation's field against physical values
            log(f"[sbi] ABSOLUTE CHECK sim {i} at p {onp.round(p[:4], 4)} (sigma_8 {float(T3.jit_s8(jnp.asarray(p[:3]))):.4f}): galaxy field mean {d.mean():.4f} sigma {d.std():.3f} "
                f"skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.1f}; noise sigma per cell {1 / onp.sqrt(M.N_BAR * M.DX ** 3):.3f}")
        tmp = RUN / f".sim_{i:05d}_{K}_{UID}.npz"; onp.savez(tmp, d=d.astype(onp.float32), p=p, pk=pk_summary(d), s8=float(T3.jit_s8(jnp.asarray(p[:3]))), nn=onp.array(nn if nn else (1.0, 0.0)), fog_alpha=float(os.environ.get("OM_VIR_ALPHA", "nan"))); os.replace(tmp, fs)
        log(f"[sbi] sim {i} generated in {time.time() - t1:.1f}s")
    _wf = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_{os.environ['SB_WARM']}") / f"s_{i:05d}.npy" if os.environ.get("SB_WARM") else None
    if MODE in ("comp", "both") and fs.exists() and not ft.exists() and (_wf is None or _wf.exists()):
        t1 = time.time(); z = onp.load(fs); d = jnp.asarray(z["d"].astype(onp.float64)); s0 = None
        if os.environ.get("SB_WARM"):
            s0 = jnp.asarray(onp.load(Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_{os.environ['SB_WARM']}") / f"s_{i:05d}.npy").astype(onp.float64))
        if RESTART:                                     # the two-stage procedure of g128_k03 -> g128_k03_d in one process: RESTART cold iterations, the MAP
            x0, _ = compress(d, None, [RESTART])        # rounded to float32 (as saved), then a fresh L-BFGS for the SB_CHECK iterations
            s0 = jnp.asarray(onp.asarray(x0).astype(onp.float32).astype(onp.float64))
        x, rec = compress(d, s0); ks = sorted(rec)
        tmp = RUN / f".t_{i:05d}_{K}_{UID}.npz"
        onp.savez(tmp, p=z["p"], pk=z["pk"], s8=z["s8"], its=onp.array(ks), U=onp.array([rec[k][0] for k in ks]), t=onp.stack([rec[k][1] for k in ks]),
                  s2=onp.array([rec[k][2] for k in ks]), sec=time.time() - t1); os.replace(tmp, ft)
        if os.environ.get("SB_SAVE_S") == "1":
            onp.save(RUN / f"s_{i:05d}.npy", onp.asarray(x).astype(onp.float32))
        log(f"[sbi] sim {i} compressed in {time.time() - t1:.1f}s: " + "; ".join(f"it {k}: U {rec[k][0]:.1f} t {onp.round(rec[k][1], 1)}" for k in ks))
    if MODE == "band" and (RUN / f"s_{i:05d}.npy").exists() and not (RUN / f"b_{i:05d}.npz").exists():
        # band-resolved summary at the SAVED MAP (no new optimisation): the score and chi^2 of each k band of the cut separately (SB_BANDS edges)
        t1 = time.time(); z = onp.load(fs); d = jnp.asarray(z["d"].astype(onp.float64)); x = jnp.asarray(onp.load(RUN / f"s_{i:05d}.npy").astype(onp.float64)); pj = jnp.asarray(P0)
        ed = [float(v) for v in os.environ.get("SB_BANDS", "0,0.1,0.2,0.3").split(",")]; tb, ub = [], []
        for a_, b_ in zip(ed[:-1], ed[1:]):
            Tb = jnp.asarray(((KMG > a_) & (KMG <= b_) | ((KMG == 0) & (a_ == 0))).astype(onp.float64)); u, gp = gpc(x, pj, d, Tb); tb.append(onp.asarray(gp)[:4]); ub.append(float(u))
        X = onp.fft.rfftn(onp.asarray(x)); sb = [float((onp.abs(X[(KMG > a_) & (KMG <= b_)]) ** 2).mean() / x.size) for a_, b_ in zip(ed[:-1], ed[1:])]
        tmp = RUN / f".b_{i:05d}_{K}_{UID}.npz"; onp.savez(tmp, p=z["p"], s8=z["s8"], edges=onp.array(ed), t=onp.stack(tb), U=onp.array(ub) - 0.5 * float(jnp.sum(x * x)), s2=onp.array(sb)); os.replace(tmp, RUN / f"b_{i:05d}.npz")
        if i % 50 == K % 50:
            log(f"[sbi] sim {i} band summary in {time.time() - t1:.1f}s")
log(f"[sbi] worker {K} done  ({time.time() - t0:.0f}s)")
