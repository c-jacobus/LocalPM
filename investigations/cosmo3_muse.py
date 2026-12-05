"""SAMPLING_RESULTS 9.89 (user, 2026-11-06: "we need something simple" instead of the joint (phases, theta) HMC with partial coordinates).

MUSE (Millea & Seljak 2022, arXiv:2112.09354; recommended in 9.20 D and 9.69, never run): theta from latent MAPs, no sampling of the
phase-theta ridge. For the current theta:
  * the phase MAP s_hat(theta, d) of U(s, theta, d) = 1/2 |s|^2 + the bias-marginalised galaxy likelihood (omega_hmc_open's U, the same
    target as the 9.88 SBC pilot) in plain WHITENED phases (delta_L = S(theta) s; OM_PARAM=whitened -- no partial / centred coordinates),
    by L-BFGS (hyppm.inference.joint_shear.lbfgs, field only, k-diagonal preconditioner 1 / (1 + F)), a FIXED number of iterations from
    the job's previous MAP (the same rule for the data and for every simulation);
  * the score at the MAP, g = dU/dtheta (s_hat, theta, d);
  * the same on N simulations drawn AT theta from the likelihood's own model (s ~ N(0, 1), free coefficients ~ their prior, the held
    channel at 1 on the mean-1 form, white noise 1 / n_bar) with fixed seeds (common random numbers across rounds);
  * theta <- theta - J^-1 (g_data - <g_sim>), J = Cov(g_sim) (= H asymptotically); the error H^-1 J H^-1 with H = J (optionally H by
    finite differences at the end, MU_HFD).
The theta-only Jacobian of any reparametrisation cancels between data and simulations, so the result does not depend on the coordinates.

    python cosmo3_muse.py time                     # step 1: one MAP from zero at the truth, convergence + cost log
    MU_RUN=name MU_WORKER=k MU_NW=4 python cosmo3_muse.py run     # step 2: one worker of the MUSE iteration (file barrier per round)
env: MU_DSEED (data seed, a self-mock at the truth unless MU_DATA_FILE), MU_NSIM, MU_ROUNDS, MU_NITER (L-BFGS iterations per MAP, round 0),
     MU_NITER_WARM (later rounds, warm start), MU_THETA0 "omega_m,lnA,h" or MU_OM0 (start on the fixed-sigma_8 slice at that Omega_m).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
sys.argv = sys.argv[:1]
os.environ.setdefault("OM_PARAM", "whitened")
assert os.environ["OM_PARAM"] == "whitened", "MUSE here runs in plain whitened phases"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import cosmo3 as C3                                    # noqa: E402
from hyppm.inference import joint_shear as JS        # noqa: E402

M = C3.M; log = M.log; t0 = time.time()
PO = M.Posterior(); T3 = C3.Theta3()
assert M.BIAS_MARG and M.NOISE_SHAPE is None and ((os.environ.get("OM_BM_MEAN1") == "1" and M.BM_FIX == [0]) or os.environ.get("MU_ALLOW_S3") == "1"), "MUSE sims assume the HEFT mean-1 bias marginal with white noise (MU_ALLOW_S3=1: the S3 channels with every coefficient explicit, jmap / jcal / jhmc only)"
if PO.Tk is not None:
    U3 = lambda s, th, d: PO.Ut_(s, *T3.pack(th), d, PO.Tk)
else:
    U3 = lambda s, th, d: PO.U_(s, *T3.pack(th), d)
vg = jax.jit(jax.value_and_grad(U3, argnums=(0, 1)))
GCH, SPF = M.GALAXY_CH, M.SPLIT_FIXED
BMU, BSD = onp.asarray(M.BM_MU)[M.BM_FREE], onp.asarray(M.BM_SD)[M.BM_FREE]
if os.environ.get("MU_SIM_BSD"):                       # 9.89: the generative prior of the free coefficients (sims + self-mock) when the MAP's own
    BSD = onp.array([float(v) for v in os.environ["MU_SIM_BSD"].split(",")])   # likelihood holds them (OM_BM_SD tiny): MUSE stays exact, the spread enters J
Mk = jnp.asarray(1.0 + onp.load(M.FISHER_FILE))
pre = lambda gx, gt: (JS.kfilter(gx, 1.0 / Mk, M.SHAPE), gt)
TH_TRUE = T3.theta_of(M.OM_TRUE)
derived = lambda t_: (float(t_[0] / t_[2] ** 2), float(T3.jit_s8(jnp.asarray(t_))), float(t_[2]))
NAMES = ("omega_m", "lnA", "h")


def simulate(seed, th):
    """(data, s_true) drawn from the likelihood's own model at theta: s ~ N(0,1), free coefficients ~ prior, white noise of n_bar."""
    rng = onp.random.default_rng(seed)
    s = jnp.asarray(rng.standard_normal(M.SHAPE)); c = BMU + BSD * rng.standard_normal(len(BMU))
    Sv, vf, tb = T3.pack(jnp.asarray(th)); G = GCH(s, Sv, vf, tb); Gf, dd = SPF(G, jnp.zeros(M.SHAPE))
    g = -dd + jnp.tensordot(jnp.asarray(c), Gf, 1)
    n = jnp.asarray(rng.standard_normal(M.SHAPE)) / onp.sqrt(M.N_BAR * M.DX ** 3)
    return g + n, s, c


def fg_for(data, th):
    thj = jnp.asarray(th)

    def fg(x, _th):
        u, (gs, _gt) = vg(x, thj, data)
        return float(u), gs, onp.zeros(3)
    return fg


def score(s, th, data):
    u, (_gs, gt) = vg(s, jnp.asarray(th), data)
    return float(u), onp.asarray(gt)


def map_s(data, th, s0, n_iter, tag=""):
    x, _th, f, tr = JS.lbfgs(fg_for(data, th), s0, th, pre, n_iter, move_theta=False, log=log, every=max(n_iter // 4, 1), tag=tag)
    return x, f


def gstats(d):
    d = onp.asarray(d); m = d - d.mean()
    return f"mean {d.mean():.4f} sigma {d.std():.3f} skew {(m ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.1f}"


if MODE == "time":
    # step 1: the MAP's cost and convergence, from s = 0 at the true theta on a self-mock; the score along the way (how many iterations MUSE needs)
    d, s_t, c_t = simulate(int(os.environ.get("MU_DSEED", 1000)), TH_TRUE)
    log(f"[time] ABSOLUTE CHECK self-mock galaxy field (true theta, coefficients {onp.round(c_t, 3)}): {gstats(d)}; Abacus data file for comparison: {gstats(PO.data)}")
    u_t, g_t = score(s_t, TH_TRUE, d); log(f"[time] U at the true phases {u_t:.1f}; dU/dtheta there {onp.round(g_t, 1)}  ({time.time() - t0:.0f}s)")
    if os.environ.get("C3_CLEAR_CACHES", "1") == "1":
        import gc
        jax.clear_caches(); gc.collect()
    x = jnp.zeros(M.SHAPE); done = 0; rec = []
    for blk in [int(v) for v in os.environ.get("MU_BLOCKS", "25,25,50,50,100,100,150").split(",")]:
        t1 = time.time(); x, f = map_s(d, TH_TRUE, x, blk, tag=f" +{blk}"); done += blk; dt = time.time() - t1
        u, g = score(x, TH_TRUE, d); r = float(jnp.corrcoef(x.ravel(), s_t.ravel())[0, 1])
        log(f"[time] after {done} L-BFGS its: U {u:.1f} (true phases {u_t:.1f}); dU/dtheta {onp.round(g, 1)}; corr(s_hat, s_true) {r:.4f}; |s_hat|^2/N {float(jnp.mean(x * x)):.4f}; block {dt:.0f}s ({dt / blk:.2f} s/it)")
        X_ = onp.fft.rfftn(onp.asarray(x)); S_ = onp.fft.rfftn(onp.asarray(s_t)); km_ = M.kgrid(); bands = [(0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 0.5)]
        slope = [float((X_[m_] * S_[m_].conj()).real.sum() / (abs(S_[m_]) ** 2).sum()) for a_, b_ in bands for m_ in [(km_ > a_) & (km_ <= b_)]]
        log(f"[time]   regression slope of s_hat on s_true per k band " + " ".join(f"{a_:.2f}-{b_:.2f}: {v:.3f}" for (a_, b_), v in zip(bands, slope)) + f"; likelihood part {u - 0.5 * float(jnp.sum(x * x)):.1f} (truth {u_t - 0.5 * float(jnp.sum(s_t * s_t)):.1f})")
        rec.append(dict(it=done, U=u, g=g.tolist(), corr=r, sec=dt, slope=slope))
        (M.RESDIR / f"cosmo3_muse_time{os.environ.get('MU_TAG', '')}.json").write_text(json.dumps(dict(U_true=u_t, g_true=g_t.tolist(), rec=rec), indent=1))
    sys.exit(0)

if MODE == "diag":
    # is the MAP converged in amplitude? U along a * s_hat (a = 1 ... 6) and at the true phases low-passed / full, same data and theta
    RUN = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{os.environ['MU_RUN']}"); th = TH_TRUE
    d, s_t, _c = simulate(int(os.environ.get("MU_DSEED", 1000)), th); x = jnp.asarray(onp.load(RUN / "shat_data.npy").astype(onp.float64))
    km = jnp.asarray(M.kgrid()); lp = lambda v, kc: jnp.fft.irfftn(jnp.fft.rfftn(v) * (km <= kc), s=M.SHAPE)
    Uj = jax.jit(U3)
    for name, v in [(f"{a:g} x s_hat", a * x) for a in (1.0, 2.0, 4.0, 6.0)] + [("s_hat + lowpass0.2(s_true - s_hat)", x + lp(s_t - x, 0.2)), ("lowpass0.2(s_true)", lp(s_t, 0.2)), ("lowpass0.3(s_true)", lp(s_t, 0.3)), ("s_true", s_t)]:
        u = float(Uj(v, jnp.asarray(th), d)); pr = 0.5 * float(jnp.sum(v * v))
        log(f"[diag] {name:38s}: U {u:12.1f} = prior {pr:12.1f} + likelihood {u - pr:10.1f}  ({time.time() - t0:.0f}s)")
    sys.exit(0)

if MODE in ("runc", "mapstudy", "rune", "pkfisher", "himp", "fdconv", "jmap", "jhmc", "jcal", "jstiff", "pkdata", "ncal", "jscore", "jfisher"):
    # 9.90 (user, 2026-11-06: "try marginalizing over the biases as well"): the free HEFT coefficients c as MUSE PARAMETERS next to theta, under
    # their Gaussian prior N(BM_MU, BM_SD); only the phases latent. p = (omega_m, ln A_s, h, c_1..c_4). At fixed p the latent MAP is the explicit
    # chi^2 MAP (no amplitude collapse into c), the simulations are drawn AT p (no coefficient scatter in J), dU/dc comes from the same backward
    # pass. MUSE equation with the prior: z(p) = g_d - <g_sim> + P^-1 (p - mu) (prior on c only, flat on theta) = 0; Newton steps with
    # H = J + P^-1 at round 0, Broyden-updated from (dp, dz) of successive rounds (common random numbers make z smooth in p). The bias-MARGINAL
    # theta posterior is the theta block of the joint covariance H^-1 (J + P^-1) H^-T.
    RUN = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{os.environ['MU_RUN']}"); RUN.mkdir(parents=True, exist_ok=True)
    K = int(os.environ.get("MU_WORKER", 0)); NSIM, ROUNDS = int(os.environ.get("MU_NSIM", 31)), int(os.environ.get("MU_ROUNDS", 8))
    N0 = max(int(os.environ.get("MU_NITER", 120)), int(os.environ.get("MU_NITER_COLD_MIN", 250))); end_t = float(os.environ.get("OM_END_TIME", 1e18)); NP_ = 3 + len(BMU)
    Pinv = onp.diag(onp.r_[onp.zeros(3), 1.0 / BSD ** 2]); MU_ = onp.r_[onp.zeros(3), BMU]
    PN = list(NAMES) + [f"c{i}" for i in M.BM_FREE]
    PYR = os.environ.get("MU_LIK", "kmask") == "pyr"     # 9.105: the Gaussian-pyramid (real-space coarse-graining) likelihood at level OM_LIK_GPYR
    TK_ = PO.Tk if PO.Tk is not None else jnp.ones(M.kgrid().shape); assert PO.Tk is not None or PYR, "runc: OM_LIK_KMASK or MU_LIK=pyr"

    # 9.137 (user: "Build option 1 through option 3, match to HEFT bias terms, calibrate on Abacus"): the stochastic power as a TABLE rho_b / N_BAR in (k, mu) bands
    # (MU_J_NOISE_TAB = npz k_edges, mu_edges, rho[nk, nmu], frac[nk, nmu]); modes outside the table keep rho = 1. MU_J_NOISE = tabg: Gaussian likelihood with the
    # table's weights (calibration MAPs); tabt: each band's amplitude MARGINALISED analytically under an inverse-gamma prior of mean rho_b and fractional sd frac_b.
    NT_ = None
    if os.environ.get("MU_J_NOISE_TAB"):
        _zt = onp.load(os.environ["MU_J_NOISE_TAB"]); _ke, _me, _rho = _zt["k_edges"], _zt["mu_edges"], _zt["rho"]; _kk = onp.asarray(M.kgrid())
        _muk = onp.broadcast_to(onp.abs(2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX))[None, None, :], _kk.shape) / onp.maximum(_kk, 1e-12)
        _ik = onp.digitize(_kk, _ke) - 1; _im = onp.clip(onp.digitize(_muk, _me) - 1, 0, len(_me) - 2); _in = (_ik >= 0) & (_ik < len(_ke) - 1)
        _ib = onp.where(_in, _ik * (len(_me) - 1) + _im, _rho.size); _rk = onp.r_[_rho.ravel(), 1.0][_ib]; _wk = onp.full(_kk.shape, 2.0); _wk[..., 0] = 1.0
        if M.RES % 2 == 0:
            _wk[..., -1] = 1.0
        NT_ = dict(ib=jnp.asarray(_ib.ravel()), nb=_rho.size, rk=jnp.asarray(_rk), wk=jnp.asarray(_wk), rho=_rho, frac=_zt["frac"] if "frac" in _zt.files else onp.full(_rho.shape, 0.3), shape=_rho.shape)


    # 9.144 (user: "Can we marginalize over the damping strength?"): an 8-entry p carries the FoG strength alpha = p[7] to the forward through the table
    # (omega_hmc_open vir_kick: sigma_i = alpha * width(depth_i), the depth does not depend on alpha). 7-entry p: the module constant OM_VIR_ALPHA, as before.
    NCO = len(BMU)

    # 9.152 (user, 2026-11-16: "run pyramid HMC on the DM-only distribution, turning off galaxies"): MU_DM=1 = the REAL-space matter field through the same
    # machinery -- no RSD displacement (velocity factor 0), no FoG (alpha 0); with the HEFT coefficients held at 0 the model is the constant channel alone,
    # i.e. the CIC density of the particles (mean 1). Noise: white 1 / OM_NBAR (set it to the forward's own error level against the data).
    DM_ONLY = os.environ.get("MU_DM") == "1"

    def PK(p):
        Sv, vf, tb = T3.pack(p[:3])
        if p.shape[0] > 3 + NCO:
            tb = dict(tb, vir_alpha=p[3 + NCO])
        if DM_ONLY:
            vf = vf * 0.0
            tb = dict(tb, vir_alpha=0.0)
        return Sv, vf, tb

    _S8POW = float(os.environ.get("OM_MODEL_CORR_S8POW", 0.0)); _S8CAL = float(os.environ.get("OM_MODEL_CORR_S8CAL", 0.8079))   # the kernel's calibration cosmology: Abacus c000

    _POISLIK = os.environ.get("MU_J_POISLIK") == "1"; _PB = 2 ** int(os.environ.get("OM_LIK_GPYR", 0)); _PLAM1 = float(os.environ.get("MU_J_POISSON", 0.0)) / M.RES ** 3   # expected counts per FINE cell at mean density
    def _pois_blk(G, c, d, pb):                        # 9.185: block means over pb^3 fine cells of the model (floored) and of d = counts / (n V_fine); expected counts per block
        F_ = SPF(G, jnp.zeros(M.SHAPE)); m_ = -F_[1] + jnp.tensordot(c, F_[0], 1); nb_ = M.RES // pb; blk = lambda x: x.reshape(nb_, pb, nb_, pb, nb_, pb).mean(axis=(1, 3, 5))
        lb_ = _PLAM1 * pb ** 3; return lb_ * jnp.maximum(blk(m_), 1e-4), lb_ * blk(d)

    def _pois_nll(G, c, d, pb):
        if _BMARG:
            return _pois_bmarg(G, c, d, pb)[0]
                               # POISSON likelihood of the tracer COUNTS in block cells (independent Poisson variables: block SUMS, not the pyramid's
        lam_, n_ = _pois_blk(G, c, d, pb); return jnp.sum(lam_ - n_ * jnp.log(lam_))   # overlapping 1-2-1 blur); the mock is MU_J_POISSON_RAW=1

    _BMARG = os.environ.get("MU_J_POISBMARG") == "1"; _BM0 = float(os.environ.get("MU_J_POISBMARG_B0", 0.35))

    def _pois_bmarg(G, c, d, pb):                      # 9.187 (user: "bias term ... marginalized analytically"): the linear bias b = c[0] INTEGRATED OUT of the Poisson likelihood
        # under a flat prior, by Laplace: lambda(b) = a + b g per block (a = the constant channel + the other channels, g = the delta_L channel), l(b) = sum(lambda - N ln lambda)
        # is convex in b and, with ~3e4 cells, Gaussian to high accuracy: -ln int db e^{-l} = l(b^) + 1/2 ln l''(b^) (+ const). b^ by Newton from the box centre (no truth),
        # iterations under stop_gradient + ONE differentiable Newton step (its derivative is the implicit-function one at convergence). c[0] is ignored. -> (U, b^)
        F_ = SPF(G, jnp.zeros(M.SHAPE)); nb_ = M.RES // pb; blk = lambda x: x.reshape(nb_, pb, nb_, pb, nb_, pb).mean(axis=(1, 3, 5)); lb_ = _PLAM1 * pb ** 3
        a_ = lb_ * blk(-F_[1] + jnp.tensordot(c[1:], F_[0][1:], 1)); g_ = lb_ * blk(F_[0][0]); n_ = lb_ * blk(d); lam = lambda b_: jnp.maximum(a_ + b_ * g_, 1e-4 * lb_)
        d1 = lambda b_: jnp.sum(g_ * (1.0 - n_ / lam(b_))); d2 = lambda b_: jnp.sum(g_ * g_ * n_ / lam(b_) ** 2)
        a0_, g0_, n0_ = [jax.lax.stop_gradient(x_) for x_ in (a_, g_, n_)]; l0 = lambda b_: jnp.maximum(a0_ + b_ * g0_, 1e-4 * lb_); bh = jnp.asarray(_BM0)
        for _ in range(8):
            bh = jnp.clip(bh - jnp.sum(g0_ * (1.0 - n0_ / l0(bh))) / jnp.sum(g0_ * g0_ * n0_ / l0(bh) ** 2), -0.5, 2.0)
        bh = bh - d1(bh) / d2(bh); lm = lam(bh); return jnp.sum(lm - n_ * jnp.log(lm)) + 0.5 * jnp.log(d2(bh)), bh

    def pois_report(s, p, d, tag=""):                  # 9.186 ABSOLUTE check of the noise model at a state: Pearson chi^2 per block cell (1 for Poisson counts about the model),
        Sv, vf, tb = PK(p); G = GCH(s, Sv, vf, tb)      # mean count per cell, the deviance per cell, per level
        for l_ in sorted({int(os.environ.get("OM_LIK_GPYR", 0)), 3, 2}):
            lam_, n_ = [onp.asarray(x) for x in _pois_blk(G, p[3:3 + NCO], d, 2 ** l_)]; dev = 2 * (onp.where(n_ > 0, n_ * onp.log(onp.maximum(n_, 1e-300) / lam_), 0.0) - (n_ - lam_))
            log(f"[pois{tag}] level {l_} ({lam_.size} cells of {M.DX * 2 ** l_:.1f} Mpc/h): counts per cell mean {n_.mean():.3f} (model {lam_.mean():.3f}), empty cells {float((n_ == 0).mean()):.3f}; Pearson chi^2 / cell {float(((n_ - lam_) ** 2 / lam_).mean()):.4f}, deviance / cell {float(dev.mean()):.4f}; total count {n_.sum():.0f} vs model {lam_.sum():.0f}; floored model cells {float((lam_ <= 1.0001e-4 * _PLAM1 * 8 ** l_).mean()):.2e}")

    @jax.jit
    def BHAT(s, p, d):
        Sv, vf, tb = PK(p); return _pois_bmarg(GCH(s, Sv, vf, tb), p[3:3 + NCO], d, 2 ** int(os.environ.get("OM_LIK_GPYR", 0)))[1]

    def Uc(s, p, d, Tk):
        th, c = p[:3], p[3:3 + NCO]; Sv, vf, tb = PK(p); G = GCH(s, Sv, vf, tb)
        if _POISLIK:
            return 0.5 * jnp.sum(s * s) + _pois_nll(G, c, d, _PB)
        if NT_ is not None and os.environ.get("MU_J_NOISE") == "tabg":
            Tk = Tk / NT_["rk"]
        if PYR and _S8POW:                             # 9.174: the held field-correction kernel scaled with the cosmology, a(theta) = a_cal (sigma_8(theta) / sigma_8,cal)^p
            A, B, C = M.BIAS_NORMAL_SC(G, d, (T3.sigma8(th) / _S8CAL) ** _S8POW)   # (an ANSATZ: the forward's deficit as a loop correction; not calibrated across cosmologies)
        else:
            A, B, C = M.BIAS_NORMAL(G, d) if PYR else M.BIAS_NORMAL_TK(G, d, Tk)
        return 0.5 * jnp.sum(s * s) + 0.5 * (C - 2 * c @ B + c @ A @ c)
    vgc = jax.jit(jax.value_and_grad(Uc, argnums=(0, 1))); VGMAP = {}
    if os.environ.get("MU_J_NMARG") == "1":           # 9.135 (user: "marginalized nuisances within prior calibrated on abacus"): the HEFT coefficients after the first
        _NOISE = os.environ.get("MU_J_NOISE") == "1"; _KN = M.kgrid(); _wkn = onp.full(onp.asarray(_KN).shape, 2.0); _wkn[..., 0] = 1.0
        if M.RES % 2 == 0:
            _wkn[..., -1] = 1.0
        _WKN = jnp.asarray(_wkn)                      # real degrees of freedom per stored rfft mode
        _SN, _MN = jnp.asarray(1.0 / BSD[1:] ** 2), jnp.asarray(BMU[1:])   # (c_delta2, c_s2, c_lap) integrated out ANALYTICALLY under N(OM_BM_MU, OM_BM_SD), c_delta (p[3]) explicit:

        def Ucm(s, p, d, Tk):                          # -ln int dc_n exp(-chi^2/2 - prior) = 1/2 [C - 2 c1 B1 + A11 c1^2 - b^T (Ann + S^-1)^-1 b + mu^T S^-1 mu] + 1/2 ln det(Ann + S^-1),
            th, c1 = p[:3], p[3]; Sv, vf, tb = PK(p); G = GCH(s, Sv, vf, tb)     # b = B_n - A_n1 c1 + S^-1 mu. p[4:] is unused (zero gradient). No amplitude collapse:
            ldn = 0.0
            if NT_ is not None and os.environ.get("MU_J_NOISE") == "tabg":
                Tk = Tk / NT_["rk"]
            if _NOISE:                                 # MU_J_NOISE=1: the stochastic power is rho(k) / N_BAR, rho = exp(p[4]) (1 + p[5] (k / 0.3)^2), p[4], p[5] SAMPLED (flat):
                rho = jnp.exp(p[4]) * (1.0 + p[5] * (_KN / 0.3) ** 2); ldn = 0.5 * jnp.sum(_WKN * Tk * jnp.log(rho)); Tk = Tk / rho   # chi^2 weights Tk / rho + 1/2 sum_dof ln rho
            A, B, C = M.BIAS_NORMAL_TK(G, d, Tk); Ann = A[1:, 1:] + jnp.diag(_SN); bn = B[1:] - A[1:, 0] * c1 + _SN * _MN   # c_delta stays a sampled parameter (9.95).
            L_ = jnp.linalg.cholesky(Ann); xs = jax.scipy.linalg.cho_solve((L_, True), bn)
            return 0.5 * jnp.sum(s * s) + 0.5 * (C - 2 * c1 * B[0] + A[0, 0] * c1 ** 2 - bn @ xs + jnp.sum(_SN * _MN ** 2)) + jnp.sum(jnp.log(jnp.diag(L_))) + ldn
        vgc = jax.jit(jax.value_and_grad(Ucm, argnums=(0, 1)))

        def Ucf(s, p, d, Tk):                          # the MAP objective under MU_J_NMARG: c_delta = p[3], the other coefficients at the prior mean, the same noise weights; map_c uses this
            Sv, vf, tb = PK(p); G = GCH(s, Sv, vf, tb); c = jnp.concatenate([p[3:4], _MN])
            if _NOISE:
                Tk = Tk / (jnp.exp(p[4]) * (1.0 + p[5] * (_KN / 0.3) ** 2))
            if NT_ is not None and os.environ.get("MU_J_NOISE") == "tabg":
                Tk = Tk / NT_["rk"]
            A, B, C = M.BIAS_NORMAL_TK(G, d, Tk); return 0.5 * jnp.sum(s * s) + 0.5 * (C - 2 * c @ B + c @ A @ c)
        VGMAP["f"] = jax.jit(jax.value_and_grad(Ucf, argnums=(0, 1)))
    if NT_ is not None:
        _nbd = jnp.zeros(NT_["nb"] + 1).at[NT_["ib"]].add((NT_["wk"] * TK_).ravel())[:-1]                                                # real dof per band (inside the likelihood mask)
        _QN = {}

        def _qband(s, p, d, Tk):                       # q_b = sum over the band's modes of wk Tk |r_k|^2 (x _QN: q_b / n_b = the band's unexplained power in units of 1 / N_BAR); last entry: outside the table
            th, c = p[:3], p[3:7]; Sv, vf, tb = PK(p); G = GCH(s, Sv, vf, tb); Gf, dres = SPF(G, d)
            r = dres - jnp.tensordot(c, Gf, 1); Pm = (jnp.abs(jnp.fft.rfftn(r)) ** 2 * NT_["wk"] * Tk).ravel()
            return jnp.zeros(NT_["nb"] + 1).at[NT_["ib"]].add(Pm)
        qband = jax.jit(_qband)
    if NT_ is not None and os.environ.get("MU_J_NOISE") == "tabt":
        _al = jnp.asarray((2.0 + 1.0 / NT_["frac"] ** 2).ravel()); _be = jnp.asarray((NT_["rho"] * (1.0 + 1.0 / NT_["frac"] ** 2)).ravel())    # InvGamma(alpha, beta): mean rho, sd frac rho

        def Ut(s, p, d, Tk):                           # -ln int prod_b drho_b rho_b^(-n_b/2) exp(-q_b / 2 rho_b) InvGamma(rho_b) = sum_b (alpha_b + n_b / 2) ln(beta_b + q_b / 2) (+ const);
            qa = _qband(s, p, d, Tk) * _QN["v"]        # modes of the mask outside the table (none when the table spans the cut) stay Gaussian with rho = 1. Coefficients p[3:7] explicit.
            return 0.5 * jnp.sum(s * s) + jnp.sum((_al + 0.5 * _nbd) * jnp.log(_be + 0.5 * qa[:-1])) + 0.5 * qa[-1]
        vgc = jax.jit(jax.value_and_grad(Ut, argnums=(0, 1)))
    KMG = M.kgrid(); KC_ = float(os.environ.get("OM_LIK_KMASK", 0.2))
    if os.environ.get("MU_PRE", "g3") == "masked":   # 9.91: the Fisher preconditioner restricted to the likelihood's own band (prior-only modes above it: 1)
        Mk2 = jnp.asarray(1.0 + onp.load(M.FISHER_FILE) * (KMG <= KC_)); pre = lambda gx, gt: (JS.kfilter(gx, 1.0 / Mk2, M.SHAPE), gt)
    ANNEAL = [(float(a.split(":")[0]), int(a.split(":")[1])) for a in os.environ.get("MU_ANNEAL", "").split(",") if a]   # 9.91: "kcut:its,..." before the final band

    def sim_at(seed, p):
        rng = onp.random.default_rng(seed); s = jnp.asarray(rng.standard_normal(M.SHAPE)); _ = rng.standard_normal(len(BMU))   # same stream layout as simulate()
        Sv, vf, tb = PK(jnp.asarray(p)); G = GCH(s, Sv, vf, tb); Gf, dd = SPF(G, jnp.zeros(M.SHAPE))
        n = rng.standard_normal(M.SHAPE) / onp.sqrt(float(os.environ.get("MU_J_MOCK_NBAR", M.N_BAR)) * M.DX ** 3) * onp.sqrt(float(os.environ.get("MU_J_NOISE_SCALE", 1.0)))   # MU_J_NOISE_SCALE (9.173): the mock's noise VARIANCE as a
        _mk2 = float(os.environ.get("MU_J_MOCK_K2", os.environ.get("OM_NOISE_K2", 0.0)))   # MU_J_MOCK_NBAR / MU_J_MOCK_K2: the MOCK's noise model when it differs from the likelihood's (a mis-specified noise test)
        if _mk2 and os.environ.get("MU_J_NOISE_WHITE") != "1":   # 9.173: the mock's noise drawn from the likelihood's own N(k) = (1 + c L(k)) / n
            _k1 = 2 * onp.pi * onp.fft.fftfreq(M.RES, M.DX); _k3 = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX); _LF = 6 - 2 * onp.cos(_k1 * M.DX)[:, None, None] - 2 * onp.cos(_k1 * M.DX)[None, :, None] - 2 * onp.cos(_k3 * M.DX)[None, None, :]
            n = onp.fft.irfftn(onp.fft.rfftn(n) * onp.sqrt(1.0 + _mk2 * _LF), s=M.SHAPE)
        if NT_ is not None and os.environ.get("MU_J_NOISE_SIM") == "1":   # multiple of what the likelihood assumes (a deliberately mis-calibrated noise level)      # the simulation's noise coloured by the table
            n = onp.fft.irfftn(onp.fft.rfftn(n) * onp.sqrt(onp.asarray(NT_["rk"])), s=M.SHAPE)
        if os.environ.get("MU_J_POISSON"):               # 9.171: the mock's noise = a PARTICLE SUBSAMPLE of N particles in the box (Abacus subsample A: 1.548e8 in
            g_ = onp.maximum(onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:3 + len(BMU)]), Gf, 1)), 0.0); lam_ = float(os.environ["MU_J_POISSON"]) / g_.size   # (500 Mpc/h)^3) instead of white
            if os.environ.get("MU_J_POISSON_RAW") == "1":   # 9.185: the exact Poisson mock for MU_J_POISLIK: counts ~ Poisson(n V_fine x model), no window, no renormalisation
                cnt_ = rng.poisson(lam_ * g_); d_ = cnt_ / lam_; log(f"[sim] seed {seed}: RAW Poisson counts: {int(cnt_.sum())} tracers (expected {lam_ * g_.sum():.0f}); model cells clipped at 0: {float((onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:3 + len(BMU)]), Gf, 1)) < 0).mean()):.2e}; data mean {d_.mean():.6f}")
                return jnp.asarray(d_), s
            cnt_ = rng.poisson(lam_ * g_ / g_.mean()); n_ = cnt_ / lam_ - g_ / g_.mean()                     # Gaussian noise: Poisson counts with mean ~ the model's own density (heteroscedastic),
            k1_ = 2 * onp.pi * onp.fft.fftfreq(M.RES, M.DX); k3_ = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX); sc_ = lambda k: onp.sinc(k * M.DX / 2 / onp.pi) ** 2   # passed through this grid's CIC
            if os.environ.get("MU_J_POISSON_NOWIN") != "1":   # 9.184 diagnostic: =1 leaves the Poisson noise WHITE (heteroscedastic only), to separate the window from the density-dependent variance
                n_ = onp.fft.irfftn(onp.fft.rfftn(n_) * sc_(k1_)[:, None, None] * sc_(k1_)[None, :, None] * sc_(k3_)[None, None, :], s=M.SHAPE)                       # window, as the Abacus field is
            d_ = g_ / g_.mean() + n_; log(f"[sim] seed {seed}: Poisson subsample of {float(os.environ['MU_J_POISSON']):.4g} particles: noise sd {n_.std():.4f} (white Gaussian of this run: {1 / onp.sqrt(M.N_BAR * M.DX ** 3):.4f}); data mean {d_.mean():.6f}")
            return jnp.asarray(d_ / d_.mean()), s
        return -dd + jnp.tensordot(jnp.asarray(p[3:3 + len(BMU)]), Gf, 1) + jnp.asarray(n), s

    DOESER = []                                        # 9.106: Doeser+24 multiscale anneal for the MAP (cold starts): one L-BFGS stage per Table-D1 row,
    if int(os.environ.get("MU_DOESER_ITS", 0)) > 0:    # each row = the full-resolution chi^2 tapered by sum_l w_l |W_l(k)|^2 (offset-averaged pooling,
        from hyppm.tracer import hs_multiscale_lik as HM   # MULTISCALE_RESULTS sec 3) on top of the target's own k weights; then the exact target
        k1_ = 2 * onp.pi * onp.fft.fftfreq(M.RES, M.DX); k3_ = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX)
        kv_ = (k1_[:, None, None], k1_[None, :, None], k3_[None, None, :]); W2_ = [HM.box_window(l, kv_, M.DX) ** 2 for l in range(HM.L_LEVELS)]
        rows_ = [int(v) for v in os.environ.get("MU_DOESER_ROWS", "0,1,2,3,4,5").split(",")]; Wt_ = HM.TABLE_D1_W / HM.TABLE_D1_W.sum(1, keepdims=True)
        for r_ in rows_:
            taper = sum(Wt_[r_, l] * W2_[l] for l in range(HM.L_LEVELS))
            DOESER.append((f"D1row{r_}", jnp.asarray(onp.asarray(TK_) * taper), int(os.environ["MU_DOESER_ITS"])))

    def map_c(d, p, n_iter, tag, s0=None, cb=None):
        pj = jnp.asarray(p); x = (jnp.asarray(onp.load(os.environ["MU_COLD_S0"]).astype(onp.float64)) if os.environ.get("MU_COLD_S0") else jnp.zeros(M.SHAPE)) if s0 is None else s0; done = 0
        # MU_COLD_S0 (9.166): the cold start of every MAP = that file (a small-amplitude white field) -- the DM-only model's line search fails from exactly zero (the unperturbed lattice)
        stages = ([(lab_, Tk_, n_) for lab_, Tk_, n_ in DOESER] if (s0 is None or os.environ.get("MU_DOESER_WARM") == "1") else []) \
            + [(f"k{kc_:g}", TK_ if kc_ == KC_ else jnp.asarray((KMG <= kc_).astype(onp.float64)), n_) for kc_, n_ in ANNEAL + [(KC_, n_iter)]]
        for lab_, Tk_, n_ in stages:
            kc_ = lab_

            def fg(x_, _t, Tk_=Tk_):
                u, (gs, _gp) = VGMAP.get("f", vgc)(x_, pj, d, Tk_); return float(u), gs, onp.zeros(1)
            off = done
            x, _t, f, _tr = JS.lbfgs(fg, x, onp.zeros(1), pre, n_, move_theta=False, log=log, every=max(n_ // 3, 1), tag=f"{tag} {kc_}",
                                     callback=(lambda k_, x_, f_: cb(off + k_, x_)) if cb else None)
            done += n_
        u, (_gs, gp) = vgc(x, pj, d, TK_)
        return x, float(u), onp.asarray(gp)
    if os.environ.get("MU_DATA_FILE"):                 # 9.91: external data (Abacus galaxy field + its true whitened phases); coefficients' "truth" = prior mean (unknown)
        _z = onp.load(os.environ["MU_DATA_FILE"]); D_DATA, S_DATA, C_DATA = jnp.asarray(_z["data"]), jnp.asarray(_z["s"]), BMU.copy()
    else:
        D_DATA, S_DATA, C_DATA = simulate(int(os.environ.get("MU_DSEED", 1000)), TH_TRUE)
    P_TRUE = onp.r_[TH_TRUE, C_DATA]
    p = onp.r_[T3.theta_of(float(os.environ.get("MU_OM0", M.OM_TRUE))), BMU] if not os.environ.get("MU_P0") else onp.array([float(v) for v in os.environ["MU_P0"].split(",")])
    LO = onp.r_[0.0851, 1.5, 0.5401, BMU - 6 * BSD]; HI = onp.r_[0.2349, 4.5, 0.8599, BMU + 6 * BSD]
    log(f"[musec] worker {K}: {NSIM} sims + data per round, cold MAPs of {N0} its; parameters {PN}; start {onp.round(p, 4)}; truth (data) {onp.round(P_TRUE, 4)}; "
        f"prior sd on c {BSD}; data {gstats(D_DATA)}  ({time.time() - t0:.0f}s)")
    if os.environ.get("C3_CLEAR_CACHES", "1") == "1":
        import gc
        jax.clear_caches(); gc.collect()
    jobs = ["data"] + [f"sim{i:03d}" for i in range(NSIM)]
    XD = [int(v) for v in os.environ.get("MU_EXTRA_DATA", "").split(",") if v]          # 9.91: more data sets against the SAME simulations at p
    HFD_R, HFD_M = int(os.environ.get("MU_HFD_ROUND", -1)), int(os.environ.get("MU_HFD_M", 12))   # 9.91: finite-difference H at that round, seeds 0..M-1
    HFD_D = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
    if MODE == "mapstudy":
        # 9.91: how fast does the score converge? one simulation at p (MU_STUDY_P = the p_r{k}.json of a run), the score every 10 iterations
        # against the sim-to-sim scatter sqrt(diag J) of that run's last round (MU_STUDY_J); MU_WARM_FROM = an earlier p: MAP there first, then warm.
        p = onp.asarray(json.loads(Path(os.environ["MU_STUDY_P"]).read_text())["p"]); sdJ = onp.sqrt(onp.diag(onp.asarray(json.loads(Path(os.environ["MU_STUDY_J"]).read_text())["J"])))
        d, s_t = sim_at(int(os.environ.get("MU_STUDY_SEED", 0)), p); TAGS = os.environ.get("MU_TAG", "study"); rec = []
        s0 = None
        if os.environ.get("MU_WARM_FROM"):
            p0 = onp.asarray(json.loads(Path(os.environ["MU_WARM_FROM"]).read_text())["p"]); d0, _ = sim_at(int(os.environ.get("MU_STUDY_SEED", 0)), p0)
            s0, _u, _g = map_c(d0, p0, int(os.environ.get("MU_WARM_ITS", 120)), " warmup"); log(f"[study] warm-up MAP at the previous p done ({time.time() - t0:.0f}s)")
        t1 = time.time()

        def cb(k_, x_):
            if k_ % 10 == 0:
                u_, (_gs, gp_) = vgc(x_, jnp.asarray(p), d, TK_); rec.append(dict(it=k_, U=float(u_), g=onp.asarray(gp_).tolist(), sec=time.time() - t1))
                (M.RESDIR / f"cosmo3_muse_mapstudy_{TAGS}.json").write_text(json.dumps(dict(sdJ=sdJ.tolist(), rec=rec), indent=1))
                log(f"[study] {TAGS} it {k_}: U {float(u_):.1f} g {onp.round(onp.asarray(gp_), 1)} ({time.time() - t1:.0f}s)")
        map_c(d, p, int(os.environ.get("MU_NITER", 300)), f" {TAGS}", s0=s0, cb=cb)
        G_ = onp.array([r_["g"] for r_ in rec]); ref = G_[-1]
        for r_ in rec:
            log(f"[study] {TAGS} it {r_['it']:4d} ({r_['sec']:.0f}s): |g - g_final| / sd(g_sim) max {onp.abs((onp.asarray(r_['g']) - ref) / sdJ).max():.3f}")
        sys.exit(0)
    if MODE in ("pkfisher", "pkdata"):
        # 9.105: the P(k) information of the SAME self-mock model, no MAP: P0 / P2 bandpowers (width 2 k_f, k <= 0.3) of simulations at the truth p and at
        # p +- delta_j e_j (common random numbers), j over MU_FREE; Fisher F = dmu' C^-1 dmu (C from the simulations at p, Hartlap-corrected) -> sigma per kmax.
        RUNF = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{os.environ['MU_RUN']}"); RUNF.mkdir(parents=True, exist_ok=True)
        FREE = [int(v) for v in os.environ.get("MU_FREE", "0,1,2,3").split(",")]; NS = int(os.environ.get("MU_NSIM", 64))
        DEL = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
        km_ = M.kgrid(); kf_ = 2 * onp.pi / M.BOX; e_ = kf_ * onp.arange(0.5, 0.3 / kf_ + 0.5 + 1e-9, 2); e_ = e_[e_ <= 0.3 + 1e-12]; nb_ = len(e_) - 1
        lab_ = onp.full(km_.shape, -1)
        for i_, (a_, b_) in enumerate(zip(e_[:-1], e_[1:])):
            lab_[(km_ >= a_) & (km_ < b_)] = i_
        kz_ = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX); mu2_ = onp.where(km_ > 0, (kz_[None, None, :] / onp.where(km_ > 0, km_, 1.0)) ** 2, 0.0); L2_ = 0.5 * (3 * mu2_ - 1)
        W_ = onp.full(km_.shape[-1], 2.0); W_[0] = 1.0; W_[-1] = 1.0; W_ = onp.broadcast_to(W_, km_.shape); seg_ = onp.where(lab_ >= 0, lab_, nb_).ravel(); Ws_ = onp.bincount(seg_, W_.ravel(), nb_ + 1)[:nb_]

        def pk(d):
            F = onp.fft.rfftn(onp.asarray(d) / float(d.mean()) - 1.0); P = (F.real ** 2 + F.imag ** 2) * M.BOX ** 3 / M.RES ** 6
            return onp.r_[onp.bincount(seg_, (W_ * P).ravel(), nb_ + 1)[:nb_] / Ws_, 5 * onp.bincount(seg_, (W_ * P * L2_).ravel(), nb_ + 1)[:nb_] / Ws_]
        if MODE == "pkdata":                           # 9.114: the DATA's P0 / P2 with the same estimator (self-mock seed MU_J_DSEED at p, this process's FoG setting)
            sd_ = int(os.environ.get("MU_J_DSEED", 1000)); tag_ = os.environ.get("MU_PK_TAG", "hard"); fo = RUNF / f"pk_data{sd_}_{tag_}.npz"
            onp.savez(fo, P=pk(sim_at(sd_, p)[0]), edges=e_, smooth=float(os.environ.get("OM_VIR_SMOOTH", 0)))
            log(f"[pkdata] seed {sd_} ({tag_}, OM_VIR_SMOOTH {os.environ.get('OM_VIR_SMOOTH', '0')}) -> {fo}"); sys.exit(0)
        for i in range(NS):
            fo = RUNF / f"pk_sim{i:03d}.npz"
            try:
                os.close(os.open(RUNF / f"pk_sim{i:03d}.lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            rows = [pk(sim_at(i, p)[0])]
            for jj in FREE:
                for sg in (1, -1):
                    rows.append(pk(sim_at(i, p + sg * DEL[jj] * onp.eye(NP_)[jj])[0]))
            onp.savez(fo, P=onp.array(rows)); log(f"[pkfisher] sim {i} done ({time.time() - t0:.0f}s)")
        while not all((RUNF / f"pk_sim{i:03d}.npz").exists() for i in range(NS)):
            time.sleep(10)
        if K == 0:
            A_ = onp.array([onp.load(RUNF / f"pk_sim{i:03d}.npz")["P"] for i in range(NS)]); kc_ = 0.5 * (e_[:-1] + e_[1:]); res_ = {}
            for kmax in (0.15, 0.2, 0.25, 0.3):
                sel = onp.r_[kc_ <= kmax, kc_ <= kmax]
                for ells, mk in (("P0+P2", sel), ("P0", onp.r_[kc_ <= kmax, onp.zeros(nb_, bool)])):
                    X0 = A_[:, 0, mk]; C_ = onp.cov(X0.T); nd = mk.sum(); hart = (NS - nd - 2) / (NS - 1)
                    dmu = onp.array([(A_[:, 1 + 2 * j, mk] - A_[:, 2 + 2 * j, mk]).mean(0) / (2 * DEL[FREE[j]]) for j in range(len(FREE))])
                    Fi = hart * dmu @ onp.linalg.solve(C_, dmu.T); Fi = Fi + onp.diag([0.0 if f < 3 else 1 / BSD[f - 3] ** 2 for f in FREE])
                    sd = onp.sqrt(onp.diag(onp.linalg.inv(Fi))); res_[f"{ells}_k{kmax:g}"] = dict(sigma=sd.tolist(), ndata=int(nd))
                    log(f"[pkfisher] {ells:6s} k <= {kmax:.2f} ({nd} bandpowers, {NS} sims): sigma " + " ".join(f"{n} {v:.4f}" for n, v in zip([PN[f] for f in FREE], sd)))
            (M.RESDIR / f"cosmo3_muse_pkfisher_{os.environ['MU_RUN']}.json").write_text(json.dumps(res_, indent=1))
        sys.exit(0)
    if MODE in ("jmap", "jhmc", "jcal", "jstiff", "ncal", "jscore", "jfisher"):
        # 9.108 (user, 2026-11-10: "sample an unbiased posterior directly ... prototype it on the k<=0.3 self-mock"): EXACT joint HMC over
        # (theta_free, phases) in MAP-shifted coordinates  s = s0 + B (p - p0) + r,  B = d s_hat / d p (central differences of DATA MAPs at
        # p0 +- delta_j e_j, 150 its each). The map (p, r) -> (p, s) is a shear with unit Jacobian, so the target is the exact joint posterior
        # 1/2 |s|^2 + chi^2(s, p) + b1 prior (theta flat in the box); B is a deterministic function of the DATA (not of the chain), so there is
        # no Stein ramp (9.20 sec 2/5A); the chain starts WARM, r ~ N(0, (1+F)^-1), never at the MAP (9.20's release kick). MU_J_B=0 = plain
        # whitened coordinates (B = 0), the control. Data: the self-mock of seed MU_J_DSEED (1000) at p0 (= MU_P0, the truth, coefficients held).
        FREE = [int(v) for v in os.environ.get("MU_FREE", "0,1,2,3").split(",")]; NF = len(FREE)
        DEL = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
        if NT_ is not None and os.environ.get("MU_J_PRIOR_TAB") == "1":   # 9.138: the HEFT prior calibrated with the noise table (cosmo3_noise_calib.py: heft_mean / heft_sd at THIS grid):
            _zc = onp.load(os.environ["MU_J_NOISE_TAB"]); _hm = onp.asarray(_zc["heft_mean"], float); _hs = onp.maximum(onp.asarray(_zc["heft_sd"], float) * float(os.environ.get("MU_J_PRIOR_INFL", 1.0)), [0.0, 0.01, 0.02, 0.1])
            BMU[1:] = _hm[1:]; BSD[1:] = _hs[1:]; p = onp.array(p, float); p[3:7] = _hm; _kb = float(os.environ.get("MU_J_PRIOR_BOXSD", 6)); LO[4:] = BMU[1:] - _kb * BSD[1:]; HI[4:] = BMU[1:] + _kb * BSD[1:]   # c_delta2, c_s2, c_lap: N(mean, sd); c_delta: the expansion point only (flat)
            log(f"[jhmc] HEFT prior from the table: c_delta expansion {_hm[0]:.4f}; (c_delta2, c_s2, c_lap) ~ N({onp.round(BMU[1:], 3)}, {onp.round(BSD[1:], 3)})")
        JD = RUN / "jhmc"; JD.mkdir(exist_ok=True); d, s_true = sim_at(int(os.environ.get("MU_J_DSEED", 1000)), p); p0 = p.copy(); pj = jnp.asarray(p0)
        if os.environ.get("MU_J_DATA"):                 # 9.134: EXTERNAL data (npz with `d` or `data`, mean-1 galaxy field on this grid), e.g. an Abacus box; p0 = MU_P0 is then only
            _zd = onp.load(os.environ["MU_J_DATA"]); d = jnp.asarray(_zd["d" if "d" in _zd.files else "data"].astype(onp.float64))   # the expansion point of the coordinates. No truth start:
            s_true = jnp.asarray(onp.load(os.environ["MU_J_STRUE"]).astype(onp.float64)) if os.environ.get("MU_J_STRUE") else jnp.zeros(M.SHAPE)   # use MU_J_START=warm.
            log(f"[jhmc] EXTERNAL data {os.environ['MU_J_DATA']}")
        if MODE == "jscore":                               # 9.164: the SCORE at the truth. For data drawn from the model, (p_true, s_true) is a draw of the joint posterior and
            _D = Path(os.environ.get("MU_JS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128")); _h = onp.array([float(v) for v in os.environ.get("MU_JS_H", "0.0005,0.005,0.002").split(",")]); _out = {}
            for _it in os.environ["MU_JS_LIST"].split(","):   # E[dU/dp] = 0 there: no sampling, one gradient per data set. MU_JS_LIST = "aba3000,aba3001,mock1000,...": per item U, its
                if _it.startswith("aba"):                  # likelihood part per coarse cell, dU/dp, the fixed-phase Hessian (central differences of the gradient) and the Newton shift.
                    _d = jnp.asarray(onp.load(_D / f"sim_0{_it[3:]}.npz")["d"].astype(onp.float64)); _s = jnp.asarray(onp.load(_D / f"strue_0{_it[3:]}.npy").astype(onp.float64))
                else:
                    _d, _s = sim_at(int(_it[4:]), p)
                _u, (_gs, _gp) = vgc(_s, pj, _d, TK_); _g = onp.asarray(_gp)[:3]; _newH = not _out or os.environ.get("MU_JS_HALL") == "1"   # the Hessian: first item only (a property of the model
                _H = onp.zeros((3, 3)) if _newH else _Hkeep                                                                             # to the boxes' sample variance; MU_JS_HALL=1: every item)
                for _j in (range(3) if _newH else []):
                    _e = onp.zeros(len(p0)); _e[_j] = _h[_j]; _H[:, _j] = (onp.asarray(vgc(_s, jnp.asarray(p0 + _e), _d, TK_)[1][1])[:3] - onp.asarray(vgc(_s, jnp.asarray(p0 - _e), _d, TK_)[1][1])[:3]) / (2 * _h[_j])
                _H = 0.5 * (_H + _H.T); _Hkeep = _H; _dp = -onp.linalg.solve(_H, _g); _pn = p0.copy(); _pn[:3] += _dp; _dd = onp.array(derived(_pn)) - onp.array(derived(p0)); _sd = onp.sqrt(onp.diag(onp.linalg.inv(_H)))
                _lik = float(_u) - 0.5 * float(jnp.sum(_s * _s)); _nc = (M.RES // 2 ** int(os.environ.get("OM_LIK_GPYR", 0))) ** 3
                _out[_it] = dict(U=float(_u), lik=_lik, chi2_per_cell=2 * _lik / _nc, g=_g.tolist(), H=_H.tolist(), dp=_dp.tolist(), sd_fixed=_sd.tolist(), d_derived=_dd.tolist(), gs_rms=float(jnp.sqrt(jnp.mean(_gs * _gs))))
                log(f"[jscore] {_it}: chi^2 per coarse cell {2 * _lik / _nc:.3f}; dU/dp {onp.round(_g, 1)}; score / sqrt(H_jj) {onp.round(_g / onp.sqrt(onp.diag(_H)), 2)}; Newton shift at fixed phases {onp.round(_dp, 5)} "
                    f"= {onp.round(_dp / _sd, 1)} fixed-phase sd; in (Omega_m, sigma_8, h) {onp.round(_dd, 5)}; rms dU/ds {_out[_it]['gs_rms']:.3f}")
            (Path(__file__).resolve().parents[1] / "results" / f"cosmo3_jscore_{os.environ['MU_RUN']}.json").write_text(json.dumps(_out, indent=1)); sys.exit(0)
        if MODE == "jfisher":                              # 9.165: the PHASE-MARGINALISED Fisher matrix of theta for this likelihood, F = F_tt - F_ts F_ss^-1 F_st, at
            _i = int(os.environ["MU_JF_I"]); _h = onp.array([float(v) for v in os.environ.get("MU_JS_H", "0.0005,0.005,0.002").split(",")]); _s = s_true   # (p0, the mock's own phases).
            _Sv, _vf, _tb = PK(pj); _Gf, _dd = SPF(GCH(_s, _Sv, _vf, _tb), jnp.zeros(M.SHAPE)); _d0 = -_dd + jnp.tensordot(jnp.asarray(p0[3:3 + len(BMU)]), _Gf, 1)   # NOISELESS data of
            _gr = lambda s_, p_: vgc(s_, jnp.asarray(p_), _d0, TK_)[1]; _g0 = _gr(_s, p0)   # the model itself: zero residual, so the Hessian of U there IS the Fisher (Gauss-Newton) + the unit
            log(f"[jfisher] zero-residual check: |dU/ds - s| rms {float(jnp.sqrt(jnp.mean((_g0[0] - _s) ** 2))):.2e}; dU/dp {onp.round(onp.asarray(_g0[1])[:3], 4)}")   # prior. Central differences of the
            _Ftt = onp.zeros((3, 3)); _B = []                                              # gradient: F_tt and b_j = d2U/ds dp_j (6 gradients), then F_ss x = b_i by preconditioned CG, F_ss v by a
            for _j in range(3):                                                            # central difference along v (2 gradients per iteration). One process per i (MU_JF_I).
                _e = onp.zeros(len(p0)); _e[_j] = _h[_j]; _a, _b = _gr(_s, p0 + _e), _gr(_s, p0 - _e); _Ftt[:, _j] = (onp.asarray(_a[1])[:3] - onp.asarray(_b[1])[:3]) / (2 * _h[_j]); _B.append((_a[0] - _b[0]) / (2 * _h[_j]))
            _Ftt = 0.5 * (_Ftt + _Ftt.T); log(f"[jfisher] F_tt (fixed phases) {onp.round(_Ftt, 1).tolist()}; fixed-phase sd {onp.round(onp.sqrt(onp.diag(onp.linalg.inv(_Ftt))), 6)}")
            _EPS = float(os.environ.get("MU_JF_EPS", 5e-5))   # rms of the step along v: |eps v| = 0.07 in all (0.002 gave |eps v| ~ 3, concentrated on the stiff large-scale modes: a nonlinear step,
                                                                # per-cent errors in F_ss and a NEGATIVE marginal Fisher)

            def _Hv(v):
                e_ = _EPS / float(jnp.sqrt(jnp.mean(v * v))); return (_gr(_s + e_ * v, p0)[0] - _gr(_s - e_ * v, p0)[0]) / (2 * e_)
            _Mi = lambda v: JS.kfilter(v, 1.0 / Mk, M.SHAPE); _b = _B[_i]; _x = jnp.zeros(M.SHAPE); _r = _b; _fo = JD / f"jfisher_{_i}.npz"
            if _fo.exists() and os.environ.get("MU_JF_RESUME", "1") == "1":   # resume: x from the file, r = b - F_ss x
                _x = jnp.asarray(onp.load(_fo)["x"].astype(onp.float64)); _r = _b - _Hv(_x); log(f"[jfisher] resumed from {_fo.name}: |r| / |b| {float(jnp.linalg.norm(_r) / jnp.linalg.norm(_b)):.2e}")
            _z = _Mi(_r); _pp = _z; _rz = float(jnp.vdot(_r, _z)); _bn = float(jnp.linalg.norm(_b)); _fo = JD / f"jfisher_{_i}.npz"; _t0 = time.time()
            for _k in range(int(os.environ.get("MU_JF_NIT", 400))):
                _Ap = _Hv(_pp); _al = _rz / float(jnp.vdot(_pp, _Ap)); _x = _x + _al * _pp; _r = _r - _al * _Ap; _z = _Mi(_r); _rzn = float(jnp.vdot(_r, _z)); _pp = _z + (_rzn / _rz) * _pp; _rz = _rzn
                _row = _Ftt[_i] - onp.array([float(jnp.vdot(_bj, _x)) for _bj in _B]); _rel = float(jnp.linalg.norm(_r)) / _bn
                log(f"[jfisher] i {_i} it {_k}: |r| / |b| {_rel:.2e}; marginal Fisher row {onp.round(_row, 2)} (F_tt row {onp.round(_Ftt[_i], 1)}); ratio diag {_row[_i] / _Ftt[_i, _i]:.2e}  ({time.time() - _t0:.0f}s)")
                if _k % 5 == 4 or _rel < 1e-7:
                    onp.savez(_fo, row=_row, Ftt=_Ftt, it=_k, rel=_rel, p0=p0, x=onp.asarray(_x, onp.float32))
                if _rel < 1e-7 or time.time() > end_t:
                    break
            sys.exit(0)
        if NT_ is not None:                                # normalisation of q_b and its check against the normal equations (same residual, same mask)
            _A, _B, _C = M.BIAS_NORMAL_TK(GCH(jnp.zeros(M.SHAPE) + 0.01 * d, *T3.pack(pj[:3])), d, TK_); _c = jnp.asarray(p0[3:7]); _q0 = qband(jnp.zeros(M.SHAPE) + 0.01 * d, pj, d, TK_)
            _QN["v"] = float((_C - 2 * _c @ _B + _c @ _A @ _c) / jnp.sum(_q0)); log(f"[noise] table {NT_['shape']} bands, dof per band {onp.asarray(_nbd).astype(int).tolist()}; q normalisation {_QN['v']:.6e} (N_BAR DX^3 / RES^3 = {M.N_BAR * M.DX ** 3 / M.RES ** 3:.6e})")
        if MODE == "ncal":                                 # 9.137: calibration MAPs. MU_J_NCAL_LIST = "aba3001,mock2001,..." -> per data set the band powers R_b = q_b / n_b at its MAP
            NIT = int(os.environ.get("MU_J_NIT", 100)); res_ = {}                               # (c_delta at p0, the other coefficients at their conditional mean under the prior)
            SA_ = jnp.asarray(1.0 / BSD ** 2); MA_ = jnp.asarray(BMU); Sv_, vf_, tb_ = T3.pack(pj[:3])
            for ent in os.environ["MU_J_NCAL_LIST"].split(","):
                pc_ = p0.copy()
                if ent.startswith("aba"):
                    _b = int(ent[3:]); dd_ = jnp.asarray(onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128/sim_{_b:05d}.npz")["d"].astype(onp.float64))
                    st_ = jnp.asarray(onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128/strue_{_b:05d}.npy").astype(onp.float64))
                    A_, B_, C_ = M.BIAS_NORMAL_TK(GCH(st_, Sv_, vf_, tb_), dd_, TK_ / NT_["rk"]); pc_[3:7] = onp.asarray(jnp.linalg.solve(A_ + jnp.diag(SA_), B_ + SA_ * MA_))
                else:
                    dd_, _ = sim_at(int(ent[4:]), p0)
                x, u_, g_ = map_c(dd_, pc_, NIT, f" ncal {ent}", s0=jnp.zeros(M.SHAPE))
                R_ = onp.asarray(qband(x, jnp.asarray(pc_), dd_, TK_))[:-1] * _QN["v"] / onp.asarray(_nbd)
                res_[ent] = dict(R=R_.reshape(NT_["shape"]).tolist(), c=pc_[3:7].tolist(), U=float(u_), s2=float(jnp.mean(x * x))); log(f"[ncal] {ent}: U {u_:.1f}; c {onp.round(pc_[3:7], 3)}; R(k) mu-mean {onp.round(R_.reshape(NT_['shape']).mean(1), 3)}")
            (JD / f"ncal_{os.environ.get('MU_J_TAG', 'a')}.json").write_text(json.dumps(dict(n=onp.asarray(_nbd).reshape(NT_["shape"]).tolist(), res=res_), indent=1)); sys.exit(0)
        NOISEP = os.environ.get("MU_J_NOISE") == "1"       # 9.135: p[4] = ln a, p[5] = b of the noise shape are sampled (needs MU_J_NMARG=1, MU_FREE=0,1,2,3,4,5,
        if NOISEP:                                         # 6-entry MU_J_SD / MU_J_BOX, MU_HFD_DELTA entries 4, 5); expansion point ln a = 0, b = 1; the data's own noise is a = 1, b = 0
            assert os.environ.get("MU_J_NMARG") == "1"; p0[4], p0[5] = [float(v) for v in os.environ.get("MU_J_NOISE0", "0.0,1.0").split(",")]; pj = jnp.asarray(p0)   # MU_J_NOISE0: the expansion point
        ALPHAP = os.environ.get("MU_J_ALPHA") == "1"
        if ALPHAP:
            # 9.144: p[7] = the FoG strength, sampled (MU_FREE includes 7; MU_J_SD / MU_J_BOX carry its entry; flat prior in the box, default [0.2, 2.5])
            p0 = onp.r_[onp.asarray(p0, float)[:3 + NCO], float(os.environ.get("OM_VIR_ALPHA", 0.6))]; NP_ = 4 + NCO; pj = jnp.asarray(p0)
            DEL = onp.r_[DEL[:3 + NCO], float(os.environ.get("MU_J_ALPHA_DEL", 0.1))]; LO = onp.r_[LO[:3 + NCO], 0.2]; HI = onp.r_[HI[:3 + NCO], 2.5]
        log(f"[jhmc] data seed {os.environ.get('MU_J_DSEED', 1000)} at p0 {onp.round(p0, 4)}; {gstats(d)}")
        if MODE == "jmap":                             # the data MAPs: base and +- delta_j along each free parameter, claimed by lock
            src = jnp.asarray(onp.load(os.environ["MU_J_S0"]).astype(onp.float64)); NIT = int(os.environ.get("MU_J_NIT", 150))
            for lab, jj, sg in [("base", None, 0)] + [(f"{'p' if sg > 0 else 'm'}{jj}", jj, sg) for jj in FREE for sg in (1, -1)]:
                fo = JD / f"map_{lab}.npz"
                src_, nit_ = src, NIT
                if jj is not None and os.environ.get("MU_J_WARMPM") == "1":
                    # 9.155: the +- response MAPs start FROM the converged base MAP (and wait for it), so that s+ - s- is the response to theta and not
                    # the difference of two unconverged cold solutions (the 2x-mesh chains froze on that: |s+ + s- - 2 s0| / |s+ - s-| ~ 1)
                    while not (JD / "map_base.npz").exists():
                        time.sleep(20)
                    src_ = jnp.asarray(onp.load(JD / "map_base.npz")["s"]); nit_ = int(os.environ.get("MU_J_NITPM", 250))
                try:
                    os.close(os.open(JD / f"map_{lab}.lock", os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    continue
                pp = p0 if jj is None else p0 + sg * DEL[jj] * onp.eye(NP_)[jj]
                x, u, g = map_c(d, pp, nit_, f" jmap {lab}", s0=src_)
                onp.savez(fo, s=onp.asarray(x), U=u, g=g, p=pp); log(f"[jmap] {lab}: U {u:.2f}")
            sys.exit(0)
        # ---- jhmc
        NOMAP = os.environ.get("MU_J_NOMAP") == "1"
        # 9.163: MU_J_NOMAP=1 = no response MAPs: s0 = 0 and B = 0 (plain whitened coordinates); theta is then moved by the cosmology-only moves (MU_J_TMOVE)
        # and, slowly, by the HMC. For the invariance test from the truth (MU_J_START=truth), which needs no MAP and no burn-in. cal.json / cal2.json
        # (the measured phase curvatures: statistics of the model, not of the realisation) are copied from a run that has them.
        mp = {lab: (dict(s=onp.zeros(M.SHAPE)) if NOMAP else onp.load(JD / f"map_{lab}.npz")) for lab in ["base"] + [f"{c_}{jj}" for jj in FREE for c_ in "pm"]}
        s0 = jnp.asarray(mp["base"]["s"]); USEB = os.environ.get("MU_J_B", "1") == "1"
        B = [jnp.asarray((mp[f"p{jj}"]["s"] - mp[f"m{jj}"]["s"]) / (2 * DEL[jj])) for jj in FREE]
        curv = [float("nan")] * len(FREE) if NOMAP else [float(onp.linalg.norm(mp[f"p{jj}"]["s"] + mp[f"m{jj}"]["s"] - 2 * mp["base"]["s"]) / onp.linalg.norm(mp[f"p{jj}"]["s"] - mp[f"m{jj}"]["s"])) for jj in FREE]
        log(f"[jhmc] B columns |B_j| delta_j {[round(float(jnp.linalg.norm(b_)) * DEL[jj], 3) for b_, jj in zip(B, FREE)]}; curvature |s+ + s- - 2 s0| / |s+ - s-| {onp.round(curv, 4)}; shift {'ON' if USEB else 'OFF (plain)'}")
        if not USEB:
            B = [jnp.zeros_like(s0) for _ in FREE]
        SDT = onp.array([float(v) for v in os.environ.get("MU_J_SD", "0.0086,0.098,0.031,0.027").split(",")])   # theta mass scale (converged-H MUSE sd, 9.107)
        cfree = [k_ for k_, jj in enumerate(FREE) if 3 <= jj < 3 + NCO and not (os.environ.get("MU_J_NOISE") == "1" and jj in (4, 5))]   # Gaussian-prior coefficients (not the noise parameters)
        Mr = Mk2 if os.environ.get("MU_PRE", "g3") == "masked" else Mk
        CAL = json.loads((JD / "cal.json").read_text()) if (JD / "cal.json").exists() and os.environ.get("MU_J_CAL", "1") == "1" and (MODE in ("jhmc", "jstiff") or os.environ.get("MU_J_G") == "1") else None
        if CAL:                                        # 9.108: the MEASURED shell curvature (runbook 1.3) as the phase mass, per k band from jcal
            kc_ = onp.asarray(CAL["band_k"]); cv_ = onp.asarray(CAL["band_curv"]); Mr = jnp.asarray(onp.interp(onp.asarray(KMG), kc_, cv_))
        k1_ = 2 * onp.pi * onp.fft.fftfreq(M.RES, M.DX); kz_ = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX)
        MU_K = onp.broadcast_to(onp.abs(kz_)[None, None, :], onp.asarray(KMG).shape) / onp.maximum(onp.asarray(KMG), 1e-12)   # |mu| about the LOS (axis 2)
        CAL2 = json.loads((JD / "cal2.json").read_text()) if (JD / "cal2.json").exists() and os.environ.get("MU_J_CAL2") == "1" and MODE in ("jhmc", "jstiff") else None
        if CAL2:                                       # 9.109: the redshift-space mass c(k, mu) (Kaiser: up to (1 + f)^2 between mu 0 and 1), k-interpolated per mu bin
            ke_ = onp.asarray(CAL2["k_edges"]); me_ = onp.asarray(CAL2["mu_edges"]); cv2 = onp.asarray(CAL2["curv"]); kcen = 0.5 * (ke_[:-1] + ke_[1:])
            ib = onp.clip(onp.digitize(MU_K, me_) - 1, 0, len(me_) - 2); Mr_ = onp.asarray(Mr).copy(); low = onp.asarray(KMG) < ke_[-1]
            for b_ in range(len(me_) - 1):
                sel = low & (ib == b_); Mr_[sel] = onp.interp(onp.asarray(KMG)[sel], kcen, cv2[:, b_])
            Mr = jnp.asarray(onp.maximum(Mr_, 1.0))
        # 9.179: PYRAMID ANNEAL, MU_J_PYR="l0:ramp:hold,l1:ramp:hold,..." (levels coarse -> fine, e.g. "3:40:40,2:40:60"; the last stage's hold is the
        # sampling stage and never ends). U = 1/2 |s|^2 + sum_l w_l U_lik,l. Stage 0 ramp: w_l0 = beta (the prior -> the coarsest level: the 9.177 phase
        # tempering); a later stage's ramp: w_prev = 1 - beta, w_l = beta (a finer level contains the coarser one's data, so at beta = 1 only it remains);
        # beta = b0^(1 - t / ramp), b0 = MU_J_PYR_B0 (1e-3). theta is HELD during every ramp (a tempered likelihood rewards low amplitude, 9.177) and free in
        # every hold, where the target is a CONSISTENT likelihood (9.178: every level is unbiased on its own); its mass is re-measured at each release.
        # The phase mass follows: 1 + sum_l w_l (c_l - 1), c_l = the level's measured curvature from MU_J_PYR_CAL="l0:dir,l1:dir,..." (cal.json / cal2.json).
        def _mass_from(dir_):
            c1 = json.loads((Path(dir_) / "cal.json").read_text()); m_ = onp.interp(onp.asarray(KMG), onp.asarray(c1["band_k"]), onp.asarray(c1["band_curv"]))
            c2 = json.loads((Path(dir_) / "cal2.json").read_text()); ke_ = onp.asarray(c2["k_edges"]); me_ = onp.asarray(c2["mu_edges"]); cv2 = onp.asarray(c2["curv"]); kcen = 0.5 * (ke_[:-1] + ke_[1:])
            ib = onp.clip(onp.digitize(MU_K, me_) - 1, 0, len(me_) - 2); low = onp.asarray(KMG) < ke_[-1]
            for b_ in range(len(me_) - 1):
                sel = low & (ib == b_); m_[sel] = onp.interp(onp.asarray(KMG)[sel], kcen, cv2[:, b_])
            return jnp.asarray(onp.maximum(m_, 1.0))
        PYRS = [tuple(int(v_) for v_ in st_.split(":")) for st_ in os.environ["MU_J_PYR"].split(",")] if os.environ.get("MU_J_PYR") else None
        PYR_W = None; PYR_RAMP = False
        if PYRS:
            assert os.environ.get("MU_DM") == "1" and not os.environ.get("OM_MODEL_CORR") and not os.environ.get("MU_J_BETA"), "MU_J_PYR: DM-only, no kernel, not with MU_J_BETA"
            PYR_MR = {int(a_.split(":")[0]): _mass_from(a_.split(":", 1)[1]) for a_ in os.environ["MU_J_PYR_CAL"].split(",")}; _B0 = float(os.environ.get("MU_J_PYR_B0", 1e-3))
            PYR_T0 = onp.cumsum([0] + [r_ + h_ for _l, r_, h_ in PYRS])       # start trajectory of each stage

            def pyr_sched(t_b):                        # -> ({level: weight}, in a ramp?, stage index)
                k_ = int(min(onp.searchsorted(PYR_T0, t_b, side="right") - 1, len(PYRS) - 1)); l_, r_, _h = PYRS[k_]; dt_ = t_b - PYR_T0[k_]
                if dt_ >= r_:
                    return {l_: 1.0}, False, k_
                be_ = float(_B0 ** (1.0 - dt_ / r_))
                # MU_J_PYR_MIX=1: the first version's hand-over, w_prev = 1 - beta. It FAILED (9.179): the coarse level at full weight keeps its shell-averaged
                # curvature in the phase mass (c_3 ~ 400-1500 at k 0.11-0.16 from a few aliased combinations), so the directions the finer level has to fit are
                # ~30x too heavy; U_lik,2 fell 5x by beta 0.06 where a ramp from the prior falls 50x, U ended 1.1e5 above equilibrium and theta ran to
                # sigma_8 1.0. Default: the finer level is ramped ALONE from beta = b0 (the coarse level's phases loosen and are re-captured as beta rises);
                # what the coarse stage hands over is the COSMOLOGY, held through the ramp.
                return ({l_: be_} if (k_ == 0 or os.environ.get("MU_J_PYR_MIX") != "1") else {PYRS[k_ - 1][0]: 1.0 - be_, l_: be_}), True, k_
            PYR_VG = {}

            def pyr_vg(levs):                          # one compiled value-and-gradient per set of active levels; the forward is shared between them
                if levs not in PYR_VG:
                    def _U(s_, p_, d_, w_):
                        Sv_, vf_, tb_ = PK(p_); G_ = GCH(s_, Sv_, vf_, tb_)
                        if _POISLIK:                   # 9.186: the anneal's levels under the Poisson likelihood = block cells of 2^l fine cells
                            return 0.5 * jnp.sum(s_ * s_) + sum(w_[i_] * _pois_nll(G_, p_[3:3 + NCO], d_, 2 ** l_) for i_, l_ in enumerate(levs))
                        return 0.5 * jnp.sum(s_ * s_) + sum(w_[i_] * 0.5 * M.BIAS_NORMAL_LEV(G_, d_, l_)[2] for i_, l_ in enumerate(levs))
                    PYR_VG[levs] = jax.jit(jax.value_and_grad(_U, argnums=(0, 1)))
                return PYR_VG[levs]

            def pyr_set(t_b):                          # install the schedule of trajectory t_b: weights and phase mass (module globals read by UG / Msq / Minv)
                global PYR_W, PYR_RAMP, Mr, sqM, iM, OMG
                w_, PYR_RAMP, k_ = pyr_sched(t_b); ch_ = w_ != PYR_W; PYR_W = w_
                Mr = 1.0 + sum(v_ * (PYR_MR[l_] - 1.0) for l_, v_ in w_.items()); sqM, iM = jnp.sqrt(Mr), 1.0 / Mr; OMG = 1.0 / jnp.sqrt(Mr); return ch_
            Mr = PYR_MR[PYRS[-1][0]]                   # the sampling level's mass: for the cosmology move's map (a_tm) and anything built before the loop
        # 9.177: LIKELIHOOD TEMPERING of the burn-in, MU_J_BETA="b0:T": U = 1/2 |s|^2 + beta U_lik (theta priors untempered), beta = b0^(1 - t / T)
        # for trajectory t < T, 1 after; the phase mass follows, M = 1 + beta (c - 1). At small beta the posterior is close to the prior, a start drawn
        # from it is close to equilibrium in EVERY shell, and theta mixes along the ridge quickly; beta then rises slowly enough for the state to track the
        # narrowing posterior. Trajectories with beta < 1 are burn-in (recorded as rec["beta"]); only beta = 1 samples the target.
        MR1 = Mr; BETA_T = (float(os.environ["MU_J_BETA"].split(":")[0]), int(os.environ["MU_J_BETA"].split(":")[1])) if os.environ.get("MU_J_BETA") else None
        beta_of = (lambda t_b: 1.0 if (BETA_T is None or t_b >= BETA_T[1]) else float(BETA_T[0] ** (1.0 - t_b / BETA_T[1])))
        BETA = beta_of(0)
        if BETA < 1.0:
            Mr = 1.0 + BETA * (MR1 - 1.0)
        MR_TM = MR1                                    # the beta = 1 / sampling-level mass: the cosmology move's map is built from it (a tempered mass gave a ~ 0)
        if PYRS:
            pyr_set(0)
        sqM, iM = jnp.sqrt(Mr), 1.0 / Mr
        BL = None                                      # 9.109: local mass M = B K B (B real-space, mean(B^2) = 1; 9.12 item 4), from jstiff's local.npz
        if os.environ.get("MU_J_LOCAL") == "1" and MODE == "jhmc" and (JD / "local.npz").exists():
            BL = jnp.asarray(onp.load(JD / "local.npz")["B"])
        Kh = lambda v_: JS.kfilter(v_, sqM, M.SHAPE)  # K^1/2
        Msq = (lambda z_: BL * Kh(z_)) if BL is not None else Kh                                   # M^1/2 z   (L = B K^1/2)
        Minv = (lambda p_: JS.kfilter(p_ / BL, iM, M.SHAPE) / BL) if BL is not None else (lambda p_: JS.kfilter(p_, iM, M.SHAPE))   # M^-1 p
        kk = KMG; BANDS = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9)]

        def pfull(y):
            q = p0.copy(); q[FREE] = p0[FREE] + SDT * onp.asarray(y); return q
        # MU_J_BOX = "lo1,..;hi1,.." (9.132): the flat prior box of the FREE parameters (default: the module's LO / HI) -- e.g. the SBI bank's box
        JLO, JHI = ([onp.array([float(v) for v in t_.split(',')]) for t_ in os.environ['MU_J_BOX'].split(';')] if os.environ.get('MU_J_BOX') else (LO[FREE], HI[FREE]))
        if len(JLO) < NF:                              # a box given for the first parameters only: the remaining free ones keep the module's range (coefficients: mean +- 6 sd)
            JLO, JHI = onp.r_[JLO, LO[FREE][len(JLO):]], onp.r_[JHI, HI[FREE][len(JHI):]]
        # MU_J_G=1 (9.108 b): the fluctuation also RESCALES with theta, state-independently: s = s0 + B (p - p0) + G(theta) r,
        # G_k = (S_k(theta0) / S_k(theta))^a_k, a_k = 1 - 1/c_k (c = the measured shell curvature, jcal); unit at theta0. Jacobian
        # prod G_k -> U += sum_k w_k a_k (ln S_k(theta) - ln S_k(theta0)) (w = rfft multiplicity), a function of theta only (9.20 fix A).
        # 9.175 (user, 2026-11-27: "Use the P(k) posterior as the cosmology prior"): MU_J_PKPRIOR=<infl> adds the Gaussian N(mean, cov x infl^2) of the SAME data's
        # P(k)-only posterior samples (MU_J_PKPOST) to the target as the prior of the first three parameters. It COUNTS THE P(k) INFORMATION TWICE at infl = 1
        # (the field likelihood contains it): the chain records the prior (chain json "pkprior"), so it can be divided out by importance weights afterwards.
        PKPR = None
        if os.environ.get("MU_J_PKPRIOR") and os.environ.get("MU_J_PKPOST"):
            _th = onp.load(os.environ["MU_J_PKPOST"])["theta"].astype(float); PKPR = (_th.mean(0), onp.linalg.inv(onp.cov(_th.T) * float(os.environ["MU_J_PKPRIOR"]) ** 2))
            assert list(FREE[:3]) == [0, 1, 2]; log(f"[jhmc] P(k)-posterior PRIOR on (omega_m, ln A, h): mean {onp.round(PKPR[0], 5)}, sd {onp.round(onp.sqrt(onp.diag(onp.linalg.inv(PKPR[1]))), 5)} (inflation {os.environ['MU_J_PKPRIOR']})")
        USEG = os.environ.get("MU_J_G", "0") == "1" and CAL is not None
        if USEG:
            a_k = jnp.asarray(1.0 - 1.0 / onp.maximum(onp.asarray(Mr), 1.0)); nz_ = M.SHAPE[-1]
            wk = onp.full(onp.asarray(KMG).shape, 2.0); wk[..., 0] = 1.0
            if nz_ % 2 == 0:
                wk[..., -1] = 1.0
            wk = jnp.asarray(wk); lnS_ = lambda q3: jnp.log(jnp.where(T3.K0, 1.0, T3.S_k(q3)))
            lnS0 = lnS_(jnp.asarray(p0[:3])); Gf = lambda q3: jnp.where(T3.K0, 1.0, jnp.exp(a_k * (lnS0 - lnS_(q3))))
            Gj = jax.jit(Gf)
            extra_g = jax.jit(jax.grad(lambda q3, gs_, r_: jnp.vdot(gs_, JS.kfilter(r_, Gf(q3), M.SHAPE)) + jnp.sum(wk * a_k * (lnS_(q3) - lnS0))))
            ldet = jax.jit(lambda q3: jnp.sum(wk * a_k * (lnS_(q3) - lnS0)))
        ARM = "plain" if not USEB else ("shiftg" if USEG else "shift")
        log(f"[jhmc] fluctuation rescaling G(theta): {'ON' if USEG else 'off'}; arm {ARM}")

        def field(y, r):
            sh = s0 + sum(float(SDT[k_] * y[k_]) * B[k_] for k_ in range(NF))
            return sh + (JS.kfilter(r, Gj(jnp.asarray(pfull(y)[:3])), M.SHAPE) if USEG else r)

        def UG(y, r):                                  # U and gradients w.r.t. (y, r); y = (p_free - p0_free) / SDT
            q = pfull(y)
            if onp.any(q[FREE] < JLO) or onp.any(q[FREE] > JHI):
                return onp.inf, None, None, None
            sv = field(y, r)
            if os.environ.get("MU_J_PRIORONLY") == "1":
                # 9.161 exactness test: the likelihood OFF, U = 1/2 |s|^2 -> the target is theta uniform in the box x unit-Gaussian phases, whatever the coordinates
                u, gs, gp = 0.5 * jnp.vdot(sv, sv), sv, onp.zeros(len(q))
            else:
                if PYRS:
                    _lv = tuple(sorted(PYR_W)); u, (gs, gp) = pyr_vg(_lv)(sv, jnp.asarray(q), d, jnp.asarray([PYR_W[l_] for l_ in _lv]))
                else:
                    u, (gs, gp) = vgc(sv, jnp.asarray(q), d, TK_)
                if BETA < 1.0:                             # 9.177: tempered likelihood (the s prior 1/2 |s|^2 is inside vgc's U)
                    _ps = 0.5 * float(jnp.vdot(sv, sv)); u = _ps + BETA * (float(u) - _ps); gs = sv + BETA * (gs - sv); gp = BETA * onp.asarray(gp)
            gp = onp.asarray(gp)[FREE].copy()
            for k_ in cfree:
                jj = FREE[k_]; u = u + 0.5 * (q[jj] - BMU[jj - 3]) ** 2 / BSD[jj - 3] ** 2; gp[k_] += (q[jj] - BMU[jj - 3]) / BSD[jj - 3] ** 2
            if PKPR is not None:
                _dq = q[:3] - PKPR[0]; u = u + 0.5 * float(_dq @ PKPR[1] @ _dq); gp[:3] += PKPR[1] @ _dq
            gy = gp + onp.array([float(jnp.vdot(b_, gs)) for b_ in B])
            if USEG:                                   # theta-dependence through G r and the Jacobian; the r-gradient is G^T gs = G gs
                q3 = jnp.asarray(q[:3]); eg = onp.asarray(extra_g(q3, gs, r)); u = u + float(ldet(q3))
                for k_, jj in enumerate(FREE):
                    if jj < 3:
                        gy[k_] += eg[jj]
                gs = JS.kfilter(gs, Gj(q3), M.SHAPE)
            return float(u), SDT * gy, gs, sv

        def temp(sv, gs):                              # 9.20 gate B: configurational temperature per k band, sum Re(s* dU/ds) / N_dof -> 1
            S_, G_ = jnp.fft.rfftn(sv), jnp.fft.rfftn(gs); w_ = jnp.real(jnp.conj(S_) * G_) / sv.size
            return [float(jnp.sum(jnp.where((kk >= a_) & (kk < b_), w_, 0)) / jnp.sum((kk >= a_) & (kk < b_))) for a_, b_ in BANDS]
        rng = onp.random.default_rng(int(os.environ.get("MU_J_SEED", 0))); tag = os.environ.get("MU_J_TAG", "a")
        white = lambda: jnp.asarray(rng.standard_normal(M.SHAPE))
        y = onp.array([float(v) for v in os.environ["MU_J_Y0"].split(",")]) if os.environ.get("MU_J_Y0") else onp.zeros(NF)
        if os.environ.get("MU_J_BOXSTART"):             # 9.186 truth-free start without a P(k) posterior: theta drawn uniformly in the central fraction MU_J_BOXSTART of the
            _u = onp.random.default_rng(int(os.environ.get("MU_J_SEED", 0)) * 7919 + 13).uniform(-1.0, 1.0, NF)   # flat prior box (centre + frac x half-width x U(-1, 1)), by MU_J_SEED;
            YPK = (0.5 * (JLO + JHI) + float(os.environ["MU_J_BOXSTART"]) * 0.5 * (JHI - JLO) * _u - p0[FREE]) / SDT; log(f"[jhmc] BOX start (truth-free): free parameters {onp.round(p0[FREE] + SDT * YPK, 4)}")   # carried to it as a P(k) start is
        if os.environ.get("MU_J_PKSTART") == "1":
            # 9.161 (option 3): theta starts at a draw of the SAME data's P(k)-only posterior (MU_J_PKPOST, cosmo3_dm_pk_baseline.py samples; truth-free;
            # used for the start and the scales only, never added to the target), the draw picked by MU_J_SEED
            _pk0 = onp.load(os.environ["MU_J_PKPOST"])["theta"].astype(float); _pkm = _pk0.mean(0); YPK = (_pkm + float(os.environ.get("MU_J_PKSTART_SCALE", 1.0)) * (_pk0[(int(os.environ.get("MU_J_SEED", 0)) * 7919) % len(_pk0)] - _pkm) - p0[FREE]) / SDT   # MU_J_PKSTART_SCALE (9.175): the draw's offset from the P(k) mean scaled (0.5: the field posterior is ~half as wide along the degenerate axis; full draws start at the box edge)
        if os.environ.get("MU_J_START", "truth") == "truth":   # self-mock: (p_true, s_true) IS an exact joint-posterior draw (data drawn from the prior),
            r = s_true - s0                                     # the equilibrium start; with MU_J_Y0 the shifted arm sits on the ridge, the plain one at s_true
        else:                                                   # warm Laplace-scale draw r ~ N(0, (1+F)^-1) (measured 2026-11-10: NOT equilibrium at k < 0.2,
            r = JS.kfilter(white(), 1.0 / sqM, M.SHAPE)          # temperature -4.7 .. -10 at k < 0.1: the stored Fisher underestimates the low-k curvature)
            if os.environ.get("MU_J_START") == "temper":
                # 9.177: the Wiener constrained realisation AT THE STARTING beta: mean = the beta = 1 data MAP shrunk mode by mode, s0 x [beta F / (1 + beta F)] /
                # [F / (1 + F)] with 1 + F = the measured curvature c, plus a draw with the beta-posterior's variance 1 / (1 + beta F)
                _fac = jnp.where(MR1 > 1.0 + 1e-6, (Mr - 1.0) / Mr * MR1 / jnp.maximum(MR1 - 1.0, 1e-6), 0.0)
                r = JS.kfilter(s0, _fac, M.SHAPE) - s0 + JS.kfilter(white(), 1.0 / jnp.sqrt(Mr), M.SHAPE)
                log(f"[jhmc] tempered start at beta {BETA:.3g} (ramp to 1 over {BETA_T[1] if BETA_T else 0} trajectories)" if not PYRS else f"[jhmc] pyramid anneal start: stages {PYRS}, weights {PYR_W}")
            if os.environ.get("MU_J_START") == "cr":
                # 9.175: the CONSTRAINED REALISATION (Hoffman-Ribak; the project's standing start for field-level samplers): a prior draw xi, a mock of it at
                # the expansion point with this likelihood's own noise, the mock's MAP m_xi by the SAME recipe as the data MAP (same start file, same
                # iterations), and r = xi - m_xi about the data MAP. Exact for a linear estimator at fixed theta, whatever the estimator's convergence; the
                # mode-by-mode variance is the estimator's own error, with its correlations between modes -- which the Laplace draw (1 / c_k per mode: 0.5-0.75
                # of the power at k 0.15-0.3) and the power-deficit fill (energy 5.4x the equilibrium value, the k 0.3-0.4 shell heated to 1.5-1.9) both miss.
                # One MAP per chain (~40 minutes), cached in cr_<tag>.npy.
                _fcr = JD / f"cr_{tag}.npy"
                if _fcr.exists():
                    r = jnp.asarray(onp.load(_fcr))
                else:
                    _dx, _sx = sim_at(777000 + int(os.environ.get("MU_J_SEED", 0)), p0); _src = jnp.asarray(onp.load(os.environ["MU_J_S0"]).astype(onp.float64))
                    _mx, _ux, _gx = map_c(_dx, p0, int(os.environ.get("MU_J_NIT", 150)), f" cr {tag}", s0=_src); r = _sx - _mx
                    _tf = JD / f"cr_{tag}.tmp.npy"; onp.save(_tf, onp.asarray(r)); os.replace(_tf, _fcr); log(f"[jhmc] {tag}: constrained-realisation start built: mock MAP U {_ux:.1f}; |r|^2 / N {float(jnp.mean(r * r)):.4f}")
            if os.environ.get("MU_J_START") == "fill":
                # 9.175: the fluctuation about the data MAP drawn with the variance the MAP LACKS, shell by shell: r_k ~ N(0, 1 - P_MAP(k)) (P_MAP = the MAP's
                # power per mode; a posterior sample has unit power in every shell, the MAP 0.85 / 0.65 / 0.28 at k 0.1-0.15 / 0.15-0.2 / 0.2-0.3). The Laplace
                # draw (variance 1 / c_k, c = the per-mode curvature) leaves those partially constrained shells at 0.75 / 0.5 of their power and HMC with the
                # mass c takes > 700 trajectories to fill them (still 0.85-0.9 then), the cosmology compensating meanwhile (sigma_8 0.78-0.79).
                _F0 = onp.abs(onp.fft.rfftn(onp.asarray(s0))) ** 2 / s0.size; _kk = onp.asarray(KMG); _be = onp.linspace(0, _kk.max() * 1.0001, 61); _ib = onp.clip(onp.digitize(_kk, _be) - 1, 0, 59)
                _pm = onp.bincount(_ib.ravel(), _F0.ravel(), 60) / onp.maximum(onp.bincount(_ib.ravel(), minlength=60), 1); _kc = 0.5 * (_be[1:] + _be[:-1])
                r = JS.kfilter(white(), jnp.asarray(onp.sqrt(onp.clip(1.0 - onp.interp(_kk, _kc, _pm), 0.0, 1.0))), M.SHAPE)
                log(f"[jhmc] start = MAP + power-deficit fill: MAP power per mode at k {onp.round(_kc[:8], 3)}: {onp.round(_pm[:8], 3)}")
            if os.environ.get("MU_J_START") == "map":
                # 9.148 (user: "use MAP-start for unknown phases"): the phases start AT the data MAP of the expansion point (r = 0), theta at MU_J_Y0
                r = jnp.zeros(M.SHAPE)
        if MODE == "jstiff" and os.environ.get("MU_J_GCHECK") == "1":   # 9.110: is the gradient the gradient of U? directional FD of U vs g.v
            u0_, gy0_, gs0_, sv0_ = UG(y, r); mlo = jnp.asarray((KMG <= 0.3).astype(onp.float64))
            dirs = {"white": white(), "k<=0.3": JS.kfilter(white(), mlo, M.SHAPE), "M^-1 p (leapfrog velocity)": Minv(Msq(white())), "k>0.4": JS.kfilter(white(), jnp.asarray((KMG > 0.4).astype(onp.float64)), M.SHAPE)}
            for lab, v_ in dirs.items():
                v_ = v_ / jnp.linalg.norm(v_); gv = float(jnp.vdot(gs0_, v_)); row = []
                for hh in [1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0]:
                    up = UG(y, r + hh * v_)[0]; um = UG(y, r - hh * v_)[0]; fd = (up - um) / (2 * hh); row.append((hh, fd, (fd - gv) / abs(gv), (up + um - 2 * u0_) / hh ** 2))
                log(f"[gcheck] {lab}: g.v {gv:+.6e}; " + "; ".join(f"h {a_:g}: FD {b_:+.6e} rel {c_:+.1e} curv {d_:.3g}" for a_, b_, c_, d_ in row))
            sys.exit(0)
        if MODE == "jstiff":                           # 9.109 (9.12's diagnosis on this geometry): the leapfrog's limiting direction and the local mass
            HA = float(os.environ.get("MU_J_HABS", 0.3)); NPI = int(os.environ.get("MU_J_NPI", 30))
            def Av(v_):                                # Hessian-vector product of U in r at the start state: gradient difference at a FIXED absolute step
                n_ = float(jnp.linalg.norm(v_)); a_ = UG(y, r + HA * v_ / n_)[2]; b_ = UG(y, r - HA * v_ / n_)[2]; return (a_ - b_) / (2 * HA) * n_
            kb = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 9)]
            def describe(u_, lab):
                U2 = jnp.abs(jnp.fft.rfftn(u_)) ** 2; tot = float(jnp.sum(U2)); x2 = u_ ** 2
                pr = float(jnp.sum(x2) ** 2 / (u_.size * jnp.sum(x2 ** 2)))
                log(f"[jstiff] {lab}: participation ratio {pr:.2e} (~{pr * u_.size:.0f} cells); k power " + " ".join(f"{a_:g}-{b_:g} {float(jnp.sum(jnp.where((KMG >= a_) & (KMG < b_), U2, 0))) / tot:.2f}" for a_, b_ in kb))
            def power(Lf, Lt, lab):                    # top eigenvalue of L^-1 A L^-T (= of M^-1 A), L^-1 = Lf, L^-T = Lt
                v_ = white(); v_ = v_ / jnp.linalg.norm(v_); lam = 0.0
                for it in range(NPI):
                    w_ = Lf(Av(Lt(v_))); lam = float(jnp.vdot(v_, w_)); v_ = w_ / jnp.linalg.norm(w_)
                    if it % 5 == 4:
                        log(f"[jstiff] {lab} it {it + 1}: lambda {lam:.1f}  (linear leapfrog bound 2/sqrt = {2 / onp.sqrt(max(lam, 1e-9)):.3f})")
                u_ = Lt(v_); describe(u_, f"{lab} top direction"); return lam, u_
            iKh = lambda v_: JS.kfilter(v_, 1.0 / sqM, M.SHAPE)
            lam0, u0 = power(iKh, iKh, "k-mass") if int(os.environ.get("MU_J_NPI0", NPI)) > 0 else (float("nan"), white())
            # w(x): local likelihood curvature, Hutchinson diag of (A - I) on probes band-limited to the stiff band, smoothed
            mb = jnp.asarray(((KMG >= float(os.environ.get("MU_J_WKLO", 0.2))) & (KMG < float(os.environ.get("MU_J_WKHI", 0.6)))).astype(onp.float64)); wacc = jnp.zeros(M.SHAPE)
            NH = int(os.environ.get("MU_J_NHUT", 8))
            for _h in range(NH):
                v_ = JS.kfilter(jnp.sign(white()), mb, M.SHAPE); wacc = wacc + v_ * (Av(v_) - v_)
            sm = float(os.environ.get("MU_J_WSM", 2.0)) * M.DX; gk = jnp.exp(-0.5 * (KMG * sm) ** 2)
            wv = JS.kfilter(wacc / NH, gk, M.SHAPE)
            band_var = float(jnp.mean(JS.kfilter(jnp.sign(white()), mb, M.SHAPE) ** 2)); w_loc = jnp.maximum(wv / band_var, 0.0)
            log(f"[jstiff] local curvature w(x): mean {float(w_loc.mean()):.3f} p99 {float(jnp.percentile(w_loc, 99)):.2f} p99.99 {float(jnp.percentile(w_loc, 99.99)):.2f} max {float(w_loc.max()):.2f}; "
                f"top-direction weight in the top 0.1% w cells {float(jnp.sum(jnp.where(w_loc > jnp.percentile(w_loc, 99.9), u0 ** 2, 0)) / jnp.sum(u0 ** 2)):.3f}")
            Bx = jnp.sqrt(1.0 + w_loc); Bx = Bx / jnp.sqrt(jnp.mean(Bx ** 2))   # mean(B^2) = 1: the large-scale mass unchanged (9.12's pitfall)
            lam1, u1 = power(lambda v_: iKh(v_ / Bx), lambda v_: iKh(v_) / Bx, "local mass")
            onp.savez(JD / "local.npz", B=onp.asarray(Bx), w=onp.asarray(w_loc)); log(f"[jstiff] lambda_max k-mass {lam0:.1f} -> local mass {lam1:.1f}; B range {float(Bx.min()):.3f}-{float(Bx.max()):.3f}")
            sys.exit(0)
        if _POISLIK and (MODE == "jcal" or os.environ.get("MU_J_START", "truth") == "truth"):
            pois_report(field(y, r), jnp.asarray(pfull(y)), d)
        if MODE == "jcal":                             # 9.108: measured masses at the start state: per-band phase curvature (HVP Rayleigh, gradient
            EPSD = 3e-3; nr = float(jnp.linalg.norm(field(y, r)))   # differences at the CIC plateau, 9.107) and the theta CONDITIONAL Hessian at fixed r
            def gsd(v_):
                v_ = v_ / jnp.linalg.norm(v_); e_ = EPSD * nr; a_ = UG(y, r + e_ * v_)[2]; b_ = UG(y, r - e_ * v_)[2]; return (a_ - b_) / (2 * e_), v_
            ed = onp.r_[0.0, 0.03, onp.arange(0.05, 0.31, 0.025), 0.35, 0.4, 0.5, 0.7, 1.0, 1.6]; bk, bc = [], []
            for a_, b_ in (zip(ed[:-1], ed[1:]) if not (USEG or os.environ.get("MU_J_CALMU") or os.environ.get("MU_J_CAL_STATE")) else []):   # the G arm / the mu calibration reuse the measured bands
                m_ = jnp.asarray(((KMG >= a_) & (KMG < b_)).astype(onp.float64)); vals = []
                for _rep in range(int(os.environ.get("MU_J_CALREP", 2))):
                    Av, v_ = gsd(JS.kfilter(white(), m_, M.SHAPE)); vals.append(float(jnp.vdot(v_, Av)))
                bk.append(0.5 * (a_ + b_)); bc.append(max(float(onp.mean(vals)), 1.0)); log(f"[jcal] band {a_:.3f}-{b_:.3f}: curvature {onp.round(vals, 2)}  (stored 1+F mean {float(jnp.sum(Mr * m_) / jnp.sum(m_)):.2f})")
            if os.environ.get("MU_J_CALMU"):           # 9.109: curvature in (k, mu) bins below k 0.35 -> cal2.json (cal.json untouched: running chains read it)
                me_ = onp.linspace(0, 1, int(os.environ["MU_J_CALMU"]) + 1); ke_ = ed[ed <= 0.35 + 1e-9]; cv2 = onp.ones((len(ke_) - 1, len(me_) - 1))
                for i_, (a_, b_) in enumerate(zip(ke_[:-1], ke_[1:])):
                    for j_, (c_, e2_) in enumerate(zip(me_[:-1], me_[1:])):
                        msk = (onp.asarray(KMG) >= a_) & (onp.asarray(KMG) < b_) & (MU_K >= c_) & (MU_K < e2_ + (1e-9 if j_ == len(me_) - 2 else 0))
                        if msk.sum() == 0:
                            cv2[i_, j_] = onp.nan; continue
                        vals = [float(jnp.vdot(*(lambda Av_v: (Av_v[1], Av_v[0]))(gsd(JS.kfilter(white(), jnp.asarray(msk.astype(onp.float64)), M.SHAPE))))) for _ in range(int(os.environ.get("MU_J_CALREP", 2)))]
                        cv2[i_, j_] = max(float(onp.mean(vals)), 1.0)
                    log(f"[jcal] k {a_:.3f}-{b_:.3f}: curvature by mu bin {onp.round(cv2[i_], 2)}")
                for j_ in range(cv2.shape[1]):             # empty (k, mu) cells (lowest shells): the nearest filled mu bin
                    for i_ in range(cv2.shape[0]):
                        if not onp.isfinite(cv2[i_, j_]):
                            row = cv2[i_]; ok_ = onp.where(onp.isfinite(row))[0]; cv2[i_, j_] = row[ok_[onp.argmin(abs(ok_ - j_))]] if len(ok_) else 1.0
                (JD / "cal2.json").write_text(json.dumps(dict(k_edges=ke_.tolist(), mu_edges=me_.tolist(), curv=cv2.tolist()), indent=1)); sys.exit(0)
            if os.environ.get("MU_J_CAL_STATE"):
                # 9.161 c (found by the re-centring test): the conditional Hessian measured at the warm start draw is NOT the equilibrium one (indefinite, and
                # the eigenvalue floor then gives a far too heavy theta mass). MU_J_CAL_STATE = a chain's state npz: measure Hy at that (equilibrated) state;
                # the band curvatures are kept, the warm-state Hessian is kept under Hy_<arm>_warm.
                _zs = onp.load(os.environ["MU_J_CAL_STATE"]); y = onp.asarray(_zs["y"], float)[:NF]; r = jnp.asarray(_zs["r"])
            Hy = onp.zeros((NF, NF)); hstep = 0.05
            for k_ in range(NF):
                e_ = onp.eye(NF)[k_] * hstep; Hy[:, k_] = (UG(y + e_, r)[1] - UG(y - e_, r)[1]) / (2 * hstep)
            Hy = 0.5 * (Hy + Hy.T); w_ = onp.linalg.eigvalsh(Hy)
            log(f"[jcal] theta conditional Hessian (y units = MUSE sd) arm {ARM}: diag {onp.round(onp.diag(Hy), 2)} eig {onp.round(w_, 2)} -> conditional sd / MUSE sd {onp.round(1 / onp.sqrt(onp.diag(Hy)), 3)}")
            fo = JD / "cal.json"; out_ = json.loads(fo.read_text()) if fo.exists() else {}
            if bk:
                out_.update(band_k=bk, band_curv=bc)
            if os.environ.get("MU_J_CAL_STATE") and f"Hy_{ARM}" in out_ and f"Hy_{ARM}_warm" not in out_:
                out_[f"Hy_{ARM}_warm"] = out_[f"Hy_{ARM}"]
            out_[f"Hy_{ARM}"] = Hy.tolist(); fo.write_text(json.dumps(out_, indent=1)); sys.exit(0)
        # 9.187 (user: "step along this direction with calibrated weight"): MU_J_MY_FISH=<fisher_gn.json> -> the theta mass = the calibrated MARGINAL Fisher (phases
        # integrated out; y units) instead of the conditional Hessian floored at 5% of its largest eigenvalue (which weighs the sigma_8 - bias valley and the ridge with
        # the fixed-phase curvature's floor). 3 free parameters: the bias-held block (MU_J_MY_FISH_B=held) or the bias-marginalised Schur complement (=marg).
        # Eigenvalues floored at the ABSOLUTE MU_J_MY_FLOOR (0.08 in y units: at 0.016 the first trajectory at eps 0.058 gave dH +1614 --
        # the fixed-phase curvature along the softest marginal direction is ~100x its marginal one, so its frequency is ~sqrt(H / M)). Never re-measured.
        _MYF = None
        if os.environ.get("MU_J_MY_FISH"):
            _zf = json.loads(Path(os.environ["MU_J_MY_FISH"]).read_text()); _Ff = onp.array(_zf["F_marg"]); assert onp.allclose(_zf["sd_y"][:NF], SDT[:NF]), "MU_J_MY_FISH: the Fisher's y units differ from MU_J_SD"
            if NF == 3 and _Ff.shape[0] == 4:
                _Ff = onp.linalg.inv(onp.linalg.inv(_Ff)[:3, :3]) if os.environ.get("MU_J_MY_FISH_B", "marg") == "marg" else _Ff[:3, :3]
            _wf, _Vf = onp.linalg.eigh(_Ff[:NF, :NF]); _MYF = _Vf @ onp.diag(onp.maximum(_wf, float(os.environ.get("MU_J_MY_FLOOR", 0.08)))) @ _Vf.T
            log(f"[jhmc] theta mass = the calibrated marginal Fisher {os.environ['MU_J_MY_FISH']}: eig {onp.round(_wf, 4)} -> mass eig {onp.round(onp.linalg.eigvalsh(_MYF), 4)}")
        My = onp.eye(NF)
        if CAL and f"Hy_{ARM}" in CAL and os.environ.get("MU_J_MY", "1") == "1":   # dense theta mass = this arm's conditional Hessian
            Hy_ = onp.asarray(CAL[f"Hy_{ARM}"])[:NF, :NF]; w_, V_ = onp.linalg.eigh(Hy_); My = _MYF if _MYF is not None else V_ @ onp.diag(onp.maximum(w_, 0.05 * w_.max())) @ V_.T
        CYPK = None
        if os.environ.get("MU_J_PKPOST"):
            # 9.161 (option 3): the P(k)-only posterior covariance of the same data, in y units. MU_J_MY_PK=1: each eigen-direction of the conditional
            # Hessian keeps its eigenvalue where that is larger than the P(k) precision along it, and takes the P(k) precision otherwise (the old floor,
            # 5% of the largest eigenvalue, made the weak direction ~50x too heavy: 0.1 y per trajectory against a width of several y)
            CYPK = onp.cov(((onp.load(os.environ["MU_J_PKPOST"])["theta"].astype(float) - p0[FREE]) / SDT).T)
            if os.environ.get("MU_J_MY_PK") == "1":
                _P = onp.linalg.inv(CYPK); w_, V_ = onp.linalg.eigh(My); fl_ = onp.array([V_[:, i_] @ _P @ V_[:, i_] for i_ in range(NF)])
                if CAL and f"Hy_{ARM}" in CAL:
                    w_, V_ = onp.linalg.eigh(onp.asarray(CAL[f"Hy_{ARM}"])[:NF, :NF]); fl_ = onp.array([V_[:, i_] @ _P @ V_[:, i_] for i_ in range(NF)])
                My = V_ @ onp.diag(onp.maximum(w_, fl_)) @ V_.T
                log(f"[jhmc] theta mass from the conditional Hessian floored by the P(k) precision: Hessian eigenvalues {onp.round(w_, 2)}, P(k) precision along them {onp.round(fl_, 3)} -> mass eigenvalues {onp.round(onp.maximum(w_, fl_), 3)}")
        if _MYF is not None:
            My = _MYF
        LMy = onp.linalg.cholesky(My); iMy = onp.linalg.inv(My)
        NTM = int(os.environ.get("MU_J_TMOVE", 0))
        NBM = int(os.environ.get("MU_J_BMOVE", 0)) if (1 in FREE and 3 in FREE) else 0; BMS = [float(os.environ.get("MU_J_BMOVE_SD", 0.03))]; BMN = [0]; _IA, _IB = (FREE.index(1), FREE.index(3)) if NBM else (0, 0)
        PKST = os.environ.get("MU_J_PKSTART") == "1" or bool(os.environ.get("MU_J_BOXSTART"))
        if NTM or PKST:
            # 9.161 (option 2): NTM cosmology-only Metropolis moves after every trajectory. Proposal: y' = y + dy and the field rescaled mode by mode so that
            # the linear density of the data-dominated modes is unchanged, s' = Gm s, Gm_k = (S_k(theta) / S_k(theta'))^a_k, a_k = 1 - 1/c_k (c = the measured
            # phase curvature; a -> 0 where the prior dominates), i.e. r' = Gm (s0 + B y + r) - s0 - B y'. The map is its own inverse under dy -> -dy and its
            # Jacobian is prod Gm_k over the real degrees of freedom, so accept with min(1, exp(U - U' + sum_k w_k a_k (ln S_k(theta) - ln S_k(theta')))): exact.
            # One energy + gradient evaluation per move. Two proposal kinds alternate: the P(k) covariance shape (or the unit one), and its widest axis only.
            assert not USEG, "MU_J_TMOVE with MU_J_G is not built"
            a_tm = jnp.asarray(1.0 - 1.0 / onp.maximum(onp.asarray(MR_TM), 1.0)); wk_tm = onp.full(onp.asarray(KMG).shape, 2.0); wk_tm[..., 0] = 1.0
            if M.SHAPE[-1] % 2 == 0:
                wk_tm[..., -1] = 1.0
            wk_tm = jnp.asarray(wk_tm); lnS_tm = lambda q3: jnp.log(jnp.where(T3.K0, 1.0, T3.S_k(q3)))

            def _tmf(qa, qb):
                lr = lnS_tm(qa) - lnS_tm(qb); return jnp.where(T3.K0, 1.0, jnp.exp(a_tm * lr)), jnp.sum(wk_tm * a_tm * lr)
            tmf = jax.jit(_tmf)
            # 9.175: the map of the move, MU_J_TMOVE_MAP (every one is a state-independent affine map of s with Jacobian prod Gm_k or 1 -> the same exact rule):
            #   v0  s' = Gm s                                   (9.161: the data-dominated modes keep their linear density)
            #   v1  s' = Gm s + (mu' - Gm mu) s0                 the data MAP s0 (the mean) follows S^(1 - 2a), the fluctuation about it S^(-a) (linear Wiener theory)
            #   v2  s' = s + B dy                                (the response MAPs' directions only; no rescaling, Jacobian 1)
            #   v3  s' = s0 + B y' + Gm (s - s0 - B y)           (the mean along the response MAPs, the fluctuation rescaled)
            TMAP = os.environ.get("MU_J_TMOVE_MAP", "v0"); _lnS0 = lnS_tm(jnp.asarray(p0[:3]))
            _muf = jax.jit(lambda qa: jnp.where(T3.K0, 1.0, jnp.exp((1.0 - 2.0 * a_tm) * (lnS_tm(qa) - _lnS0))))
            _Bsum = lambda yy: sum(float(SDT[k_] * yy[k_]) * B[k_] for k_ in range(NF))

            #   v4  (9.175) the DATA-PROJECTED move. In linear theory the coarse data see s only through y = A S(theta) s (A = the level's blur + decimation,
            #       here its PERIODIC form so that everything is diagonal per coarse Fourier mode). With U(theta) = S A^T (A S^2 A^T)^-1/2 (orthonormal columns:
            #       the constrained direction of each coarse mode among its fine aliases), c = U^T s, w = s - U c:
            #           s' = R w + U' D c,   D = (A S^2 A^T)^1/2 (A S'^2 A^T)^-1/2,   R = the planar rotation U -> U' (R w = w - (U + U') (1 + U^T U')^-1 U'^T w)
            #       keeps y exactly (A S' s' = A S s), moves power between aliases by a ROTATION (no prior cost) and rescales ONE number per coarse mode, so its
            #       prior cost is that of the coarse band powers alone -- v0 rescales every fine mode of the shells the data touch (~4x more modes, larger shape
            #       change at high k: measured conditional width 0.47 y along an axis the P(k) posterior spans with sd 10 y). The reverse move is its inverse,
            #       ln J = sum over the coarse modes of ln D: the same exact acceptance rule.
            _LV = int(os.environ.get("OM_LIK_GPYR", 0))

            def _blp(x):
                for ax in range(3):
                    x = 0.25 * jnp.roll(x, 1, ax) + 0.5 * x + 0.25 * jnp.roll(x, -1, ax)
                return x

            def _Ap(x):
                for _ in range(_LV):
                    x = _blp(x)[::2, ::2, ::2]
                return x

            def _ApT(yc):
                for _ in range(_LV):
                    yc = _blp(jnp.zeros(tuple(2 * n_ for n_ in yc.shape), yc.dtype).at[::2, ::2, ::2].set(yc))
                return yc
            _Sf = lambda x, qa: JS.kfilter(x, jnp.where(T3.K0, 1.0, T3.S_k(qa)), M.SHAPE)
            _e0 = jnp.zeros(tuple(n_ >> _LV for n_ in M.SHAPE)).at[0, 0, 0].set(1.0)
            _lam = lambda qa, qb: jnp.real(jnp.fft.fftn(_Ap(_Sf(_Sf(_ApT(_e0), qa), qb))))          # eigenvalues of A S(qa) S(qb) A^T on the coarse Fourier grid
            _cf = lambda yc, fl: jnp.real(jnp.fft.ifftn(jnp.fft.fftn(yc) * fl))

            def _v4(sv1, qa, qb):
                la, lb, lab = _lam(qa, qa), _lam(qb, qb), _lam(qa, qb); ia, ib = 1.0 / jnp.sqrt(la), 1.0 / jnp.sqrt(lb)
                Ua = lambda c_: _Sf(_ApT(_cf(c_, ia)), qa); Ub = lambda c_: _Sf(_ApT(_cf(c_, ib)), qb); UbT = lambda x_: _cf(_Ap(_Sf(x_, qb)), ib)
                c_ = _cf(_Ap(_Sf(sv1, qa)), ia); w_ = sv1 - Ua(c_); tt = _cf(UbT(w_), 1.0 / (1.0 + lab * ia * ib)); D_ = jnp.sqrt(la / lb)
                return w_ - Ua(tt) + Ub(_cf(c_, D_) - tt), jnp.sum(jnp.log(D_))
            v4j = jax.jit(_v4)
            _B1, _BK = float(os.environ.get("MU_J_TMOVE_B1", 1.0)), float(os.environ.get("MU_J_TMOVE_BK", 0.4))
            _bk = _B1 / (1.0 + jnp.exp(-(jnp.log(jnp.maximum(KMG, 1e-6)) - onp.log(_BK)) / 0.15))                      # smooth step in ln k, width 0.15
            _lnSk = lambda qa: jnp.log(jnp.where(T3.K0, 1.0, T3.S_k(qa)))
            _Sfe = lambda x, qa, ex: JS.kfilter(x, jnp.exp(ex * _lnSk(qa)), M.SHAPE)                               # the filter S^ex

            def _v6(sv1, qa, qb):
                lam6 = lambda q1, q2: jnp.real(jnp.fft.fftn(_Ap(_Sfe(_Sfe(_ApT(_e0), q1, 1.0 - _bk), q2, 1.0 - _bk))))
                la, lb, lab = lam6(qa, qa), lam6(qb, qb), lam6(qa, qb); ia, ib = 1.0 / jnp.sqrt(la), 1.0 / jnp.sqrt(lb); S6 = lambda x_, q_: _Sfe(x_, q_, 1.0 - _bk)
                Ua = lambda c_: S6(_ApT(_cf(c_, ia)), qa); Ub = lambda c_: S6(_ApT(_cf(c_, ib)), qb); UbT = lambda x_: _cf(_Ap(S6(x_, qb)), ib)
                z1 = _Sfe(sv1, qa, _bk); c_ = _cf(_Ap(S6(z1, qa)), ia); w_ = z1 - Ua(c_); tt = _cf(UbT(w_), 1.0 / (1.0 + lab * ia * ib)); D_ = jnp.sqrt(la / lb)
                z2 = w_ - Ua(tt) + Ub(_cf(c_, D_) - tt)
                return _Sfe(z2, qb, -_bk), jnp.sum(jnp.log(D_)) + jnp.sum(wk_tm * _bk * (_lnSk(qa) - _lnSk(qb)))
            v6j = jax.jit(_v6)
            _BETA = onp.array([float(v_) for v_ in os.environ.get("MU_J_TMOVE_BETA", "0,0,0").split(",")]); _st7 = 1.0 / (1.0 + jnp.exp(-(jnp.log(jnp.maximum(KMG, 1e-6)) - onp.log(_BK)) / 0.15)); _n7 = float(jnp.sum(wk_tm * _st7))
            #   v5  = v4 with the one rescaling per coarse mode CALIBRATED ON THE NONLINEAR MODEL: D = (P_nl(K; theta) / P_nl(K; theta'))^1/2, P_nl = the emulator of
            #       the coarse EVOLVED band power (cosmo3_dm_pk_baseline.py PKB_EXPORT=1 -> emulator.npz, MU_J_TMOVE_EMU) instead of the linear A S^2 A^T: the move
            #       then keeps the evolved field's amplitude per k, not the linear one (v4's residual cost is the nonlinear response, 9.175 reach test). Exact
            #       for the same reason (any positive coarse-diagonal D with D(a, b) D(b, a) = 1).
            if os.environ.get("MU_J_TMOVE_EMU"):
                import itertools as _it
                _em = onp.load(os.environ["MU_J_TMOVE_EMU"]); _exps = [e_ for e_ in _it.product(range(int(_em["DEG"]) + 1), repeat=3) if sum(e_) <= int(_em["DEG"])]
                _nc = M.SHAPE[0] >> _LV; _kc1 = 2 * onp.pi * onp.fft.fftfreq(_nc, M.BOX / _nc); _KC = onp.sqrt(_kc1[:, None, None] ** 2 + _kc1[None, :, None] ** 2 + _kc1[None, None, :] ** 2)

                def _lnPc(q3):                         # ln P_nl on the coarse Fourier grid: the emulator's bins interpolated in |K| (flat beyond the end bins)
                    x_ = 2 * (onp.asarray(q3, float) - _em["LO"]) / (_em["HI"] - _em["LO"]) - 1; ft = onp.array([onp.prod([x_[a_] ** e_[a_] for a_ in range(3)]) for e_ in _exps])
                    return onp.interp(_KC, _em["KC"], ft @ _em["CF"])

                def _v5(sv1, qa, qb, D_):
                    la, lb, lab = _lam(qa, qa), _lam(qb, qb), _lam(qa, qb); ia, ib = 1.0 / jnp.sqrt(la), 1.0 / jnp.sqrt(lb)
                    Ua = lambda c_: _Sf(_ApT(_cf(c_, ia)), qa); Ub = lambda c_: _Sf(_ApT(_cf(c_, ib)), qb); UbT = lambda x_: _cf(_Ap(_Sf(x_, qb)), ib)
                    c_ = _cf(_Ap(_Sf(sv1, qa)), ia); w_ = sv1 - Ua(c_); tt = _cf(UbT(w_), 1.0 / (1.0 + lab * ia * ib))
                    return w_ - Ua(tt) + Ub(_cf(c_, D_) - tt)
                v5j = jax.jit(_v5)

            def tmap(kind, y1, y2, sv1):               # -> (r2, log-Jacobian)
                q1_, q2_ = pfull(y1), pfull(y2)
                if kind == "v4":
                    s2_, ld4 = v4j(sv1, jnp.asarray(q1_[:3]), jnp.asarray(q2_[:3])); return s2_ - s0 - _Bsum(y2), float(ld4)
                if kind == "v7":
                    # v7 = v0 x a rescaling of the SMALL-SCALE modes, s_k -> s_k exp(beta . dy) for k above MU_J_TMOVE_BK (smooth step): the coarse cells respond
                    # to the small-scale power at SECOND order (mode coupling; the reason the full Hessian is indefinite and the Gauss-Newton profile width, 0.9 y,
                    # is far below the chains' spread), so the degenerate direction is theta against the small-scale amplitude. beta (per unit y, MU_J_TMOVE_BETA
                    # = three numbers) is calibrated with the reach test. Diagonal and state-independent: exact, ln J += sum_k w_k step_k beta . dy.
                    Gm, ld = tmf(jnp.asarray(q1_[:3]), jnp.asarray(q2_[:3])); bd_ = float(onp.dot(_BETA, onp.asarray(y2) - onp.asarray(y1)))
                    return JS.kfilter(sv1, Gm * jnp.exp(bd_ * _st7), M.SHAPE) - s0 - _Bsum(y2), float(ld) + bd_ * _n7
                if kind == "v6":
                    # v6 = v4 in the variables z = S^b s (b_k = MU_J_TMOVE_B1 x a smooth step in k at MU_J_TMOVE_BK: 0 on large scales, B1 at high k): with b = 1 a
                    # mode keeps its LINEAR DENSITY when theta moves (prior cost, no change of the small-scale field), with b = 0 it keeps its whitened value
                    # (no prior cost, its linear density changes and leaks into the coarse cells through mode coupling). Calibrated with the reach test.
                    qa_, qb_ = jnp.asarray(q1_[:3]), jnp.asarray(q2_[:3]); s2_, ld6 = v6j(sv1, qa_, qb_); return s2_ - s0 - _Bsum(y2), float(ld6)
                if kind == "v5":
                    lD = 0.5 * (_lnPc(q1_[:3]) - _lnPc(q2_[:3])); lD[0, 0, 0] = 0.0
                    return v5j(sv1, jnp.asarray(q1_[:3]), jnp.asarray(q2_[:3]), jnp.asarray(onp.exp(lD))) - s0 - _Bsum(y2), float(lD.sum())
                Gm, ld = tmf(jnp.asarray(q1_[:3]), jnp.asarray(q2_[:3]))
                if kind == "v0":
                    return JS.kfilter(sv1, Gm, M.SHAPE) - s0 - _Bsum(y2), float(ld)
                if kind == "v1":
                    m1, m2 = _muf(jnp.asarray(q1_[:3])), _muf(jnp.asarray(q2_[:3])); return JS.kfilter(sv1, Gm, M.SHAPE) + JS.kfilter(s0, m2 - Gm * m1, M.SHAPE) - s0 - _Bsum(y2), float(ld)
                if kind == "v2":
                    return sv1 - s0 - _Bsum(y1), 0.0
                if kind == "v3":
                    return JS.kfilter(sv1 - s0 - _Bsum(y1), Gm, M.SHAPE), float(ld)
                raise ValueError(kind)
            _C = CYPK if CYPK is not None else onp.eye(NF)
            if NF > 3 and CYPK is None and os.environ.get("MU_J_TMOVE_BIAS") != "1":   # 9.184: the move's map compensates a change of the COSMOLOGY only (the linear spectrum); a bias
                _C = onp.diag(onp.r_[onp.ones(3), 1e-12 * onp.ones(NF - 3)])               # step has no such map and throttled the whole move (scales 0.1 against 0.3-0.7): bias moves in the leapfrog only
            if os.environ.get("MU_J_TMOVE_COV"):       # 9.175: the proposal shape from a calibration file (y units), e.g. the field-level chains' own covariance
                _C = onp.asarray(onp.load(os.environ["MU_J_TMOVE_COV"]), float)
            _we, _Ve = onp.linalg.eigh(_C)
            LTM = [onp.linalg.cholesky(_C), onp.sqrt(_we[-1]) * _Ve[:, -1:]]; TMS = [float(v) for v in os.environ.get("MU_J_TMOVE_SCALE", "0.2,0.3").split(",")]; TMN = [0, 0]; TMA = [0, 0]
            log(f"[jhmc] theta-only moves: {NTM} per trajectory; data-dominated weight a_k mean {float(jnp.mean(a_tm)):.3f} (modes with a > 0.5: {int(jnp.sum(a_tm > 0.5))}); proposal sd per parameter (y) {onp.round(onp.sqrt(onp.diag(_C)), 2)}, widest axis {onp.round(_Ve[:, -1], 3)} sd {onp.sqrt(_we[-1]):.2f}; start scales {TMS}")
        if os.environ.get("MU_J_FREEZE") == "1":       # diagnostic: theta held fixed (no theta kinetic energy), phases only
            iMy = onp.zeros_like(iMy)
        SPLIT = os.environ.get("MU_J_INT", "leapfrog") == "split"; OMG = 1.0 / jnp.sqrt(Mr)   # per-mode frequency of the exact part
        assert not (SPLIT and BL is not None), "the split integrator's exact rotation assumes a k-diagonal mass"
        log(f"[jhmc] masses: phase {'measured (k, mu) curvature' if CAL2 else ('measured shell curvature' if CAL else 'stored 1+F')}; theta mass diag {onp.round(onp.diag(My), 2)}; integrator {os.environ.get('MU_J_INT', 'leapfrog')}")
        if PKST:
            # 9.161 b: the start state is carried to the P(k) draw by the SAME map as the moves (the data-dominated modes keep their linear density), so the
            # phases start consistent with the start cosmology; the first MU_J_TFREEZE trajectories then hold theta (phases settle; no theta moves).
            # (First version: theta jumped to the draw with the phases left at the expansion point's warm draw -> an energy release of hundreds per
            # trajectory during which the theta moves ran to the edge of the prior box.)
            _Gm, _ld = tmf(jnp.asarray(pfull(y)[:3]), jnp.asarray(pfull(YPK)[:3])); r = JS.kfilter(field(y, r), _Gm, M.SHAPE) - s0 - sum(float(SDT[k_] * YPK[k_]) * B[k_] for k_ in range(NF)); y = YPK.copy()
        TFZ = int(os.environ.get("MU_J_TFREEZE", 0)); iMy_full = iMy
        u, gy, gs, sv = UG(y, r); eps = float(os.environ.get("MU_J_EPS", 0.05)); NL = int(os.environ.get("MU_J_L", 16)); NT = int(os.environ.get("MU_J_NT", 400))
        NWU = int(os.environ.get("MU_J_WARM", 30)); TGT = 0.7; rec = []; T0 = 0
        ST = JD / f"state_{tag}.npz"                   # resumable across batch jobs: (y, r, eps) every 10 trajectories, the record in chain_{tag}.json
        if os.environ.get("MU_J_RESUME") == "1" and ST.exists() and (JD / f"chain_{tag}.json").exists():
            z_ = onp.load(ST); y, r, eps = z_["y"], jnp.asarray(z_["r"]), float(z_["eps"]); y = onp.r_[y, onp.zeros(max(NF - len(y), 0))][:NF]; rec = json.loads((JD / f"chain_{tag}.json").read_text())["rec"][:int(z_["n"])]
            # 9.140: y is padded with zeros when parameters are released after a burn-in (they start at their expansion point)
            T0 = len(rec); rng = onp.random.default_rng(int(os.environ.get("MU_J_SEED", 0)) * 100003 + T0)
            if NTM and "tmsc" in z_.files:
                TMS = [float(v) for v in z_["tmsc"]]; TMN = [int(v) for v in z_["tmn"]]
            if os.environ.get("MU_J_EPS_PIN"):        # 9.111: override the resumed (adapted) step -- e.g. when the dual averaging overshot
                eps = float(os.environ["MU_J_EPS_PIN"])
            u, gy, gs, sv = UG(y, r); log(f"[jhmc] {tag}: RESUMED at trajectory {T0}, eps {eps:.4f}, U {u:.1f}")   # energy + gradient OF THE RESUMED STATE
            if T0 >= int(os.environ.get("MU_J_HY_EQ_T", 150)) and os.environ.get("MU_J_HY_EQ", "1") == "1" and os.environ.get("MU_J_FREEZE") != "1" and os.environ.get("MU_J_MY", "1") == "1":
                # 9.161 c: the theta mass from the conditional Hessian AT THIS (equilibrated) STATE, not at the warm start draw of jcal (there it is
                # indefinite and 5-9x too large: 2x self-mock eig -1.1 / 56 / 387 warm against 3.4 / 12.8 / 43 at a chain state; Abacus -2.0 / 49 / 364
                # against 2.2 / 25 / 35). Six energy evaluations per resume; the mass is fixed for the whole process. MU_J_HY_EQ=0: the old mass.
                _Hy = onp.zeros((NF, NF))
                for k_ in range(NF):
                    _e = onp.eye(NF)[k_] * 0.05; _gp, _gm = UG(y + _e, r)[1], UG(y - _e, r)[1]
                    # at the edge of the prior box the probe leaves it: that direction keeps a unit entry
                    _Hy[:, k_] = (_gp - _gm) / 0.1 if (_gp is not None and _gm is not None) else onp.eye(NF)[k_]
                _Hy = 0.5 * (_Hy + _Hy.T); w_, V_ = onp.linalg.eigh(_Hy); My = _MYF if _MYF is not None else V_ @ onp.diag(onp.maximum(w_, 0.05 * w_.max())) @ V_.T; LMy = onp.linalg.cholesky(My); iMy = onp.linalg.inv(My); iMy_full = iMy
                log(f"[jhmc] {tag}: theta mass re-measured at the resumed state: conditional Hessian eig {onp.round(w_, 2)} (diag {onp.round(onp.diag(_Hy), 2)}); mass eig {onp.round(onp.linalg.eigvalsh(My), 2)}")
        if os.environ.get("MU_J_HY_START") == "1" and T0 == 0:
            # 9.163: the theta mass from the conditional Hessian at the START state (an equilibrium state when MU_J_START=truth on a self-mock)
            _Hy = onp.zeros((NF, NF))
            for k_ in range(NF):
                _e = onp.eye(NF)[k_] * 0.05; _Hy[:, k_] = (UG(y + _e, r)[1] - UG(y - _e, r)[1]) / 0.1
            _Hy = 0.5 * (_Hy + _Hy.T); w_, V_ = onp.linalg.eigh(_Hy); My = _MYF if _MYF is not None else V_ @ onp.diag(onp.maximum(w_, 0.05 * w_.max())) @ V_.T; LMy = onp.linalg.cholesky(My); iMy = onp.linalg.inv(My); iMy_full = iMy
            log(f"[jhmc] {tag}: theta mass measured at the start state: conditional Hessian eig {onp.round(w_, 2)} (diag {onp.round(onp.diag(_Hy), 2)})")
        if os.environ.get("MU_J_LSCAN"):
            # 9.182: how smooth is the force along a trajectory-like LINE? f(t) = g(x + t v) . v on a fine grid of trajectory time t (spacing far below
            # the leapfrog step), v = M^-1 p. rms of the second difference f(t + d) - 2 f(t) + f(t - d) against the lag d: d^2 for a smooth force,
            # d^1.5 for a continuous force with kinks (CIC cell crossings), d^0.5 for a force with JUMPS (the only kind that makes the leapfrog's
            # energy error first order). MU_J_LSCAN = "dt:n[:lines]"; kinds: phases (theta held), theta (phases held), joint. -> <JD>/lscan.npz
            _ls = os.environ["MU_J_LSCAN"].split(":"); dt_, nn_, nl_ = float(_ls[0]), int(_ls[1]), int(_ls[2]) if len(_ls) > 2 else 2; _out = {}
            for kind_ in os.environ.get("MU_J_LSCAN_KINDS", "phases,theta,joint").split(","):
                for il_ in range(nl_):
                    vs_ = Minv(Msq(white())) if kind_ != "theta" else 0.0 * r; vy_ = iMy @ (LMy @ rng.standard_normal(NF)) if kind_ != "phases" else onp.zeros(NF)
                    f_ = onp.zeros(nn_); u_ = onp.zeros(nn_); fy_ = onp.zeros((nn_, NF)); t_c = time.time()
                    for j_ in range(nn_):
                        uu_, gy_, gs_, _sv = UG(y + j_ * dt_ * vy_, r + j_ * dt_ * vs_); u_[j_] = uu_; fy_[j_] = onp.asarray(gy_); f_[j_] = float(jnp.vdot(gs_, vs_)) + float(onp.dot(onp.asarray(gy_), vy_))
                    _out[f"{kind_}_{il_}_f"] = f_; _out[f"{kind_}_{il_}_u"] = u_; _out[f"{kind_}_{il_}_gy"] = fy_; row_ = []
                    for lag_ in (1, 2, 4, 8, 16, 32):
                        if 2 * lag_ < nn_:
                            d2_ = f_[2 * lag_:] - 2 * f_[lag_:-lag_] + f_[:-2 * lag_]; row_.append(f"{lag_ * dt_:.2e}: {onp.sqrt(onp.mean(d2_ ** 2)):.3e}")
                    simp_ = dt_ * (f_[0] + f_[-1] + 4 * f_[1:-1:2].sum() + 2 * f_[2:-1:2].sum()) / 3 if nn_ % 2 == 1 else onp.nan
                    log(f"[lscan] {kind_} line {il_}: f = g.v from {f_[0]:+.4e} to {f_[-1]:+.4e}; U(end) - U(0) {u_[-1] - u_[0]:+.5f} vs Simpson integral of g.v {simp_:+.5f}; rms second difference by lag [{'; '.join(row_)}]  ({time.time() - t_c:.0f}s)")
                    onp.savez(JD / "lscan.npz", dt=dt_, **_out)
            raise SystemExit(0)
        if os.environ.get("MU_J_GCHK") == "1":
            # 9.181: is the phase gradient the gradient of U at THIS state? Central differences of U along a velocity-like direction v = M^-1 M^1/2 z
            # (what the leapfrog moves along), a low-k one and the gradient itself, against gs . v. A mismatch that does not shrink with h is a
            # non-conservative force: an energy drift per unit TIME that no step size removes.
            for nm_, v_ in (("velocity", Minv(Msq(white()))), ("low-k velocity", JS.kfilter(Minv(Msq(white())), jnp.asarray((onp.asarray(KMG) < 0.2).astype(float)), M.SHAPE)), ("gradient - r", gs - r)):
                gv_ = float(jnp.vdot(gs, v_)); nv_ = float(jnp.linalg.norm(v_))
                for h_ in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
                    hh_ = h_ / nv_ * 30.0; up_, um_ = UG(y, r + hh_ * v_)[0], UG(y, r - hh_ * v_)[0]; fd_ = (up_ - um_) / (2 * hh_)
                    log(f"[gchk] {nm_}: |step| {hh_ * nv_:.3g}: FD {fd_:+.6e}  g.v {gv_:+.6e}  rel diff {(fd_ - gv_) / abs(gv_):+.3e}  (U+ - U- = {up_ - um_:+.4f})")
            for k_ in range(NF):
                for h_ in (0.2, 0.05, 0.0125):
                    e_k = onp.eye(NF)[k_] * h_; fd_ = (UG(y + e_k, r)[0] - UG(y - e_k, r)[0]) / (2 * h_); log(f"[gchk] theta {k_}: h {h_}: FD {fd_:+.6e}  gy {gy[k_]:+.6e}  rel diff {(fd_ - gy[k_]) / abs(gy[k_]):+.3e}")
            raise SystemExit(0)
        if os.environ.get("MU_J_RESP"):
            # 9.175: the RESPONSE directions B_j = ds*/dy_j = -H_ss^-1 H_s,yj at THIS state (implicit function theorem: the change of the phases that keeps
            # dU/ds stationary when theta moves), by preconditioned CG with finite-difference Hessian-vector products (2 gradients each; preconditioner = the
            # measured phase curvature). A move s' = s + B dy then costs only the PROFILE curvature H_yy - H_ys H_ss^-1 H_sy (the Laplace-marginal one), not the
            # conditional one. B is computed ONCE at a reference state and then held: a fixed field, so the shift coordinates / moves built on it stay exact.
            # MU_J_RESP = the parameter index j (one process per parameter) -> <JD>/resp_<j>.npy (per unit y). Needs the plain arm (MU_J_B=0).
            assert not USEB and not USEG; jr_ = int(os.environ["MU_J_RESP"]); nit_ = int(os.environ.get("MU_J_RESP_NIT", 30)); dl_ = float(os.environ.get("MU_J_RESP_DY", 0.05)); ej_ = onp.eye(NF)[jr_] * dl_
            nrm_s = float(jnp.linalg.norm(sv))

            # GAUSS-NEWTON Hessian (the full one is indefinite at a posterior sample: small-scale modes enter the coarse cells at second order; measured p.Hp
            # -1e7 at CG iteration 6): H v = v + J^T N^-1 A J v. J v = the model field's finite difference along v (2 forwards); J^T N^-1 A w = the change of
            # the gradient when the DATA are shifted by -w (the likelihood gradient is linear in the data): one gradient.
            q_r = jnp.asarray(pfull(y)); _mf = jax.jit(lambda s_, q_: (lambda P_: (lambda F_: -F_[1] + jnp.tensordot(q_[3:3 + NCO], F_[0], 1))(SPF(GCH(s_, P_[0], P_[1], P_[2]), jnp.zeros(M.SHAPE))))(PK(q_)))   # 9.184: + the bias channels (c . G_free; zero in the DM-only runs)
            g_ref = vgc(sv, q_r, d, TK_)[1][0]
            # the cross term in the SAME Gauss-Newton form, H_s,y = J^T N^-1 A dm/dy (the full-gradient difference in theta carries the second-order terms too:
            # with it the "response" made the move 1000x more expensive, c 4640 against 52 with no phase change at all)
            _dm = (_mf(sv, jnp.asarray(pfull(y + ej_))) - _mf(sv, jnp.asarray(pfull(y - ej_)))) / (2 * dl_); rhs = -(vgc(sv, q_r, d - _dm, TK_)[1][0] - g_ref)

            # 9.181: MU_J_RESP_JVP=1 = the EXACT J v (forward-mode) instead of the central difference of the model along v. The marginal Fisher is a
            # > 99.9% cancellation (H_tt - H_ts H_ss^-1 H_st): the difference's truncation error (step 1e-3 |s|) left it indefinite at levels 1 / 0 and on
            # two of three level-2 mocks. With the exact product H is symmetric positive definite and rhs . x rises monotonically to its limit.
            _jvp = jax.jit(lambda s_, v_, q_: jax.jvp(lambda ss_: _mf(ss_, q_), (s_,), (v_,))[1]) if os.environ.get("MU_J_RESP_JVP") == "1" else None

            def Hv(v_):
                if _jvp is not None:
                    Jv = _jvp(sv, v_, q_r)
                else:
                    e_ = float(os.environ.get("MU_J_RESP_FDE", 1e-3)) * nrm_s / float(jnp.linalg.norm(v_)); Jv = (_mf(sv + e_ * v_, q_r) - _mf(sv - e_ * v_, q_r)) / (2 * e_)   # (jvp is refused: custom_vjp in the force)
                return v_ + vgc(sv, q_r, d - Jv, TK_)[1][0] - g_ref
            x_ = jnp.zeros(M.SHAPE); res_ = rhs; z_ = Minv(res_); p_ = z_; rz = float(jnp.vdot(res_, z_)); r0n = float(jnp.linalg.norm(rhs)); t_c = time.time()
            for it_ in range(nit_):
                Hp = Hv(p_); pHp = float(jnp.vdot(p_, Hp))
                if pHp <= 0:
                    log(f"[resp] j {jr_} it {it_}: negative curvature along the search direction (p.Hp {pHp:.3e}) -- stopping with the current solution"); break
                al_ = rz / pHp; x_ = x_ + al_ * p_; res_ = res_ - al_ * Hp; z_ = Minv(res_); rz2 = float(jnp.vdot(res_, z_)); p_ = z_ + (rz2 / rz) * p_; rz = rz2
                if it_ % 5 == 4 or it_ == nit_ - 1:
                    log(f"[resp] j {jr_} it {it_ + 1}: |residual| / |rhs| {float(jnp.linalg.norm(res_)) / r0n:.3e}; |B| {float(jnp.linalg.norm(x_)):.3f}; rhs.x {float(jnp.vdot(rhs, x_)):.4f}  ({time.time() - t_c:.0f}s)")
            onp.save(JD / f"resp_{jr_}.npy", onp.asarray(x_)); onp.savez(JD / f"fishpart_{jr_}.npz", dm=onp.asarray(_dm), rhs=onp.asarray(rhs), x=onp.asarray(x_), it=it_ + 1, rel=float(jnp.linalg.norm(res_)) / r0n); log(f"[resp] j {jr_}: saved; Gauss-Newton conditional curvature H_yy {float(jnp.vdot(_dm, _dm) * 0 + jnp.vdot(M.gpyr_A(_dm, _LV), M.gpyr_A(_dm, _LV)) * M.N_BAR * M.DX ** 3):.2f} (white-noise estimate), coupling B.rhs {float(jnp.vdot(x_, rhs)):.2f}"); sys.exit(0)
        if os.environ.get("MU_J_FISH") == "1":
            # 9.176: the Gauss-Newton FIELD-LEVEL FISHER at this state (plain arm, normally the truth of a self-mock): F_marg = H_tt - H_ts H_ss^-1 H_st with
            # H_tt,ij = dm_i^T N^-1 dm_j (polarisation of the likelihood in the data: a^T N^-1 a = U(d + a) + U(d - a) - 2 U(d)), H_ss^-1 H_st from the
            # MU_J_RESP solves (fishpart_<j>.npz: dm_j = dmodel / dy_j, rhs_j = -H_s,yj, x_j = H_ss^-1 rhs_j) -> F_marg,ij = H_tt,ij - rhs_i . x_j (y units).
            P_ = [onp.load(JD / f"fishpart_{j_}.npz") for j_ in range(NF)]; q_r = jnp.asarray(pfull(y)); Ud = lambda dd: float(vgc(sv, q_r, dd, TK_)[0]); u0 = Ud(d)
            qf = lambda a_: Ud(d + a_) + Ud(d - a_) - 2 * u0; Htt = onp.zeros((NF, NF)); Hc = onp.zeros((NF, NF))
            for i_ in range(NF):
                for j_ in range(NF):
                    ai, aj = jnp.asarray(P_[i_]["dm"]), jnp.asarray(P_[j_]["dm"])
                    Htt[i_, j_] = qf(ai) if i_ == j_ else 0.25 * (qf(ai + aj) - qf(ai - aj))
                    Hc[i_, j_] = float(onp.vdot(P_[i_]["rhs"], P_[j_]["x"]))
            Hc = 0.5 * (Hc + Hc.T); Fm = Htt - Hc
            out_ = dict(state="truth" if os.environ.get("MU_J_START") == "truth" else "other", sd_y=SDT.tolist(), H_tt=Htt.tolist(), H_coupling=Hc.tolist(), F_marg=Fm.tolist(),
                        cg_it=[int(p_["it"]) for p_ in P_], cg_rel=[float(p_["rel"]) for p_ in P_], eig_Htt=onp.linalg.eigvalsh(Htt).tolist(), eig_Fmarg=onp.linalg.eigvalsh(Fm).tolist())
            (JD / "fisher_gn.json").write_text(json.dumps(out_, indent=1)); log(f"[fish] H_tt eig {onp.round(onp.linalg.eigvalsh(Htt), 2)}; F_marg eig {onp.round(onp.linalg.eigvalsh(Fm), 3)}; CG {out_['cg_it']} rel {onp.round(out_['cg_rel'], 4)}"); sys.exit(0)
        if os.environ.get("MU_J_RESP_LOAD"):          # the response directions as the B of the moves' maps (v2 / v3) for the reach test: per unit p = per unit y / SDT
            B = [jnp.asarray(onp.load(Path(os.environ["MU_J_RESP_LOAD"]) / f"resp_{k_}.npy")) / SDT[k_] for k_ in range(NF)]
        if os.environ.get("MU_J_REACH") == "1":
            # 9.175 diagnostic: the REACH of a cosmology-only move at THIS state -- for each proposal axis v (eigenvectors of the proposal shape) and each map,
            # E(t) = U(y + t v, map) - U - ln J on a grid of t (y units along the unit vector); the move is accepted with min(1, exp(-E)). Quadratic fit
            # E ~ g t + c t^2 / 2 -> 1 / sqrt(c) = the conditional width the move sees; compare with the marginal posterior sd along v.
            for ia_ in [int(x_) for x_ in os.environ.get("MU_J_REACH_AXES", ",".join(str(i_) for i_ in range(NF - 1, -1, -1))).split(",")]:
                v_ = _Ve[:, ia_]
                if os.environ.get("MU_J_REACH_BETA"):  # scan of v7's beta along this axis: beta = b v (so beta . dy = b t)
                    for b7 in [float(x_) for x_ in os.environ["MU_J_REACH_BETA"].split(",")]:
                        _BETA = b7 * v_; ts_ = [-2.0, -1.0, 1.0, 2.0]; E_ = []
                        for t_r in ts_:
                            y2 = y + t_r * v_; r2, ld = tmap("v7", y, y2, sv); E_.append(UG(y2, r2)[0] - u - ld)
                        cf_ = onp.polyfit(ts_, E_, 2); log(f"[reach] axis {ia_} v7 beta {b7:+.2e} (k > {_BK}; {_n7:.3e} dof): E(t) " + " ".join(f"{a_:+g}:{b_:+.2f}" for a_, b_ in zip(ts_, E_)) + f" | c {2 * cf_[0]:.3f} g {cf_[1]:+.3f} width {1 / onp.sqrt(max(2 * cf_[0], 1e-9)):.2f} y")
                    continue
                for kind in os.environ.get("MU_J_REACH_MAPS", "v0,v1,v2,v3").split(","):
                    ts_ = [float(x_) for x_ in os.environ.get("MU_J_REACH_T", "-4,-2,-1,-0.5,0.5,1,2,4").split(",")]; E_ = []
                    for t_r in ts_:
                        y2 = y + t_r * v_; r2, ld = tmap(kind, y, y2, sv); E_.append(UG(y2, r2)[0] - u - ld)
                    E_ = onp.array(E_); ok_ = onp.isfinite(E_) & (onp.abs(onp.array(ts_)) <= float(os.environ.get("MU_J_REACH_FIT", 1.0)))
                    cf_ = onp.polyfit(onp.array(ts_)[ok_], E_[ok_], 2) if ok_.sum() >= 3 else [onp.nan] * 3
                    log(f"[reach] axis {ia_} v {onp.round(v_, 3)} (proposal sd {onp.sqrt(_we[ia_]):.2f}) map {kind}: E(t) " + " ".join(f"{a_:+g}:{b_:+.2f}" for a_, b_ in zip(ts_, E_)) + f"  | fit c {2 * cf_[0]:.3f} g {cf_[1]:+.3f} -> width {1 / onp.sqrt(max(2 * cf_[0], 1e-9)):.2f} y, optimum t {-cf_[1] / max(2 * cf_[0], 1e-9):+.2f}")
            if "v4" in os.environ.get("MU_J_REACH_MAPS", ""):   # exactness of the map itself: forward then back returns the state; the linear data are unchanged
                y2 = y + 2.0 * _Ve[:, -1]; r2, ld = tmap("v4", y, y2, sv); s2 = r2 + s0 + _Bsum(y2); r3, ld3 = tmap("v4", y2, y, s2); q1_, q2_ = jnp.asarray(pfull(y)[:3]), jnp.asarray(pfull(y2)[:3])
                log(f"[reach] v4 checks at t = 2 on the widest axis: round trip |s'' - s| / |s| {float(jnp.linalg.norm(r3 + s0 + _Bsum(y) - sv) / jnp.linalg.norm(sv)):.2e}; ln J forward + back {ld + ld3:.2e} (ln J {ld:+.3f}); "
                    f"linear data |A S' s' - A S s| / |A S s| {float(jnp.linalg.norm(_Ap(_Sf(s2, q2_)) - _Ap(_Sf(sv, q1_))) / jnp.linalg.norm(_Ap(_Sf(sv, q1_)))):.2e}; |s'|^2 - |s|^2 {float(jnp.vdot(s2, s2) - jnp.vdot(sv, sv)):+.2f}")
            sys.exit(0)
        log(f"[jhmc] {tag}: start y {onp.round(y, 2)} U {u:.1f}; eps {eps} L {NL}; temperature {onp.round(temp(sv, gs), 3)}")
        if os.environ.get("MU_J_REVTEST") == "1":     # 9.112 check 2: forward NL steps, flip the momenta, NL steps back -> must return to the start
            def integ(y1, r1, my1, mr1, e_, nl):
                u1, gy1, gs1, sv1 = UG(y1, r1)
                if SPLIT:
                    cw_, sw_ = jnp.cos(OMG * e_), jnp.sin(OMG * e_)
                fr = (lambda g_, r_: g_ - r_) if SPLIT else (lambda g_, r_: g_)
                my1 = my1 - 0.5 * e_ * gy1; mr1 = mr1 - 0.5 * e_ * fr(gs1, r1)
                for l_ in range(nl):
                    y1 = y1 + e_ * (iMy @ my1)
                    if SPLIT:
                        r1, mr1 = JS.kfilter(r1, cw_, M.SHAPE) + JS.kfilter(mr1, OMG * sw_, M.SHAPE), JS.kfilter(mr1, cw_, M.SHAPE) - JS.kfilter(r1, sw_ / OMG, M.SHAPE)
                    else:
                        r1 = r1 + e_ * Minv(mr1)
                    u1, gy1, gs1, sv1 = UG(y1, r1)
                    sc = 0.5 if l_ == nl - 1 else 1.0
                    my1 = my1 - sc * e_ * gy1; mr1 = mr1 - sc * e_ * fr(gs1, r1)
                return y1, r1, my1, mr1, u1
            Hf = lambda u_, my_, mr_: u_ + 0.5 * my_ @ iMy @ my_ + 0.5 * float(jnp.vdot(mr_, Minv(mr_)))
            for rep in range(int(os.environ.get("MU_J_REVREP", 2))):
                my = LMy @ rng.standard_normal(NF); mr = Msq(white()); H0 = Hf(u, my, mr)
                y1, r1, my1, mr1, u1 = integ(y.copy(), r, my.copy(), mr, eps, NL); H1 = Hf(u1, my1, mr1)
                y2, r2, my2, mr2, u2 = integ(y1, r1, -my1, -mr1, eps, NL); H2 = Hf(u2, my2, mr2)
                dr = float(jnp.linalg.norm(r2 - r) / jnp.linalg.norm(r1 - r)); dy = float(onp.linalg.norm(y2 - y) / max(onp.linalg.norm(y1 - y), 1e-30))
                dp = float(jnp.linalg.norm(-mr2 - mr) / jnp.linalg.norm(mr1 - mr))
                log(f"[revtest] {tag} rep {rep}: eps {eps} L {NL}; H0->H1 {H1 - H0:+.4f}, H1->H2 {H2 - H1:+.4f}, |H2 - H0| {abs(H2 - H0):.2e}; "
                    f"return error / distance travelled: phases {dr:.2e}, theta {dy:.2e}, momenta {dp:.2e}; |r2 - r0|_max {float(jnp.max(jnp.abs(r2 - r))):.2e}")
            sys.exit(0)
        if os.environ.get("MU_J_SAMPLER", "hmc") == "mclmc":
            # 9.135 (user: "Upgrade to MCLMC"): microcanonical dynamics (Robnik, De Luca, Silverstein, Seljak 2023) in the mass-preconditioned coordinates
            # z = (L_My^T y, M^1/2 r), unit velocity u on the sphere S^(d-1): B-A-B with the isokinetic velocity update
            #   u' = [u + e (sinh dl + (e.u)(cosh dl - 1))] / [cosh dl + (e.u) sinh dl],  e = -g_z / |g_z|,  dl = h |g_z| / (d - 1),  dK = (d - 1) ln[cosh dl + (e.u) sinh dl]
            # and the drift z += h u, h = eps sqrt(d) (so eps is comparable with the HMC step: the same displacement per mode). MU_J_MCADJ=1 (default): the
            # trajectory of L steps is Metropolis-accepted on the accumulated energy error W = dU + sum dK (MAMS, Robnik, Cohn-Gordon, Seljak 2025) with a
            # full velocity refresh per trajectory -> EXACT target; MU_J_MCADJ=0: unadjusted (biased at O(eps^2)), every trajectory kept.
            ADJ = os.environ.get("MU_J_MCADJ", "1") == "1"; dim = NF + int(r.size); iL = onp.linalg.inv(LMy); Mis = lambda v_: JS.kfilter(v_, 1.0 / sqM, M.SHAPE)
            assert BL is None, "mclmc: k-diagonal phase mass only"

            def bstep(uy, ur, gy_, gs_, h_):
                gzy, gzr = iL @ gy_, Mis(gs_); gn = float(onp.sqrt(gzy @ gzy + float(jnp.vdot(gzr, gzr)))); dl = h_ * gn / (dim - 1); eu = -(float(gzy @ uy) + float(jnp.vdot(gzr, ur))) / gn
                ch, sh = onp.cosh(dl), onp.sinh(dl); den = ch + eu * sh; cf = (sh + eu * (ch - 1.0)) / gn
                return (uy - cf * gzy) / den, (ur - cf * gzr) / den, (dim - 1) * onp.log(den)
            log(f"[jhmc] {tag}: SAMPLER mclmc ({'Metropolis-adjusted' if ADJ else 'UNADJUSTED'}), d {dim}, eps {eps} (h = eps sqrt(d) = {eps * onp.sqrt(dim):.1f}), L {NL}")
            for t_ in range(T0, T0 + NT):
                if time.time() > end_t:
                    break
                t1 = time.time(); uy = rng.standard_normal(NF); ur = white(); nu_ = float(onp.sqrt(uy @ uy + float(jnp.vdot(ur, ur)))); uy, ur = uy / nu_, ur / nu_
                e_ = eps * (1 + 0.2 * (rng.random() - 0.5)); h_ = e_ * onp.sqrt(dim); NLt = NL if os.environ.get("MU_J_LJIT", "0") != "1" else int(rng.integers(max(NL // 2, 1), NL + NL // 2 + 1))
                y1, r1, u1, gy1, gs1, sv1 = y.copy(), r, u, gy, gs, sv; W_ = 0.0; ok = True
                for l_ in range(NLt):
                    uy, ur, dk = bstep(uy, ur, gy1, gs1, 0.5 * h_); W_ += dk
                    y1 = y1 + h_ * (iL.T @ uy); r1 = r1 + h_ * Mis(ur)
                    u1, gy1, gs1, sv1 = UG(y1, r1)
                    if not onp.isfinite(u1):
                        ok = False; break
                    uy, ur, dk = bstep(uy, ur, gy1, gs1, 0.5 * h_); W_ += dk
                dH = (u1 - u + W_) if ok else onp.inf; acc = ok and ((not ADJ) or dH < 0 or rng.random() < onp.exp(-dH))
                if acc:
                    y, r, u, gy, gs, sv = y1, r1, u1, gy1, gs1, sv1
                if t_ < NWU:
                    eps *= onp.exp(0.5 * ((min(1.0, onp.exp(-dH)) if ok else 0.0) - TGT))
                q = pfull(y); dv = derived(q[:3]); T_ = temp(sv, gs) if t_ % 5 == 0 else None
                rec.append(dict(t=t_, acc=bool(acc), dH=float(dH) if onp.isfinite(dH) else None, eps=float(e_), U=float(u), L=int(NLt), p=q.tolist(), Om=dv[0], s8=dv[1], h=dv[2], T=T_, sampler="mclmc"))
                log(f"[mclmc] {tag} t {t_:4d} {'A' if acc else 'r'} dE {dH:+.3f} eps {e_:.4f}  Om {dv[0]:.4f} s8 {dv[1]:.4f} h {dv[2]:.4f} c_d {q[3]:.4f}  U {u:.1f}" + (f"  T {onp.round(T_, 3)}" if T_ else "") + f"  ({time.time() - t1:.0f}s)")
                if t_ % 10 == 9:
                    _tmp = JD / f"chain_{tag}.json.tmp"; _tmp.write_text(json.dumps(dict(p0=p0.tolist(), free=FREE, sd=SDT.tolist(), shift=USEB, arm=ARM, pkprior=(dict(mean=PKPR[0].tolist(), prec=PKPR[1].tolist()) if PKPR is not None else None), tmap=(TMAP if NTM else None), rec=rec))); os.replace(_tmp, JD / f"chain_{tag}.json")
                    _tz = JD / f"state_{tag}.tmp.npz"; onp.savez(_tz, y=y, r=onp.asarray(r), eps=eps, n=len(rec)); os.replace(_tz, ST)
            sys.exit(0)
        # 9.156 (user: "render a field-level animation ..."): MU_J_SNAP=1 writes, per trajectory, a slab-averaged slice of the chain's linear field and of its
        # matter density (the constant channel) with theta -> <jhmc>/snap_<tag>/ ; the truth / data slices once. Diagnostic output only.
        SNAP = os.environ.get("MU_J_SNAP") == "1"
        if SNAP:
            SNAPD = JD / f"snap_{tag}"; SNAPD.mkdir(exist_ok=True); SZ = [int(v) for v in os.environ.get("MU_J_SNAP_Z", "60,64").split(",")]

            def _slices(sv_, q_):
                Sv_, vf_, tb_ = PK(jnp.asarray(q_)); dL_ = jnp.fft.irfftn(jnp.fft.rfftn(sv_) * Sv_, s=M.SHAPE); G_ = GCH(sv_, Sv_, vf_, tb_)
                return onp.asarray(dL_[:, :, SZ[0]:SZ[1]].mean(2), onp.float32), onp.asarray(G_[0][:, :, SZ[0]:SZ[1]].mean(2), onp.float32)
            _a, _b = _slices(s_true, p0); onp.savez(SNAPD / "truth.npz", dL=_a, dm=_b, data=onp.asarray(d[:, :, SZ[0]:SZ[1]].mean(2), onp.float32), p=p0)
            _a, _b = _slices(field(y, r), pfull(y)); onp.savez(SNAPD / "snap_start.npz", dL=_a, dm=_b, p=pfull(y))
        REFLECT = os.environ.get("MU_J_REFLECT", "1" if BETA_T is not None else "0") == "1"
        YLO, YHI = (JLO - p0[FREE]) / SDT, (JHI - p0[FREE]) / SDT; My_ = onp.linalg.inv(iMy) if onp.abs(iMy).sum() > 0 else onp.eye(NF)
        _tlast = 0.0
        for t_ in range(T0, T0 + NT):
            if time.time() + 1.6 * _tlast * (os.environ.get("MU_J_SAVE") == "1") > end_t:   # 9.175: with long trajectories, do not start one the job cannot finish
                break
            iMy = onp.zeros_like(iMy_full) if t_ < TFZ else iMy_full
            if BETA_T is not None and beta_of(t_) != BETA:  # 9.177: next tempering step: rescale the phase mass, re-evaluate the state's energy
                BETA = beta_of(t_); Mr = 1.0 + BETA * (MR1 - 1.0); sqM, iM = jnp.sqrt(Mr), 1.0 / Mr; OMG = 1.0 / jnp.sqrt(Mr); u, gy, gs, sv = UG(y, r)
            _rel = False
            if PYRS:
                _was = PYR_RAMP
                if pyr_set(t_) or t_ == T0:
                    u, gy, gs, sv = UG(y, r)
                _rel = (_was and not PYR_RAMP) or (t_ == T0 and T0 > 0 and not PYR_RAMP); iMy = onp.zeros_like(iMy_full) if (PYR_RAMP or t_ < TFZ) else iMy_full
            if (BETA_T is not None and TFZ > 0 and t_ == TFZ) or _rel:   # 9.177: theta released after a tempered ramp: its mass from the conditional Hessian AT THIS
                _Hy = onp.zeros((NF, NF))                          # state and beta (the start's, at beta 1e-3, was 5-1000x too light: dH 1e3-7e4 spikes)
                for k_ in range(NF):
                    _e = onp.eye(NF)[k_] * 0.05; _gp, _gm = UG(y + _e, r)[1], UG(y - _e, r)[1]
                    _Hy[:, k_] = (_gp - _gm) / 0.1 if (_gp is not None and _gm is not None) else onp.eye(NF)[k_]
                _Hy = 0.5 * (_Hy + _Hy.T); w_, V_ = onp.linalg.eigh(_Hy); My = _MYF if _MYF is not None else V_ @ onp.diag(onp.maximum(w_, 0.05 * w_.max())) @ V_.T
                LMy = onp.linalg.cholesky(My); iMy_full = onp.linalg.inv(My); iMy = iMy_full; My_ = My
                log(f"[jhmc] {tag}: theta released at trajectory {t_} (beta {BETA:.3g}{', pyramid weights ' + str(PYR_W) if PYRS else ''}): mass from the conditional Hessian here, eig {onp.round(w_, 2)}")
            if os.environ.get("MU_J_DRAG") and not (PYRS and PYR_RAMP) and t_ >= TFZ:
                # 9.180 DRAG move (nonequilibrium candidate): theta is carried along a PRESCRIBED path y + f(i / n) dy (f = smoothstep, f(1 - u) = 1 - f(u)) over
                # n leapfrog steps of the PHASES alone (fresh phase momenta, theta has none), accepted on the total energy change = the work. Exact: each
                # step is K(theta_i) D K(theta_i+1), volume preserving, and the reverse move (dy -> -dy, momenta flipped, dy drawn symmetric) retraces it.
                # The phases follow theta by their own dynamics (the state-dependent response no fixed map or coordinate can give: 9.175, 9.180).
                # MU_J_DRAG = "scale:n[:count[:eps]]": dy = scale x a draw of the P(k)-posterior shape (y units); count moves per trajectory.
                _dp = os.environ["MU_J_DRAG"].split(":"); _dsc, _dn = float(_dp[0]), int(_dp[1]); _dc = int(_dp[2]) if len(_dp) > 2 else 1; _de = float(_dp[3]) if len(_dp) > 3 else eps
                _Ld = (onp.linalg.cholesky(onp.linalg.inv(PKPR[1])[:NF, :NF] / onp.outer(SDT[:NF], SDT[:NF])) if PKPR is not None else LTM[0])
                for _ in range(_dc):
                    td_ = time.time(); dy_ = _dsc * (_Ld @ rng.standard_normal(NF)); yT_ = y + dy_
                    if onp.any(yT_ < YLO) or onp.any(yT_ > YHI):
                        log(f"[drag] t {t_} dy {onp.round(dy_, 2)}: outside the box"); continue
                    mr = Msq(white()); H0 = u + 0.5 * float(jnp.vdot(mr, Minv(mr))); frd = (lambda g_, r_: g_ - r_) if SPLIT else (lambda g_, r_: g_)
                    cw_, sw_ = jnp.cos(OMG * _de), jnp.sin(OMG * _de); r1, mr1 = r, mr - 0.5 * _de * frd(gs, r); ok = True; wk_ = []
                    for i_ in range(1, _dn + 1):
                        if SPLIT:
                            r1, mr1 = JS.kfilter(r1, cw_, M.SHAPE) + JS.kfilter(mr1, OMG * sw_, M.SHAPE), JS.kfilter(mr1, cw_, M.SHAPE) - JS.kfilter(r1, sw_ / OMG, M.SHAPE)
                        else:
                            r1 = r1 + _de * Minv(mr1)
                        f_ = i_ / _dn; y1 = yT_ if i_ == _dn else y + (3 * f_ ** 2 - 2 * f_ ** 3) * dy_; u1, gy1, gs1, sv1 = UG(y1, r1)
                        if not onp.isfinite(u1):
                            ok = False; break
                        if i_ % max(_dn // 6, 1) == 0:
                            _ms = mr1 - 0.5 * _de * frd(gs1, r1); wk_.append(round(u1 + 0.5 * float(jnp.vdot(_ms, Minv(_ms))) - H0, 1))
                        mr1 = mr1 - (0.5 if i_ == _dn else 1.0) * _de * frd(gs1, r1)
                    dHd = (u1 + 0.5 * float(jnp.vdot(mr1, Minv(mr1))) - H0) if ok else onp.inf; ad_ = ok and (dHd < 0 or rng.random() < onp.exp(-dHd))
                    log(f"[drag] t {t_} dy {onp.round(dy_, 2)} |dy| {onp.linalg.norm(dy_):.2f} n {_dn} eps {_de:.4f}: work {dHd:+.2f} {'A' if ad_ else 'r'}  energy along the path {wk_}  ({time.time() - td_:.0f}s)")
                    if ad_:
                        y, r, u, gy, gs, sv = yT_.copy(), r1, u1, gy1, gs1, sv1
            t1 = time.time(); my = LMy @ rng.standard_normal(NF); mr = Msq(white())
            H0 = u + 0.5 * my @ iMy @ my + 0.5 * float(jnp.vdot(mr, Minv(mr)))
            y1, r1, my1, mr1, u1, gy1, gs1 = y.copy(), r, my.copy(), mr, u, gy, gs; e_ = eps * (1 + 0.2 * (rng.random() - 0.5)); ok = True
            NLt = NL if os.environ.get("MU_J_LJIT", "0") != "1" else int(rng.integers(max(NL // 2, 1), NL + NL // 2 + 1))   # 9.132: trajectory length jittered 0.5-1.5 x (no resonances)
            if os.environ.get("MU_J_LLONG"):          # 9.181 mixed schedule "length:every[:eps factor]": every <every>-th trajectory is LONG (jittered 0.5-1.5 x),
                _ll = os.environ["MU_J_LLONG"].split(":")   # for the phases (ballistic to ~1000 steps, 9.180.1); the short ones + cosmology moves carry theta. A fixed
                if t_ % int(_ll[1]) == int(_ll[1]) - 1:     # cycle of valid kernels: exact.
                    NLt = int(rng.integers(int(_ll[0]) // 2, int(_ll[0]) + int(_ll[0]) // 2 + 1)); e_ = e_ * (float(_ll[2]) if len(_ll) > 2 else 1.0)
            if SPLIT:                                  # 9.109: H = [1/2 |r|^2 + K] (exact rotation) + [U - 1/2 |r|^2] (kicks): prior-only modes carry no error
                cw_, sw_ = jnp.cos(OMG * e_), jnp.sin(OMG * e_)
            fr = (lambda g_, r_: g_ - r_) if SPLIT else (lambda g_, r_: g_)
            my1 = my1 - 0.5 * e_ * gy1; mr1 = mr1 - 0.5 * e_ * fr(gs1, r1)
            TRACE = os.environ.get("MU_J_TRACE") == "1" and not SPLIT
            if TRACE:                                  # 9.110: per-step synchronous energy budget + the gradient's second difference along the path
                cpr = lambda q_: sum(0.5 * (q_[FREE[k_]] - BMU[FREE[k_] - 3]) ** 2 / BSD[FREE[k_] - 3] ** 2 for k_ in cfree)
                def budget(u_, sv_, py_, pr_, q_):
                    pri = 0.5 * float(jnp.vdot(sv_, sv_)); cp = cpr(q_); return dict(U=u_, prior=pri, cprior=cp, lik=u_ - pri - cp, Ky=0.5 * float(py_ @ iMy @ py_), Kr=0.5 * float(jnp.vdot(pr_, Minv(pr_))))
                bud = [budget(u, sv, my, mr, pfull(y))]; G_ = [onp.asarray(gs, onp.float32)]; R_ = [onp.asarray(r, onp.float32)]
            HTR = int(os.environ.get("MU_J_HTRACE", 0)); _htr = []; _ky0, _kr0 = 0.5 * float(my @ iMy @ my), 0.5 * float(jnp.vdot(mr, Minv(mr)))
            for l_ in range(NLt):
                y1 = y1 + e_ * (iMy @ my1)
                if REFLECT:                                # 9.177: REFLECTING prior-box walls for theta (exact: the drift with a wall is volume preserving and
                    for _ in range(4):                     # reversible). Needed once the posterior reaches the box (tempered burn-in: at small beta theta
                        lo_, hi_ = y1 < YLO, y1 > YHI      # samples the P(k) prior, whose tail crosses the omega_m edge for some mocks)
                        if not (lo_.any() or hi_.any()):
                            break
                        # reflect the position; for the momentum the ELASTIC reflection in the kinetic metric, p' = p - 2 v_k / (M^-1)_kk e_k (v = M^-1 p):
                        # flips the normal velocity, keeps p^T M^-1 p, det -1, an involution. (First version flipped v_k and mapped back through M: with
                        # the dense, near-degenerate theta mass that changed K_theta by +410 at one wall crossing.)
                        y1 = onp.where(lo_, 2 * YLO - y1, onp.where(hi_, 2 * YHI - y1, y1))
                        for k_ in onp.flatnonzero(lo_ | hi_):
                            v_ = iMy @ my1; my1 = my1 - 2.0 * v_[k_] / iMy[k_, k_] * onp.eye(NF)[k_]
                if SPLIT:
                    r1, mr1 = JS.kfilter(r1, cw_, M.SHAPE) + JS.kfilter(mr1, OMG * sw_, M.SHAPE), JS.kfilter(mr1, cw_, M.SHAPE) - JS.kfilter(r1, sw_ / OMG, M.SHAPE)
                else:
                    r1 = r1 + e_ * Minv(mr1)
                u1, gy1, gs1, sv1 = UG(y1, r1)
                if not onp.isfinite(u1):
                    ok = False; break
                if TRACE:                              # synchronous momenta at integer time: p_{l} = p_{l-1/2} - eps/2 g_l
                    bud.append(budget(u1, sv1, my1 - 0.5 * e_ * gy1, mr1 - 0.5 * e_ * fr(gs1, r1), pfull(y1))); G_.append(onp.asarray(gs1, onp.float32)); R_.append(onp.asarray(r1, onp.float32))
                if HTR and (l_ + 1) % max(NLt // HTR, 1) == 0:    # 9.181: synchronous energy budget along the trajectory (no extra gradients)
                    _py, _pr = my1 - 0.5 * e_ * gy1, mr1 - 0.5 * e_ * fr(gs1, r1); _ky, _kr = 0.5 * float(_py @ iMy @ _py), 0.5 * float(jnp.vdot(_pr, Minv(_pr)))
                    _htr.append((l_ + 1, round(u1 + _ky + _kr - H0, 3), round(u1 - u, 1), round(_kr - _kr0, 1), round(_ky - _ky0, 2)))
                sc = 0.5 if l_ == NLt - 1 else 1.0
                my1 = my1 - sc * e_ * gy1; mr1 = mr1 - sc * e_ * fr(gs1, r1)
            H1 = (u1 + 0.5 * my1 @ iMy @ my1 + 0.5 * float(jnp.vdot(mr1, Minv(mr1)))) if ok else onp.inf
            dH = H1 - H0; acc = ok and (dH < 0 or rng.random() < onp.exp(-dH))
            if HTR and _htr:
                log(f"[htrace] t {t_} L {NLt} eps {e_:.5f} (step, H - H0, dU, dK_phase, dK_theta): {_htr}")
            if TRACE and ok:                           # where and how the energy error arises
                Hl = onp.array([b_["U"] + b_["Ky"] + b_["Kr"] for b_ in bud]); inc = onp.diff(Hl); ls = int(onp.argmax(onp.abs(inc))) + 1
                d2n = [float(onp.linalg.norm(G_[l + 1] - 2 * G_[l] + G_[l - 1])) for l in range(1, len(G_) - 1)]
                gn_ = [float(onp.linalg.norm(G_[l])) for l in range(len(G_))]
                lw = min(max(ls, 1), len(G_) - 2); D2 = G_[lw + 1] - 2 * G_[lw] + G_[lw - 1]; x2 = D2.astype(onp.float64) ** 2
                pr_ = float(x2.sum() ** 2 / (x2.size * (x2 ** 2).sum())); srt = onp.sort(x2.ravel())[::-1]; f01 = float(srt[:max(1, x2.size // 10000)].sum() / x2.sum())
                dL = onp.asarray(JS.kfilter(jnp.asarray(R_[lw], jnp.float64) + 0 * sv, jnp.asarray(onp.exp(-0.5 * (onp.asarray(KMG) * 2 * M.DX) ** 2)) * T3.S_k(jnp.asarray(pfull(y1)[:3])), M.SHAPE)) if False else None
                svl = field(y1 if lw == len(G_) - 1 else y1, jnp.asarray(R_[lw], jnp.float64))
                dLs = onp.asarray(JS.kfilter(svl, T3.S_k(jnp.asarray(pfull(y1)[:3])) * jnp.exp(-0.5 * (KMG * 2 * M.DX) ** 2), M.SHAPE))
                top = onp.argsort(x2.ravel())[::-1][:200]; rk = float(onp.mean(dLs.ravel()[top][:, None] > dLs.ravel()[::997][None, :]))
                comp = {k_: float(bud[-1][k_] - bud[0][k_]) for k_ in ("prior", "lik", "cprior", "Ky", "Kr")}
                jump = {k_: float(bud[ls][k_] - bud[ls - 1][k_]) for k_ in ("prior", "lik", "Ky", "Kr")}
                tr = dict(t=t_, eps=e_, dH=float(dH), H_steps=(Hl - Hl[0]).tolist(), worst_step=ls, worst_inc=float(inc[ls - 1]), D2_norm=d2n, g_norm=gn_,
                          worst_D2_participation=pr_, worst_D2_frac_top0p01pct=f01, worst_D2_top200_deltaL_rank=rk, change_by_term=comp, worst_step_change_by_term=jump)
                TRF = JD / f"trace_{tag}.json"; old_ = json.loads(TRF.read_text()) if TRF.exists() else []; TRF.write_text(json.dumps(old_ + [tr], indent=1))
                if abs(dH) > float(os.environ.get("MU_J_TRACE_SAVE", 20)):
                    onp.savez(JD / f"trace_{tag}_t{t_}.npz", D2=D2, G=onp.stack([G_[lw - 1], G_[lw], G_[lw + 1]]), r=R_[lw], dLs=dLs.astype(onp.float32))
                log(f"[jtrace] {tag} t {t_}: dH {dH:+.2f}; H(l) - H0 {onp.round(Hl - Hl[0], 2)}; worst step {ls} ({inc[ls - 1]:+.2f}: " + ", ".join(f"{k_} {v_:+.2f}" for k_, v_ in jump.items())
                    + f"); |D2| by step {onp.round(d2n, 1)} (|g| ~{onp.median(gn_):.0f}); worst D2 participation {pr_:.1e} (~{pr_ * x2.size:.0f} cells), top 0.01% cells hold {f01:.2f}, "
                    f"their delta_L rank {rk:.2f}")
            if acc:
                y, r, u, gy, gs, sv = y1, r1, u1, gy1, gs1, sv1
            if t_ < NWU:                               # warm-up only: step-size adaptation (discarded from the record's statistics)
                eps *= onp.exp(0.5 * ((min(1.0, onp.exp(-dH)) if ok else 0.0) - TGT))
                eps = min(eps, float(os.environ.get("MU_J_EPS_MAX", "inf")))   # 9.177: a tempered burn-in grows the step at small beta; cap it at the beta = 1 scale
            tm_ = None
            if NTM and t_ >= max(TFZ, int(os.environ.get("MU_J_TMOVE_T0", 0))) and not PYR_RAMP:
                # MU_J_TMOVE_T0: no moves before that trajectory (a chain whose phases have not settled drags theta along with the moves, 9.161)
                tm_ = [0, 0, 0, 0]
                for m_ in range(NTM):
                    kd = m_ % 2; dy = TMS[kd] * (LTM[kd] @ rng.standard_normal(LTM[kd].shape[1])); y2 = y + dy; q1_, q2_ = pfull(y), pfull(y2); TMN[kd] += 1; tm_[2 + kd] += 1; a2 = False
                    if not (onp.any(q2_[FREE] < JLO) or onp.any(q2_[FREE] > JHI)):
                        r2, ld = tmap(TMAP, y, y2, sv)
                        u2, gy2, gs2, sv2 = UG(y2, r2)
                        if onp.isfinite(u2) and onp.log(rng.random()) < u - u2 + float(ld):
                            y, r, u, gy, gs, sv = y2, r2, u2, gy2, gs2, sv2; a2 = True; tm_[kd] += 1
                    if TMN[kd] <= int(os.environ.get("MU_J_TMOVE_ADAPT", 400)):
                        # diminishing adaptation of the proposal scale toward 30% acceptance, frozen after MU_J_TMOVE_ADAPT moves of each kind
                        TMS[kd] *= float(onp.exp((float(a2) - 0.3) / onp.sqrt(TMN[kd])))
            if _BMARG and _POISLIK:                     # the marginalised bias: record its conditional mode b^ in the bias slot of the record
                _bh = float(BHAT(sv, jnp.asarray(pfull(y)), d))
            bm_ = None
            if NBM and t_ >= TFZ and not PYR_RAMP:
                # 9.187 BIAS-AMPLITUDE move (MU_J_BMOVE per trajectory): the tracer's linear amplitude is (1 + b) sqrt(A) x the phases, so at FIXED field s the pair
                # (ln A, b) is degenerate along u = ln A + 2 ln(1 + b) = const (broken only by the nonlinear terms): the leapfrog crosses it in ~30-40 trajectories.
                # Proposal: b' = b + N(0, BMS), ln A' = ln A - 2 ln((1 + b') / (1 + b)), s unchanged (r' compensates the expansion point's shift). A random walk in b
                # at fixed u: the map (ln A, b) -> (u, b) has unit Jacobian, so the proposal is symmetric and the acceptance is exp(-dU) inside the flat box.
                bm_ = [0, NBM]
                for m_ in range(NBM):
                    q1_ = pfull(y); b2 = q1_[FREE[_IB]] + BMS[0] * rng.standard_normal(); a2 = False; BMN[0] += 1
                    if b2 > -0.9:
                        y2 = y.copy(); y2[_IB] = (b2 - p0[FREE[_IB]]) / SDT[_IB]; y2[_IA] = (q1_[FREE[_IA]] - 2.0 * onp.log((1.0 + b2) / (1.0 + q1_[FREE[_IB]])) - p0[FREE[_IA]]) / SDT[_IA]; q2_ = pfull(y2)
                        if not (onp.any(q2_[FREE] < JLO) or onp.any(q2_[FREE] > JHI)):
                            r2 = r + field(y, r) - field(y2, r); u2, gy2, gs2, sv2 = UG(y2, r2)
                            if onp.isfinite(u2) and onp.log(rng.random()) < u - u2:
                                y, r, u, gy, gs, sv = y2, r2, u2, gy2, gs2, sv2; a2 = True; bm_[0] += 1
                    if BMN[0] <= 400:
                        BMS[0] *= float(onp.exp((float(a2) - 0.3) / onp.sqrt(BMN[0])))
            q = pfull(y); dv = derived(q[:3]); T_ = temp(sv, gs) if t_ % 5 == 0 else None
            if _BMARG and _POISLIK:
                q = onp.array(q); q[3] = _bh
            rec.append(dict(t=t_, bm=bm_, bms=(BMS[0] if NBM else None), acc=bool(acc), dH=float(dH) if onp.isfinite(dH) else None, eps=float(e_), U=float(u), L=int(NLt), p=q.tolist(), Om=dv[0], s8=dv[1], h=dv[2], T=T_, beta=BETA, pyr=({str(k_): v_ for k_, v_ in PYR_W.items()} if PYRS else None), tm=tm_, tms=(list(TMS) if NTM else None)))
            _tlast = time.time() - t1
            if SNAP:
                _a, _b = _slices(field(y, r), q); onp.savez(SNAPD / f"snap_{t_:05d}.npz", dL=_a, dm=_b, p=q, Om=dv[0], s8=dv[1], h=dv[2], U=float(u), acc=bool(acc))
            log(f"[jhmc] {tag} t {t_:4d} {'A' if acc else 'r'} dH {dH:+.3f} eps {e_:.4f}  Om {dv[0]:.4f} s8 {dv[1]:.4f} h {dv[2]:.4f} c_d {q[3]:.4f}  U {u:.1f}"
                + (f"  T {onp.round(T_, 3)}" if T_ else "") + (f"  theta moves acc {tm_[0]}/{tm_[2]} {tm_[1]}/{tm_[3]} scales {onp.round(TMS, 3)}" if tm_ else "") + f"  ({time.time() - t1:.0f}s)")
            if t_ % int(os.environ.get("MU_J_SAVE", 10)) == int(os.environ.get("MU_J_SAVE", 10)) - 1:   # MU_J_SAVE=1 with long trajectories (9.175)
                _tmp = JD / f"chain_{tag}.json.tmp"; _tmp.write_text(json.dumps(dict(p0=p0.tolist(), free=FREE, sd=SDT.tolist(), shift=USEB, arm=ARM, pkprior=(dict(mean=PKPR[0].tolist(), prec=PKPR[1].tolist()) if PKPR is not None else None), tmap=(TMAP if NTM else None), rec=rec))); os.replace(_tmp, JD / f"chain_{tag}.json")
                _tz = JD / f"state_{tag}.tmp.npz"; onp.savez(_tz, y=y, r=onp.asarray(r), eps=eps, n=len(rec), **(dict(tmsc=onp.array(TMS), tmn=onp.array(TMN)) if NTM else {})); os.replace(_tz, ST)
        sys.exit(0)
    if MODE == "fdconv":
        # 9.107: does the finite-difference H converge in the warm iterations it is given? For seed i: the base simulation at p and the
        # simulations at p + delta_j e_j, ALL warm from the same base MAP (shat_sim i of MU_RUN) for the same iterations; the score recorded at
        # checkpoints MU_FC_ITS, so continued convergence of the base cancels in H_.j(its) = -(g_j(its) - g_base(its)) / delta_j.
        FREE = [int(v) for v in os.environ.get("MU_FREE", "0,1,2,3").split(",")]
        DEL = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
        CK = [int(v) for v in os.environ.get("MU_FC_ITS", "10,20,30,50,80,120,180,250,350").split(",")]
        OUT = RUN / f"fdconv_{os.environ.get('MU_FC_TAG', 'a')}"; OUT.mkdir(exist_ok=True); pj = jnp.asarray(p)
        for i_ in [int(v) for v in os.environ.get("MU_FC_SEEDS", "0").split(",")]:
            s0 = jnp.asarray(onp.load(RUN / f"shat_sim{i_:03d}.npy").astype(onp.float64))
            for lab, jj in [("base", None)] + [(f"d{jj}", jj) for jj in FREE]:
                fo = OUT / f"seed{i_:03d}_{lab}.npz"
                if fo.exists():
                    continue
                d, _s = sim_at(i_, p if jj is None else p + DEL[jj] * onp.eye(NP_)[jj]); rec = {}; t1 = time.time()

                def cb(k_, x_):
                    if k_ in CK:
                        u_, (_gs, gp_) = vgc(x_, pj, d, TK_); rec[k_] = (float(u_), onp.asarray(gp_))
                g0u = vgc(s0, pj, d, TK_); rec[0] = (float(g0u[0]), onp.asarray(g0u[1][1]))
                map_c(d, p, max(CK), f" fdconv sim{i_:03d} {lab}", s0=s0, cb=cb)
                ks = sorted(rec); onp.savez(fo, its=onp.array(ks), U=onp.array([rec[k][0] for k in ks]), g=onp.array([rec[k][1] for k in ks]))
                log(f"[fdconv] sim{i_:03d} {lab}: U {rec[ks[0]][0]:.1f} -> {rec[ks[-1]][0]:.1f}  ({time.time() - t1:.0f}s)")
            if all((OUT / f"seed{i_:03d}_d{jj}.npz").exists() for jj in FREE):
                b = onp.load(OUT / f"seed{i_:03d}_base.npz")
                for k_, it_ in enumerate(b["its"]):
                    Hk = onp.stack([-(onp.load(OUT / f"seed{i_:03d}_d{jj}.npz")["g"][k_] - b["g"][k_])[FREE] / DEL[jj] for jj in FREE], 1)
                    log(f"[fdconv] sim{i_:03d} its {it_:4d}: H diag {onp.round(onp.diag(Hk), 1)}")
        sys.exit(0)
    if MODE == "himp":
        # 9.107 (user, 2026-11-09: "experiment with non-finite difference gradients"): the MUSE H at fixed seeds by IMPLICIT DIFFERENTIATION instead of
        # finite differences. H_ij = -d/dp'_j g_i(p, s_hat(p, x(p')), x(p')) with t_j = dx/dp'_j (JVP of the simulator, common random numbers),
        # ds_j = -A^-1 (d^2U/ds dx) t_j (A = latent Hessian at the MAP, preconditioned CG on Hessian-vector products, preconditioner 1/(1+F)), and
        # dg = (d^2U/dp dx) t_j + (d^2U/dp ds) ds_j. Also the FROZEN-phase H (ds = 0) = what an unconverged finite-difference MAP tends to.
        # MU_RUN = a finished one-round run at p (reads its shat_sim*.npy and, if present, its r0_fd* jobs for a per-seed comparison).
        FREE = [int(v) for v in os.environ.get("MU_FREE", "0,1,2,3").split(",")]; NF = len(FREE)
        DEL = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
        SEEDS = [int(v) for v in os.environ.get("MU_HI_SEEDS", "0,1,2,3").split(",")]; NCG, TOL = int(os.environ.get("MU_HI_CG", 400)), float(os.environ.get("MU_HI_TOL", 1e-5))
        NPOL = int(os.environ.get("MU_HI_POLISH", 0)); pj = jnp.asarray(p); OUT = RUN / f"himp_{os.environ.get('MU_HI_TAG', 'a')}"; OUT.mkdir(exist_ok=True)
        # The forward's gather / scatter / short-range force carry hand-written FIRST-order VJPs (not twice differentiable), so every second
        # derivative is a central difference of EXACT first-order autodiff gradients along one direction (eps relative MU_HI_EPS, error ~eps^2;
        # no re-optimisation): A v = d/de grad_s U(s + e v); d grad_s U / dp_i; d grad_x U / dp_i and d grad_x U(s + e v) / de. Then for each free i:
        # v_i = A^-1 dg_i/ds (CG), phi_i's x-gradient c_i = d grad_x U/dp_i - d grad_x U(s + e v_i)/de, H_i. = -VJP of the simulator with c_i.
        EPS = float(os.environ.get("MU_HI_EPS", 1e-4))
        gsx = jax.jit(jax.grad(Uc, (0, 2)), static_argnums=())
        def dirdiff(fn, base, dirn, scale):
            e_ = EPS * scale; return [(a_ - b_) / (2 * e_) for a_, b_ in zip(fn(base + e_ * dirn), fn(base - e_ * dirn))]
        gs_f = lambda s_, d_: gsx(s_, pj, d_, TK_)[0]
        def hvp(s_, d_, v_):
            nv = float(jnp.linalg.norm(v_)); return dirdiff(lambda q_: [gsx(q_, pj, d_, TK_)[0]], s_, v_ / nv, float(jnp.linalg.norm(s_)))[0] * nv
        def dp_grads(s_, d_, ii):                      # (d grad_s U / dp_i, d grad_x U / dp_i)
            return dirdiff(lambda q_: list(gsx(s_, q_, d_, TK_)), pj, jnp.asarray(onp.eye(NP_)[ii]), float(DEL[ii]) / EPS * 1e-3)
        def dx_along(s_, d_, v_):                      # d grad_x U(s + e v) / de
            nv = float(jnp.linalg.norm(v_)); return dirdiff(lambda q_: [gsx(q_, pj, d_, TK_)[1]], s_, v_ / nv, float(jnp.linalg.norm(s_)))[0] * nv
        Pk = lambda v_: pre(v_, None)[0]               # the MAP's own preconditioner (MU_PRE=masked: 1 + F inside the band only)
        vdot = lambda a_, b_: float(jnp.vdot(a_, b_))

        def pcg(s_, d_, b_):
            x_ = jnp.zeros_like(b_); r_ = b_; z_ = Pk(r_); q_ = z_; rz = vdot(r_, z_); bn = vdot(b_, b_) ** 0.5
            for it in range(NCG):
                Aq = hvp(s_, d_, q_); a_ = rz / vdot(q_, Aq)
                if a_ <= 0:
                    log(f"[himp]   CG: negative curvature at it {it}"); break
                x_ = x_ + a_ * q_; r_ = r_ - a_ * Aq; rn = vdot(r_, r_) ** 0.5
                if it % 25 == 0:
                    log(f"[himp]   CG it {it}: rel res {rn / bn:.2e}  qAq/qq {vdot(q_, Aq) / vdot(q_, q_):.4g}")
                if rn < TOL * bn:
                    break
                z_ = Pk(r_); rz2 = vdot(r_, z_); q_ = z_ + (rz2 / rz) * q_; rz = rz2
            return x_, it + 1, rn / bn
        if os.environ.get("MU_HI_CHECK"):            # diagnostic: curvature v.Av / v.v along random and preconditioned-random directions at two eps, symmetry u.Av - v.Au
            d, _s = sim_at(SEEDS[0], p); sh = jnp.asarray(onp.load(RUN / f"shat_sim{SEEDS[0]:03d}.npy").astype(onp.float64))
            if NPOL:
                sh, _u, _g = map_c(d, p, NPOL, f" himp polish sim{SEEDS[0]:03d}", s0=sh)
            log(f"[himp-check] |grad_s| {float(jnp.linalg.norm(gs_f(sh, d))):.3e}  |s| {float(jnp.linalg.norm(sh)):.1f}")
            rk = onp.random.default_rng(7); vs = [jnp.asarray(rk.standard_normal(M.SHAPE)) for _ in range(2)] + [Pk(jnp.asarray(rk.standard_normal(M.SHAPE)))]
            g1, g2 = gs_f(sh, d), gs_f(sh, d)
            log(f"[himp-check] repeatability |g(s) - g(s)| / |g(s)| {float(jnp.linalg.norm(g1 - g2) / jnp.linalg.norm(g1)):.2e}; dtype {g1.dtype}")
            for e0 in [float(v) for v in os.environ["MU_HI_CHECK"].split(",")]:
                EPS = e0; Av = [hvp(sh, d, v_) - v_ for v_ in vs]   # likelihood part only (the prior's identity removed)
                log(f"[himp-check] eps {e0:g}: likelihood Rayleigh " + " ".join(f"{vdot(v_, a_) / vdot(v_, v_):.5g}" for v_, a_ in zip(vs, Av))
                    + f"; symmetry (u.Av - v.Au)/(|u||Av|) {(vdot(vs[0], Av[1]) - vdot(vs[1], Av[0])) / float(jnp.linalg.norm(vs[0]) * jnp.linalg.norm(Av[1])):.2e}")
            sys.exit(0)
        for i_ in SEEDS:
            fo = OUT / f"seed{i_:03d}.npz"
            if fo.exists():
                continue
            t1 = time.time(); d, _s = sim_at(i_, p); sh = jnp.asarray(onp.load(RUN / f"shat_sim{i_:03d}.npy").astype(onp.float64))
            if NPOL:
                sh, _u, _g = map_c(d, p, NPOL, f" himp polish sim{i_:03d}", s0=sh)
            gn = float(jnp.linalg.norm(gs_f(sh, d))); Hf, Hi = onp.zeros((NF, NF)), onp.zeros((NF, NF)); info = []
            simvjp = lambda cx_: onp.asarray(jax.grad(lambda q_: jnp.vdot(sim_at(i_, q_)[0], cx_))(pj))
            for c_, ii in enumerate(FREE):
                w_, cpx = dp_grads(sh, d, ii)
                v_, nit, rel = pcg(sh, d, w_)
                Hf[c_, :] = -simvjp(cpx)[FREE]; Hi[c_, :] = -simvjp(cpx - dx_along(sh, d, v_))[FREE]
                info.append((nit, rel, float(jnp.linalg.norm(v_))))
                log(f"[himp] sim{i_:03d} row {PN[ii]}: CG {nit} its rel res {rel:.1e} |v| {info[-1][2]:.3g}; frozen {onp.round(Hf[c_], 1)} implicit {onp.round(Hi[c_], 1)}  ({time.time() - t1:.0f}s)")
            fd = None
            if all((RUN / f"r0_fd{jj}_{i_:03d}.npz").exists() for jj in FREE):
                g0 = onp.load(RUN / f"r0_sim{i_:03d}.npz")["g"]
                fd = onp.stack([-(onp.load(RUN / f"r0_fd{jj}_{i_:03d}.npz")["g"] - g0)[FREE] / DEL[jj] for jj in FREE], 1)
            onp.savez(fo, H_frozen=Hf, H_imp=Hi, H_fd=fd if fd is not None else onp.nan, grad_s_norm=gn, cg=onp.array(info))
            log(f"[himp] sim{i_:03d}: |grad_s| at MAP {gn:.2e}; diag frozen {onp.round(onp.diag(Hf), 1)} implicit {onp.round(onp.diag(Hi), 1)}"
                + (f" FD {onp.round(onp.diag(fd), 1)}" if fd is not None else "") + f"  ({time.time() - t1:.0f}s)")
        sys.exit(0)
    if MODE == "rune":
        # 9.98 (user, 2026-11-07: bias-term marginalisation per 9.94 -- fewer free coefficients): MUSE on an ENSEMBLE of data sets against one shared
        # simulation set. Free parameters MU_FREE (indices into (omega_m, lnA, h, c_delta, c_delta2, c_s2, c_lap); default theta + b1 = 0,1,2,3), the
        # rest HELD at MU_P0's values (default prior mean) in the MAP, the score and the simulations. Data: MU_DATA_LIST, entries "aba<ph>" (Abacus
        # sbc_data_ph<ph>.npz, truth theta = c000) or "mock<seed>" (self-mock at the true theta; MU_MOCK_C = held: coefficients drawn only for the free
        # ones, the held ones at their held values; drawn: all from the prior). Per round at the shared centre p: NSIM sims, every data set, and at
        # rounds MU_HFD_ROUNDS the finite-difference H over the free parameters (MU_HFD_M seeds, warm from their base sims). Per data set b: z_b and the
        # one-step estimate p_b = p - H^-1 z_b. The centre moves to the mean of the p_b (MU_CENTER=ensemble) or to the first data set's (first), damped
        # by MU_DAMP and capped at MU_TRUST sigma per component. With the centre near the ensemble, p_b are the per-box MUSE estimates (linear in the
        # offset from the centre); their covariance (H^-1 J H^-T)^-1 + P^-1 inverted.
        FREE = [int(v) for v in os.environ.get("MU_FREE", "0,1,2,3").split(",")]; NF = len(FREE); FN = [PN[i] for i in FREE]
        DL = [v for v in os.environ["MU_DATA_LIST"].split(",") if v]; CENTER = os.environ.get("MU_CENTER", "ensemble")
        DAMP = float(os.environ.get("MU_DAMP", 1.0)); _tr = [float(v) for v in os.environ.get("MU_TRUST", "2.0").split(",")]
        TRUST = onp.array(_tr if len(_tr) == len(FREE) else _tr[:1] * len(FREE))     # per free parameter (9.100: b1 may take larger steps than theta)
        HR = [int(v) for v in os.environ.get("MU_HFD_ROUNDS", "0").split(",") if v]
        DEL = onp.array([float(v) for v in os.environ.get("MU_HFD_DELTA", "0.006,0.1,0.013,0.045,0.04,0.035,0.25").split(",")])
        PiF = Pinv[onp.ix_(FREE, FREE)]; MUF = MU_[FREE]; WIT = int(os.environ.get("MU_WARM_ITS", 30))

        def data_of(name):
            if name.startswith("aba"):
                z_ = onp.load(Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/sbc_data_ph{name[3:]}.npz")); return jnp.asarray(z_["data"]), jnp.asarray(z_["s"]), onp.r_[TH_TRUE, BMU]
            seed = int(name[4:]); rng = onp.random.default_rng(seed); s_ = jnp.asarray(rng.standard_normal(M.SHAPE)); c_ = BMU + BSD * rng.standard_normal(len(BMU))
            if os.environ.get("MU_MOCK_C", "held") == "held":
                held = [i - 3 for i in range(3, NP_) if i not in FREE]; c_[held] = P0F[3:][held]
            elif os.environ.get("MU_MOCK_C") == "fixed":   # one "HOD" for the whole ensemble (as for the Abacus boxes): every coefficient at the held / prior-mean value
                c_ = P0F[3:].copy()
            pt = onp.r_[TH_TRUE, c_]; Sv, vf, tb = PK(jnp.asarray(pt)); G = GCH(s_, Sv, vf, tb); Gf, dd = SPF(G, jnp.zeros(M.SHAPE))   # PK: MU_DM=1 mocks are real-space matter like the simulations (9.166; was T3.pack: RSD + FoG in the DM-only mock)
            n = jnp.asarray(rng.standard_normal(M.SHAPE)) / onp.sqrt(M.N_BAR * M.DX ** 3)
            return -dd + jnp.tensordot(jnp.asarray(c_), Gf, 1) + n, s_, pt
        P0F = p.copy()                                 # the full start vector: held components stay at these values
        if os.environ.get("MU_GENCHECK"):              # 9.98 diagnostic: the mock and the simulation of the SAME seed at the same p must be identical
            sd_ = int(os.environ["MU_GENCHECK"]); dm, sm, pt = data_of(f"mock{sd_}"); ds, ss = sim_at(sd_, p)
            log(f"[gencheck] seed {sd_}: p {onp.round(p, 5)} truth {onp.round(pt, 5)}; max|s diff| {float(jnp.abs(sm - ss).max()):.3e}; max|data diff| {float(jnp.abs(dm - ds).max()):.3e}; "
                f"data std {float(dm.std()):.4f} / {float(ds.std()):.4f}"); sys.exit(0)
        for r in range(ROUNDS):
            fth = RUN / f"p_r{r}.json"
            if r == 0 and not fth.exists():
                _tmp = RUN / f"p_r0.{K}.tmp"; _tmp.write_text(json.dumps(dict(p=p.tolist()))); os.replace(_tmp, fth)
            while not fth.exists():
                time.sleep(5)
            p = onp.asarray(json.loads(fth.read_text())["p"])
            if (RUN / f"p_r{r + 1}.json").exists():       # round already finished (e.g. data sets added on a restart): do not back-fill it
                continue
            jobs_r = [f"sim{i:03d}" for i in range(NSIM)] + list(DL) + ([f"fd{jj}_{i:03d}" for jj in FREE for i in range(HFD_M)] if r in HR else [])
            for j in jobs_r:
                fo = RUN / f"r{r}_{j}.npz"
                try:
                    os.close(os.open(RUN / f"r{r}_{j}.lock", os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    continue
                if time.time() > end_t:
                    os.remove(RUN / f"r{r}_{j}.lock"); log("[musee] time limit (claim released)"); sys.exit(0)
                t1 = time.time()
                if j.startswith("fd"):
                    jj, i_ = int(j[2:].split("_")[0]), int(j.split("_")[1]); d, s_t = sim_at(i_, p + DEL[jj] * onp.eye(NP_)[jj]); src = RUN / f"shat_sim{i_:03d}.npy"
                elif j.startswith("sim"):
                    d, s_t = sim_at(int(j[3:]), p); src = RUN / f"shat_{j}.npy"
                else:
                    d, s_t, _pt = data_of(j); src = RUN / f"shat_{j}.npy"
                if os.environ.get("MU_START") == "truth":   # 9.99: the latent optimisation started at the TRUE phases (MU_NITER_COLD_MIN=0 MU_NITER=0: the score AT the true phases, no MAP)
                    x, u, g = map_c(d, p, N0, f" r{r} {j} from-truth", s0=s_t)
                elif WIT and src.exists():
                    wit_ = int(os.environ.get("MU_FD_WARM_ITS", WIT)) if j.startswith("fd") else WIT   # 9.105: finite-difference jobs start from the converged base MAP
                    x, u, g = map_c(d, p, wit_, f" r{r} {j} warm", s0=jnp.asarray(onp.load(src).astype(onp.float64)))
                else:
                    x, u, g = map_c(d, p, N0, f" r{r} {j}")
                    nit, utol, nmax = N0, float(os.environ.get("MU_UTOL", 0.5)), int(os.environ.get("MU_NITER_MAX", 800))
                    while N0 > 0 and nit < nmax:               # 9.99: a cold MAP can stall far from converged (U 100-370 high after 200 its): continue
                        x2, u2, g2 = map_c(d, p, 50, f" r{r} {j} cont", s0=x); nit += 50     # in blocks of 50 until U drops by < MU_UTOL per block
                        done_ = u - u2 < utol; x, u, g = x2, u2, g2
                        if done_:
                            break
                    log(f"[musee] r{r} {j}: cold MAP {nit} iterations, U {u:.2f}")
                if not j.startswith("fd"):
                    onp.save(RUN / f"shat_{j}.npy", onp.asarray(x, onp.float32))
                onp.savez(fo, g=g, U=u, p=p)
                log(f"[musee] r{r} {j}: U {u:.1f}, dU/dp(free) {onp.round(g[FREE], 1)}  ({time.time() - t1:.0f}s; total {time.time() - t0:.0f}s)")
            while not all((RUN / f"r{r}_{j}.npz").exists() for j in jobs_r):
                time.sleep(5)
            if (RUN / f"p_r{r + 1}.json").exists():
                continue
            GS = onp.array([onp.load(RUN / f"r{r}_sim{i:03d}.npz")["g"][FREE] for i in range(NSIM)]); J = onp.cov(GS.T); gm = GS.mean(0)
            if r in HR:
                G0 = GS[:HFD_M]; HF = onp.stack([-(onp.array([onp.load(RUN / f"r{r}_fd{jj}_{i:03d}.npz")["g"][FREE] for i in range(HFD_M)]) - G0).mean(0) / DEL[jj] for jj in FREE], 1)
                onp.save(RUN / "H_fd.npy", HF); log(f"[musee] finite-difference H (free block) diag {onp.round(onp.diag(HF), 1)} vs J diag {onp.round(onp.diag(J), 1)}; asymmetry {abs(HF - HF.T).max() / abs(HF).max():.3f}")
            HF = onp.load(RUN / "H_fd.npy") if (RUN / "H_fd.npy").exists() else J
            Ht = HF + PiF; Hi_ = onp.linalg.inv(HF); Sig = onp.linalg.inv(onp.linalg.inv(Hi_ @ J @ Hi_.T) + PiF); sd = onp.sqrt(onp.diag(Sig))
            est = {}
            PKJ = json.load(open(os.environ["MU_PK_PRIOR"])) if os.environ.get("MU_PK_PRIOR") else None; PKI = float(os.environ.get("MU_PK_INFL", 1.0))
            thi = [i for i, f_ in enumerate(FREE) if f_ < 3]
            for b in DL:
                gb = onp.load(RUN / f"r{r}_{b}.npz")["g"][FREE]; zb = gb - gm + PiF @ (p[FREE] - MUF); pb = p[FREE] - onp.linalg.solve(Ht, zb); pb_np = pb.copy()
                if PKJ is not None and b.startswith("aba"):   # 9.101: the box's own P(k)-only posterior (9.94 b1 recipe) as a Gaussian prior on theta, cov x MU_PK_INFL
                    pk = PKJ[b[3:]]["hmc"]; Pb = onp.zeros((NF, NF)); Pb[onp.ix_(thi, thi)] = onp.linalg.inv(onp.asarray(pk["cov_theta"]) * PKI); mb = onp.zeros(NF)
                    mb[thi] = TH_TRUE + onp.asarray(pk["shift_theta"]); pb = p[FREE] - onp.linalg.solve(Ht + Pb, zb + Pb @ (p[FREE] - mb))
                tb_ = data_of(b)[2] if b.startswith("mock") else onp.r_[TH_TRUE, BMU]; full = p.copy(); full[FREE] = pb
                est[b] = dict(z_over_sd=(zb / onp.sqrt(onp.diag(J))).tolist(), p_free=pb.tolist(), p_free_noprior=pb_np.tolist(), truth_free=tb_[FREE].tolist(), pulls=((pb - tb_[FREE]) / sd).tolist(),
                              derived=derived(full[:3]), offset_from_centre_sd=((pb - p[FREE]) / sd).tolist())
                log(f"[musee] r{r} {b}: z/sd {onp.round(zb / onp.sqrt(onp.diag(J)), 2)}; estimate {onp.round(pb, 4)} (Omega_m {derived(full[:3])[0]:.4f} sigma_8 {derived(full[:3])[1]:.4f}); "
                    f"pulls vs truth " + " ".join(f"{n} {q:+.2f}" for n, q in zip(FN, (pb - tb_[FREE]) / sd)))
            tgt = (onp.mean([est[b]["p_free"] for b in DL], 0) if CENTER == "ensemble" else onp.median([est[b]["p_free"] for b in DL], 0) if CENTER == "median"
                   else onp.asarray(est[DL[0]]["p_free"]))
            step = onp.clip(DAMP * (tgt - p[FREE]), -TRUST * sd, TRUST * sd); pn = p.copy(); pn[FREE] = p[FREE] + step; pn = onp.clip(pn, LO, HI)
            rec = dict(round=r, p=p.tolist(), free=FREE, J=J.tolist(), H=HF.tolist(), Sigma=Sig.tolist(), sigma=sd.tolist(), est=est, p_next=pn.tolist(),
                       step_over_sd=(step / sd).tolist(), derived_next=derived(pn[:3]))
            (RUN / f"round{r}.json").write_text(json.dumps(rec, indent=1))
            _tmp = RUN / f"p_r{r + 1}.{K}.tmp"; _tmp.write_text(json.dumps(dict(p=pn.tolist()))); os.replace(_tmp, RUN / f"p_r{r + 1}.json")
            log(f"[musee] ROUND {r}: centre step / sd {onp.round(step / sd, 2)} -> {onp.round(pn[FREE], 4)} (Omega_m {derived(pn[:3])[0]:.4f} sigma_8 {derived(pn[:3])[1]:.4f}); sigma {onp.round(sd, 4)}")
        log(f"[musee] worker {K} done ({time.time() - t0:.0f}s)"); sys.exit(0)
    for r in range(ROUNDS):
        fth = RUN / f"p_r{r}.json"
        if r == 0 and not fth.exists():
            _tmp = RUN / f"p_r0.{K}.tmp"; _tmp.write_text(json.dumps(dict(p=p.tolist()))); os.replace(_tmp, fth)
        while not fth.exists():
            time.sleep(5)
        p = onp.asarray(json.loads(fth.read_text())["p"])
        jobs_r = jobs + [f"data{v}" for v in (XD if r >= int(os.environ.get("MU_XD_FROM", 0)) else [])] + ([f"fd{jj}_{i:03d}" for jj in range(NP_) for i in range(HFD_M)] if r == HFD_R else [])
        for j in jobs_r:
            fo = RUN / f"r{r}_{j}.npz"
            try:
                os.close(os.open(RUN / f"r{r}_{j}.lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if time.time() > end_t:
                log("[musec] time limit"); sys.exit(0)
            t1 = time.time()
            if j == "data":
                d, s_t = D_DATA, S_DATA
            elif j.startswith("data"):
                d, s_t, _c = simulate(int(j[4:]), TH_TRUE)
            elif j.startswith("fd"):                   # the simulation of seed i drawn at p + delta_j e_j, its MAP and score at p
                jj, i_ = int(j[2:].split("_")[0]), int(j.split("_")[1]); d, s_t = sim_at(i_, p + HFD_D[jj] * onp.eye(NP_)[jj])
            else:
                d, s_t = sim_at(int(j[3:]), p)
            WIT = int(os.environ.get("MU_WARM_ITS", 0)); src = RUN / (f"shat_sim{j.split('_')[1]}.npy" if j.startswith("fd") else f"shat_{j}.npy")
            if WIT and src.exists():                   # 9.91: warm start from this seed's MAP at the previous p (score within 0.02 sd(g_sim) of a cold MAP in 30 its)
                x, u, g = map_c(d, p, WIT, f" r{r} {j} warm", s0=jnp.asarray(onp.load(src).astype(onp.float64)))
            else:
                x, u, g = map_c(d, p, N0, f" r{r} {j}")
            if not j.startswith("fd"):
                onp.save(RUN / f"shat_{j}.npy", onp.asarray(x, onp.float32))
            km_ = M.kgrid(); X_ = onp.fft.rfftn(onp.asarray(x)); S_ = onp.fft.rfftn(onp.asarray(s_t)); m_ = (km_ > 0) & (km_ <= 0.1)
            slope = float((X_[m_] * S_[m_].conj()).real.sum() / (abs(S_[m_]) ** 2).sum())
            onp.savez(fo, g=g, U=u, p=p, slope=slope)
            log(f"[musec] r{r} {j}: U {u:.1f}, dU/dp {onp.round(g, 1)}, MAP slope on s_true at k <= 0.1 {slope:.3f}  ({time.time() - t1:.0f}s; total {time.time() - t0:.0f}s)")
        while not all((RUN / f"r{r}_{j}.npz").exists() for j in jobs_r):
            time.sleep(5)
        if (RUN / f"p_r{r + 1}.json").exists():
            continue
        gd = onp.load(RUN / f"r{r}_data.npz")["g"]; GS = onp.array([onp.load(RUN / f"r{r}_{j}.npz")["g"] for j in jobs[1:]])
        J = onp.cov(GS.T); z = gd - GS.mean(0) + Pinv @ (p - MU_)
        HFD = None
        if r == HFD_R:                                 # H_ij = -d/dp'_j <g_i(p, x(p'))>, common random numbers, one-sided
            G0 = onp.array([onp.load(RUN / f"r{r}_sim{i:03d}.npz")["g"] for i in range(HFD_M)])
            HFD = onp.stack([-(onp.array([onp.load(RUN / f"r{r}_fd{jj}_{i:03d}.npz")["g"] for i in range(HFD_M)]) - G0).mean(0) / HFD_D[jj] for jj in range(NP_)], 1)
            onp.save(RUN / f"H_fd_r{r}.npy", HFD); log(f"[musec] finite-difference H (diag) {onp.round(onp.diag(HFD), 1)} vs J (diag) {onp.round(onp.diag(J), 1)}")
        if HFD is not None:
            H = HFD + Pinv
        elif r == 0:
            H = (onp.load(os.environ["MU_H0"]) + Pinv) if os.environ.get("MU_H0") else J + Pinv
        elif os.environ.get("MU_BROYDEN", "1") == "0" and os.environ.get("MU_H0"):   # 9.91: hold the finite-difference H (Broyden from large noisy steps corrupted it)
            H = onp.load(os.environ["MU_H0"]) + Pinv
        else:                                          # Broyden (good) update of the MUSE Jacobian from the last step, common random numbers
            prv = json.loads((RUN / f"round{r - 1}.json").read_text()); H = onp.asarray(prv["H"]); dp = p - onp.asarray(prv["p"]); dz = z - onp.asarray(prv["z"])
            H = H + onp.outer(dz - H @ dp, dp) / (dp @ dp)
        step = -onp.linalg.solve(H, z)
        Hi = onp.linalg.inv(H); Sig = Hi @ (J + Pinv) @ Hi.T; SigJ = onp.linalg.inv(J + Pinv)
        sdJ = onp.sqrt(onp.diag(SigJ)); lim = float(os.environ.get("MU_TRUST", 4.0)) * sdJ; step = onp.clip(step, -lim, lim)            # trust region: <= 4 sigma per component per round
        pn = onp.clip(p + step, LO, HI)
        zs = z / onp.sqrt(onp.diag(J) / 1.0)
        if HFD is not None:                            # the likelihood-only MUSE covariance H^-1 J H^-T, combined with the coefficient prior
            Hi_ = onp.linalg.inv(HFD); Sl = Hi_ @ J @ Hi_.T; Sig = onp.linalg.inv(onp.linalg.inv(Sl) + Pinv)
        extra = {}
        for v in (XD if r >= int(os.environ.get("MU_XD_FROM", 0)) else []):   # each extra data set: its own z against the shared simulations and its Newton estimate
            gx_ = onp.load(RUN / f"r{r}_data{v}.npz")["g"]; zx = gx_ - GS.mean(0) + Pinv @ (p - MU_); px = p - onp.linalg.solve(H, zx)
            _, _, cx = simulate(v, TH_TRUE); tx = onp.r_[TH_TRUE, cx]; sdx = onp.sqrt(onp.abs(onp.diag(Sig)))
            extra[str(v)] = dict(z_over_sd=(zx / onp.sqrt(onp.diag(J))).tolist(), p_est=px.tolist(), truth=tx.tolist(), pulls=((px - tx) / sdx).tolist(), derived=derived(px[:3]))
            log(f"[musec] data seed {v}: z / sd {onp.round(zx / onp.sqrt(onp.diag(J)), 2)}; one-step estimate {onp.round(px, 4)} (Omega_m {derived(px[:3])[0]:.4f} sigma_8 {derived(px[:3])[1]:.4f}); "
                f"pulls " + " ".join(f"{n} {q:+.2f}" for n, q in zip(PN, (px - tx) / sdx)))
        rec = dict(round=r, extra=extra, p=p.tolist(), z=z.tolist(), z_over_sd=zs.tolist(), J=J.tolist(), H=H.tolist(), step=step.tolist(), p_next=pn.tolist(),
                   sigma_J=sdJ.tolist(), sigma_sandwich=onp.sqrt(onp.abs(onp.diag(Sig))).tolist(), Sigma_sandwich=Sig.tolist(), Sigma_J=SigJ.tolist(), truth=P_TRUE.tolist(),
                   derived_next=derived(pn[:3]), derived_truth=derived(P_TRUE[:3]))
        (RUN / f"round{r}.json").write_text(json.dumps(rec, indent=1))
        _tmp = RUN / f"p_r{r + 1}.{K}.tmp"; _tmp.write_text(json.dumps(dict(p=pn.tolist()))); os.replace(_tmp, RUN / f"p_r{r + 1}.json")
        log(f"[musec] ROUND {r}: z / sd(g_sim) {onp.round(zs, 2)}; p -> {onp.round(pn, 4)} (Omega_m {derived(pn[:3])[0]:.4f} sigma_8 {derived(pn[:3])[1]:.4f}); "
            f"sigma (J) {onp.round(sdJ, 4)}; pulls of the NEW p vs truth (J sigma) " + " ".join(f"{n} {(pn[i] - P_TRUE[i]) / sdJ[i]:+.2f}" for i, n in enumerate(PN)))
    log(f"[musec] worker {K} done ({time.time() - t0:.0f}s)"); sys.exit(0)

if MODE == "run":
    RUN = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{os.environ['MU_RUN']}"); RUN.mkdir(parents=True, exist_ok=True)
    K, NW = int(os.environ.get("MU_WORKER", 0)), int(os.environ.get("MU_NW", 1))
    NSIM, ROUNDS = int(os.environ.get("MU_NSIM", 24)), int(os.environ.get("MU_ROUNDS", 4))
    N0, NW_IT = int(os.environ.get("MU_NITER", 300)), int(os.environ.get("MU_NITER_WARM", 150))
    end_t = float(os.environ.get("OM_END_TIME", 1e18))
    jobs = ["data"] + [f"sim{i:03d}" for i in range(NSIM)]; WARM = os.environ.get("MU_WARM", "0") == "1"   # default: every MAP cold from s = 0, MU_NITER its (identical procedure for data and sims)
    if os.environ.get("MU_DATA_FILE"):
        _z = onp.load(os.environ["MU_DATA_FILE"]); D_DATA = jnp.asarray(_z["data"]); S_DATA = jnp.asarray(_z["s"]); TH_D = TH_TRUE
    else:
        D_DATA, S_DATA, _c = simulate(int(os.environ.get("MU_DSEED", 1000)), TH_TRUE); TH_D = TH_TRUE
    th = (onp.array([float(v) for v in os.environ["MU_THETA0"].split(",")]) if os.environ.get("MU_THETA0")
          else T3.theta_of(float(os.environ.get("MU_OM0", M.OM_TRUE))))
    log(f"[muse] worker {K}: {len(jobs)} jobs per round, claimed dynamically; cold MAPs of {N0} its; start theta {onp.round(th, 5)} (Omega_m {derived(th)[0]:.4f} sigma_8 {derived(th)[1]:.4f}); truth {onp.round(TH_TRUE, 5)}; "
        f"data {gstats(D_DATA)}  ({time.time() - t0:.0f}s)")
    if os.environ.get("C3_CLEAR_CACHES", "1") == "1":
        import gc
        jax.clear_caches(); gc.collect()
    S_HAT = {}
    for r in range(ROUNDS):
        fth = RUN / f"theta_r{r}.json"
        if r == 0 and not fth.exists():
            _tmp = RUN / f"theta_r0.{K}.tmp"; _tmp.write_text(json.dumps(dict(theta=th.tolist()))); os.replace(_tmp, fth)
        while not fth.exists():
            time.sleep(5)
        th = onp.asarray(json.loads(fth.read_text())["theta"])
        for j in jobs:
            fo = RUN / f"r{r}_{j}.npz"
            try:                                        # claim the job (atomic create); any number of workers, joining at any time
                os.close(os.open(RUN / f"r{r}_{j}.lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if time.time() > end_t:
                log("[muse] time limit"); sys.exit(0)
            t1 = time.time()
            if j == "data":
                d, s_t = D_DATA, S_DATA
            else:
                d, s_t, _c = simulate(int(j[3:]), th)
            prev = RUN / f"shat_{j}.npy"
            s0 = jnp.asarray(onp.load(prev)) if (WARM and prev.exists()) else jnp.zeros(M.SHAPE)
            x, f = map_s(d, th, s0, NW_IT if (WARM and prev.exists()) else N0, tag=f" r{r} {j}")
            u, g = score(x, th, d); corr = float(jnp.corrcoef(x.ravel(), s_t.ravel())[0, 1])
            onp.save(prev, onp.asarray(x, onp.float32)); onp.savez(fo, g=g, U=u, theta=th, corr=corr)
            log(f"[muse] r{r} {j}: U {u:.1f}, dU/dtheta {onp.round(g, 1)}, corr(s_hat, s_true) {corr:.4f}  ({time.time() - t1:.0f}s; total {time.time() - t0:.0f}s)")
        while not all((RUN / f"r{r}_{j}.npz").exists() for j in jobs):
            time.sleep(5)
        gd = onp.load(RUN / f"r{r}_data.npz")["g"]; GS = onp.array([onp.load(RUN / f"r{r}_{j}.npz")["g"] for j in jobs[1:]])
        J = onp.cov(GS.T); z = gd - GS.mean(0); step = -onp.linalg.solve(J, z); Sig = onp.linalg.inv(J)
        sd = onp.sqrt(onp.diag(Sig)); thn = th + step
        if not (RUN / f"theta_r{r + 1}.json").exists():
            rec = dict(round=r, theta=th.tolist(), g_data=gd.tolist(), g_sim_mean=GS.mean(0).tolist(), J=J.tolist(), step=step.tolist(), theta_next=thn.tolist(),
                       sigma=sd.tolist(), pull_next={n: float((thn[i] - TH_D[i]) / sd[i]) for i, n in enumerate(NAMES)}, derived_next=derived(thn),
                       derived_truth=derived(TH_D), mean_err_sigma=(onp.sqrt(onp.diag(J) / len(GS)) / onp.sqrt(onp.diag(J))).tolist())
            (RUN / f"round{r}.json").write_text(json.dumps(rec, indent=1))
            _tmp = RUN / f"theta_r{r + 1}.{K}.tmp"; _tmp.write_text(json.dumps(dict(theta=thn.tolist()))); os.replace(_tmp, RUN / f"theta_r{r + 1}.json")
            log(f"[muse] ROUND {r}: z / sqrt(J/N... ) | step {onp.round(step, 5)} -> theta {onp.round(thn, 5)} = Omega_m {derived(thn)[0]:.4f} sigma_8 {derived(thn)[1]:.4f} h {thn[2]:.4f}; "
                f"sigma (J^-1) {onp.round(sd, 5)}; pulls vs truth " + " ".join(f"{n} {(thn[i] - TH_D[i]) / sd[i]:+.2f}" for i, n in enumerate(NAMES)))
    log(f"[muse] worker {K} done ({time.time() - t0:.0f}s)"); sys.exit(0)
