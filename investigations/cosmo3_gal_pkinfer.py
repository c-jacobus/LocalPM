"""SAMPLING_RESULTS 9.93 (user, 2026-11-07: "work out how best to run the inference using P(k) only on abacus with potential-width HEFT. Try MCLMC
and HMC. Use decomposed HEFT terms. Experimentally confirm how best to do this on held-out boxes").

Model = 9.90: P^l(k) = sum_ij v_i v_j P^l_ij(k; theta), v = (1, x), the component cross multipoles emulated per box (its fixed phases) by a quartic
in theta over the 81-point wide design inside the CAMB table; x = the 4 free HEFT coefficients (c_1 held at 1). Likelihood: P0 + P2, k <= 0.3,
d = P_data - mu, (mu, C) = mean / scatter of the OTHER train boxes' post-fit residuals at the truth (leave-one-out, shrink 0.2, x (1 + 1/n));
x ~ N(mu_x, sd_x); theta flat in the design box.

Common sampling target for every sampler: theta's box via u = tanh(a) (log-Jacobian sum log(1 - u^2): flat prior in u exactly, no hard walls),
whitened by the truth-free MAP's Hessian (multi-start L-BFGS from the prior box), y = y_MAP + L w. Samplers (blackjax 1.5): HMC (window adaptation,
12 leapfrog steps), NUTS (window adaptation), MCLMC (isokinetic McLachlan, L and step size by mclmc_find_L_and_step_size). Every sampler gets the same
gradient budget per chain (PI_GRAD); chains start at the MAP + PI_SPREAD x Laplace draws. Recorded: ESS per 1000 gradient evaluations and split
R-hat (blackjax diagnostics over chains) for omega_m / ln A_s / h, wall time, posterior means / sds, chains whose mean log density is > 15 below
the best (stuck).

Coefficient prior (PI_PRIOR): `tight` = the calibrated N(OM_BM_MU, OM_BM_SD) of the field likelihood; `wide` = sd (2, 2, 2, 5). The residual mean /
covariance are REFITTED under the same prior from the exact truth point of each box's 9.90 narrow design (Gauss-Newton as galpk_prep), so the
debiasing matches the prior.

    python cosmo3_gal_pkinfer.py samplers [boxes]     -> results/cosmo3_gal_pkinfer_samplers{_TAG}.json
    python cosmo3_gal_pkinfer.py coverage [boxes]     -> results/cosmo3_gal_pkinfer_coverage{_TAG}.json  (PI_SAMPLER, PI_PRIOR)
"""
import glob, json, os, re, sys, time
import numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax                                            # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp                               # noqa: E402
import blackjax                                       # noqa: E402
from scipy.optimize import minimize                   # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from itertools import combinations_with_replacement as cwr  # noqa: E402

R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; OUT = "/global/u1/c/cjacobus/LocalPM/results/"; T = "heftthr"; LAM = 0.2
MU_ALL = np.array([float(v) for v in os.environ.get("OM_BM_MU", "0.17908,1.24808,0.47837,-0.10194,-2.00395").split(",")]); BMU0 = MU_ALL[1:]
CH = [int(c) for c in os.environ.get("PI_CH", "1,2,3,4").split(",")]   # 9.94: free channels kept (1 delta, 2 delta^2, 3 s^2, 4 lap delta); others held at 0
ELL0 = os.environ.get("PI_ELL", "02") == "0"; DEBIAS = os.environ.get("PI_DEBIAS", "1") == "1"
PRIOR = os.environ.get("PI_PRIOR", "tight"); BSD0 = {"tight": np.array([0.2, 0.1, 0.1, 0.5]), "wide": np.array([2.0, 2.0, 2.0, 5.0])}[PRIOR]
SEL = np.array(CH) - 1; BMU, BSD = BMU0[SEL], BSD0[SEL]


def vfull(x):                                         # free coefficients (kept channels) -> v = (1, c_1..c_4) with dropped channels at 0
    v = np.zeros(5); v[0] = 1.0; v[1 + SEL] = x; return v
NCH, GRAD, SPREAD, TAG = int(os.environ.get("PI_NCH", 8)), int(os.environ.get("PI_GRAD", 60000)), float(os.environ.get("PI_SPREAD", 1.0)), os.environ.get("PI_TAG", "")
MONO = [m for d in range(5) for m in cwr(range(3), d)]
Zs = np.load(R + "pkcomp_s8grid.npz"); s8i = RegularGridInterpolator((Zs["om"], Zs["h"]), Zs["G"], method="cubic", bounds_error=False, fill_value=None)
BOXES_ALL = sorted({re.search(r"_ph(\d+)_wide", f).group(1) for f in glob.glob(R + f"pkcomp_{T}_{T}_k0.3_ph*_wide.npz")}); TRAIN = [b for b in BOXES_ALL if b != "3001"]


def feats(u):
    u = np.atleast_2d(u); return np.stack([np.prod(u[:, list(m)], 1) if m else np.ones(len(u)) for m in MONO], 1)


def feats_j(u):
    return jnp.stack([jnp.prod(u[jnp.asarray(m)]) if m else jnp.ones(()) for m in MONO])


def model_np(P, x):
    v = vfull(x); return np.einsum("i,j,ijlb->lb", v, v, P)


_RES = {}


def residual(b):
    """post-fit residual at the truth under the current coefficient prior (galpk_prep's Gauss-Newton with its provisional diagonal covariance)."""
    if b not in _RES:
        Z = np.load(R + f"pkcomp_{T}_{T}_k0.3_ph{b}.npz"); assert np.allclose(Z["th"][0], Z["th0"]); P, Pd = Z["P"][0], Z["Pd"]
        nmod = np.array([float(n) for n in np.load(R + "pkinfer_nmodes.npy")]); var = np.r_[2 * (Pd[0] + 2100) ** 2 / nmod, 10 * (Pd[0] + 2100) ** 2 / nmod]; Ci = np.diag(1 / var)
        x = BMU.copy()
        for _ in range(12):
            v = vfull(x); J = 2 * np.einsum("j,ijlb->lbi", v, P).reshape(-1, len(v))[:, 1 + SEL]; r = Pd.ravel() - model_np(P, x).ravel()
            x = x + np.linalg.solve(J.T @ Ci @ J + np.diag(1 / BSD ** 2), J.T @ Ci @ r - (x - BMU) / BSD ** 2)
        _RES[b] = (Pd.ravel() - model_np(P, x).ravel(), x)
    return _RES[b]


# 9.94 options (defaults = the 9.93 recipe):
#   PI_COV   shrink:<lam> (0.2) | diag | gauss  -- covariance of the debiased bandpowers (gauss: the analytic 2P^2/N, 10P^2/N diagonal of galpk_prep)
#   PI_LIK   gauss | sh                         -- sh: Sellentin & Heavens (2016) t-likelihood for a covariance estimated from n boxes
#   PI_STOCH "" | c,k2,q2                       -- free stochastic terms marginalised analytically (C -> C + T S T'): P0 constant (sd 1000),
#                                                  P0 k^2 (sd 1e4), P2 k^2 (sd 1e4)
#   PI_BIAS  x | w                              -- x: sample the 4 coefficients (rank-1 v v'); w: all 14 component weights free and linear,
#                                                  marginalised analytically (Gaussian prior from x's), only theta sampled
#   PI_COORD tanh | u | ridge                   -- theta coordinates: tanh box; plain u with a soft wall; (ln Gamma = ln(omega_m / h), ln sigma_8, h)
#                                                  with the Jacobian of the flat (omega_m, ln A_s, h) prior and the soft wall
COVF, LIKF, STOCH, BIASF, COORD = os.environ.get("PI_COV", "shrink:0.2"), os.environ.get("PI_LIK", "gauss"), os.environ.get("PI_STOCH", ""), os.environ.get("PI_BIAS", "x"), os.environ.get("PI_COORD", "tanh")
_lg = np.log(Zs["G"]); _OM, _HH = np.meshgrid(Zs["om"], Zs["h"], indexing="ij")
_GM = [(i, j) for i in range(6) for j in range(6 - i)]; _om0, _oms, _h0, _hs = Zs["om"].mean(), np.ptp(Zs["om"]) / 2, Zs["h"].mean(), np.ptp(Zs["h"]) / 2
_GA = np.stack([((_OM.ravel() - _om0) / _oms) ** i * ((_HH.ravel() - _h0) / _hs) ** j for i, j in _GM], 1); _GC = np.linalg.lstsq(_GA, _lg.ravel(), rcond=None)[0]
lnG_j = lambda om, h: sum(c * ((om - _om0) / _oms) ** i * ((h - _h0) / _hs) ** j for (i, j), c in zip(_GM, _GC))        # ln(sigma_8 / sqrt(A_s)) surrogate


def cov_excluding(b):
    bs = [x for x in TRAIN if x != b]; Rr = np.array([residual(x)[0] for x in bs]); S = np.cov(Rr.T); n = len(bs)
    if COVF.startswith("shrink"):
        lam = float(COVF.split(":")[1]); C = ((1 - lam) * S + lam * np.diag(np.diag(S))) * (1 + 1.0 / n)
    elif COVF == "diag":
        C = np.diag(np.diag(S)) * (1 + 1.0 / n)
    elif COVF == "gauss":
        Pd = np.load(R + f"pkcomp_{T}_{T}_k0.3_ph{b}.npz")["Pd"]; nmod = np.load(R + "pkinfer_nmodes.npy"); C = np.diag(np.r_[2 * (Pd[0] + 2100) ** 2 / nmod, 10 * (Pd[0] + 2100) ** 2 / nmod])
    if STOCH:
        kc = np.load(R + f"galpk_{T}_k0.3_ph{b}.npz")["k"]; nb = len(kc); cols = []
        for t in STOCH.split(","):
            v = np.zeros(2 * nb)
            if t == "c":
                v[:nb] = 1000.0
            elif t == "k2":
                v[:nb] = 1e4 * kc ** 2
            elif t == "q2":
                v[nb:] = 1e4 * kc ** 2
            cols.append(v)
        Tm = np.array(cols).T; C = C + Tm @ Tm.T
    return (Rr.mean(0) if DEBIAS else np.zeros(Rr.shape[1])), C, n


def build(b):
    Z = np.load(R + f"pkcomp_{T}_{T}_k0.3_ph{b}_wide.npz"); P = Z["P"]; th0, c0, HW, NTR = Z["th0"], Z["c0"], Z["hw"], int(Z["ntrain"])
    K1 = P.shape[1]; u = (Z["th"] - c0) / HW; iu = np.triu_indices(K1); Y = P[:, iu[0], iu[1]].reshape(len(P), -1)
    B = np.linalg.lstsq(feats(u[:NTR]), Y[:NTR], rcond=None)[0]; mu, C, ntr = cov_excluding(b); d = Z["Pd"].ravel() - mu
    ix = np.arange(len(d) // 2) if ELL0 else np.arange(len(d)); d = d[ix]; C = C[np.ix_(ix, ix)]; ixj = jnp.asarray(ix)
    Bj, dj, Cj, Cij = jnp.asarray(B), jnp.asarray(d), jnp.asarray(C), jnp.asarray(np.linalg.inv(C)); iu0, iu1 = jnp.asarray(iu[0]), jnp.asarray(iu[1]); shp = (len(iu[0]),) + P.shape[3:]
    off = jnp.asarray(np.where(iu[0] == iu[1], 1.0, 2.0)); bmu, bsd = jnp.asarray(BMU), jnp.asarray(BSD); c0j, HWj = jnp.asarray(c0), jnp.asarray(HW)
    vbar = vfull(BMU); sdv = np.zeros(5); sdv[1 + SEL] = BSD
    wbar = jnp.asarray(off * vbar[iu[0]] * vbar[iu[1]]); wsd = np.sqrt(vbar[iu[0]] ** 2 * sdv[iu[1]] ** 2 + vbar[iu[1]] ** 2 * sdv[iu[0]] ** 2 + sdv[iu[0]] ** 2 * sdv[iu[1]] ** 2) * off
    free = np.arange(len(iu[0])) != 0; Sw = jnp.asarray(np.diag(wsd[free] ** 2)); freej = jnp.asarray(np.where(free)[0])
    nx = 0 if BIASF == "w" else len(SEL); selj = jnp.asarray(SEL)
    wall = lambda u_: -0.5 * jnp.sum((jnp.maximum(jnp.abs(u_) - 0.995, 0.0) / 0.002) ** 2)

    def theta_of(q):                                   # sampled theta coordinates -> (u, log prior density incl. Jacobian)
        if COORD == "tanh":
            u_ = jnp.tanh(q); return u_, jnp.sum(jnp.log1p(-u_ ** 2))
        if COORD == "u":
            return q, wall(q)
        G, s, h = jnp.exp(q[0]), q[1], q[2]; om = G * h; lnA = 2 * (s - lnG_j(om, h)); u_ = (jnp.stack([om, lnA, h]) - c0j) / HWj
        return u_, jnp.log(2 * h * G) + wall(u_)

    def chi2(r, Cinv_r_, ld):
        c2 = r @ Cinv_r_
        return (-0.5 * c2 if LIKF == "gauss" else -0.5 * ntr * jnp.log1p(c2 / (ntr - 1))) - 0.5 * ld

    def logp_y(y):
        u_, lpr = theta_of(y[:3]); Pp = (feats_j(u_) @ Bj).reshape(shp)
        if BIASF == "w":                               # all component weights linear: r = d - P . wbar, C' = C + T Sw T'
            Tm = Pp.reshape(len(off), -1)[freej][:, ixj].T; r = dj - (wbar @ Pp.reshape(len(off), -1))[ixj]; Cp = Cj + Tm @ Sw @ Tm.T
            Lc = jnp.linalg.cholesky(Cp); ld = 2 * jnp.sum(jnp.log(jnp.diag(Lc))); z_ = jax.scipy.linalg.cho_solve((Lc, True), r)
            return chi2(r, z_, ld) + lpr
        x_ = y[3:]; vv = jnp.zeros(K1).at[0].set(1.0).at[1 + selj].set(x_); r = dj - jnp.einsum("p,plb->lb", off * vv[iu0] * vv[iu1], Pp).ravel()[ixj]
        return chi2(r, Cij @ r, 0.0) - 0.5 * jnp.sum(((x_ - bmu) / bsd) ** 2) + lpr
    lp = jax.jit(logp_y); glp = jax.jit(jax.grad(logp_y)); Hlp = jax.jit(jax.hessian(logp_y))

    def q_of_u(u0):                                    # a start in u -> sampled coordinates
        if COORD == "tanh":
            return np.arctanh(u0)
        if COORD == "u":
            return u0
        th = c0 + u0 * HW; return np.array([np.log(th[0] / th[2]), 0.5 * th[1] + float(lnG_j(th[0], th[2])), th[2]])
    rs = np.random.default_rng(1000 + int(b)); starts = [np.r_[q_of_u(rs.uniform(-0.9, 0.9, 3)), BMU[:nx]] for _ in range(8)]
    fit = lambda y0: minimize(lambda y: -float(lp(y)), y0, jac=lambda y: -np.asarray(glp(y)), method="BFGS", options=dict(gtol=1e-8, maxiter=5000))
    opt = min((fit(y0) for y0 in starts), key=lambda o: o.fun); ym = opt.x; H = -np.asarray(Hlp(ym)); w_ = np.linalg.eigvalsh(H)
    if w_.min() <= 0:
        H = H + (abs(w_.min()) + 1e-6 * w_.max()) * np.eye(len(ym))
    L = np.linalg.cholesky(np.linalg.inv(H)); Lj, ymj = jnp.asarray(L), jnp.asarray(ym)
    logp_w = jax.jit(lambda w: logp_y(ymj + Lj @ w))   # whitened (constant Jacobian dropped)
    u_of = jax.jit(jax.vmap(lambda q: theta_of(q)[0]))
    to_theta = lambda W: c0 + np.asarray(u_of(jnp.asarray((ym + W @ L.T)[..., :3].reshape(-1, 3)))).reshape(W.shape[:-1] + (3,)) * HW
    return dict(logp=logp_w, to_theta=to_theta, th0=th0, ym=ym, L=L, map_lp=-opt.fun, x_map=ym[3:], ndim=len(ym))


def run_sampler(name, S, key):
    """NCH chains, same gradient budget each; returns (samples (NCH, n, d) in w, gradient evaluations per chain, wall seconds)."""
    t0 = time.time(); d = S["ndim"]; logp = S["logp"]; rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 30)))
    w0s = SPREAD * rng.normal(size=(NCH, d)); out = []; ngr = []
    for c in range(NCH):
        key, k1, k2, k3 = jax.random.split(key, 4); w0 = jnp.asarray(w0s[c])
        if name in ("hmc", "nuts"):
            nwarm = 1000
            alg = blackjax.hmc if name == "hmc" else blackjax.nuts; extra = dict(num_integration_steps=12) if name == "hmc" else {}
            ad = blackjax.window_adaptation(alg, logp, is_mass_matrix_diagonal=False, **extra)
            (st, par), info = ad.run(k1, w0, num_steps=nwarm)
            nwg = int(np.sum(info.info.num_integration_steps)) if hasattr(info.info, "num_integration_steps") else nwarm * 12
            kern = alg(logp, **{**par, **extra}).step
            per = 12 if name == "hmc" else None
            nsteps = max(200, (GRAD - nwg) // 12) if name == "hmc" else None
            if name == "nuts":                           # NUTS: run until the budget is used (measure steps per call on a pilot)
                def one(st_, k_):
                    st_, inf_ = kern(k_, st_); return st_, (st_.position, inf_.num_integration_steps)
                st, (pos, nint) = jax.lax.scan(one, st, jax.random.split(k2, 300)); per_ = float(np.mean(nint)); nsteps = max(200, int((GRAD - nwg) / per_)); used0 = int(np.sum(nint))
                st, (pos, nint) = jax.lax.scan(one, st, jax.random.split(k3, nsteps)); out.append(np.asarray(pos)); ngr.append(nwg + used0 + int(np.sum(nint)))
            else:
                def one(st_, k_):
                    st_, _ = kern(k_, st_); return st_, st_.position
                st, pos = jax.lax.scan(one, st, jax.random.split(k2, nsteps)); out.append(np.asarray(pos)); ngr.append(nwg + nsteps * 12)
        elif name == "mclmc":
            integ = blackjax.mcmc.integrators.isokinetic_mclachlan; GPS = 2       # gradient evaluations per McLachlan step
            st = blackjax.mcmc.mclmc.init(position=w0, logdensity_fn=logp, rng_key=k1)
            kernel = lambda imm: blackjax.mcmc.mclmc.build_kernel(logdensity_fn=logp, integrator=integ, inverse_mass_matrix=imm)
            ntot = GRAD // GPS; ntune = int(0.3 * ntot)
            st, par, *_ = blackjax.mclmc_find_L_and_step_size(mclmc_kernel=kernel, num_steps=ntot - ntune, state=st, rng_key=k2, diagonal_preconditioning=False)
            alg = blackjax.mclmc(logp, L=par.L, step_size=par.step_size, integrator=integ)
            def one(st_, k_):
                st_, _ = alg.step(k_, st_); return st_, st_.position
            nsamp = ntot - ntune; st, pos = jax.lax.scan(one, st, jax.random.split(k3, nsamp)); out.append(np.asarray(pos)); ngr.append(GPS * ntot)
    n = min(len(o) for o in out); W = np.array([o[-n:] for o in out]); return W, float(np.mean(ngr)), time.time() - t0


def summarise(S, W, ngr, wall, name):
    TH = S["to_theta"](W); Om = TH[..., 0] / TH[..., 2] ** 2; s8 = s8i(np.c_[TH[..., 0].ravel(), TH[..., 2].ravel()]).reshape(Om.shape) * np.exp(TH[..., 1] / 2)
    X = np.stack([TH[..., 0], TH[..., 1], TH[..., 2], Om, s8], -1)       # (chain, n, 5)
    lpm = np.array([np.mean([float(S["logp"](jnp.asarray(w))) for w in Wc[::max(1, len(Wc) // 50)]]) for Wc in W]); good = lpm > lpm.max() - 15
    Xg = X[good]; ess = np.asarray(blackjax.diagnostics.effective_sample_size(jnp.asarray(Xg[:, :, :3]), 0, 1)); rh = np.asarray(blackjax.diagnostics.potential_scale_reduction(jnp.asarray(Xg[:, :, :3]), 0, 1))
    th0 = S["th0"]; tru = np.r_[th0, th0[0] / th0[2] ** 2, float(s8i([[th0[0], th0[2]]])[0] * np.exp(th0[1] / 2))]; flat = Xg.reshape(-1, 5)
    m, sd = flat.mean(0), flat.std(0)
    return dict(sampler=name, n_stuck=int((~good).sum()), ess=ess.tolist(), ess_per_kgrad=(ess / (ngr * good.sum()) * 1000).tolist(), rhat=rh.tolist(), wall_s=wall,
                grad_per_chain=ngr, mean=m.tolist(), sd=sd.tolist(), pull=((m - tru) / sd).tolist(), truth=tru.tolist(),
                shift_theta=(flat[:, :3].mean(0) - th0).tolist(), cov_theta=np.cov(flat[:, :3].T).tolist(), quantile=[float((flat[:, i] < tru[i]).mean()) for i in range(5)]), Xg


NM = ("omega_m", "lnA", "h", "Omega_m", "sigma_8")
if __name__ == "__main__":
    if not os.path.exists(R + "pkinfer_nmodes.npy"):    # complex modes per shell (k <= 0.3, width 2 k_f), from the 256^3 / 500 Mpc/h grid
        kf = 2 * np.pi / 500.0; k1 = 2 * np.pi * np.fft.fftfreq(256, 500.0 / 256); kz = 2 * np.pi * np.fft.rfftfreq(256, 500.0 / 256)
        km = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2); Wt = np.full(km.shape[-1], 2.0); Wt[0] = 1; Wt[-1] = 1; Wt = np.broadcast_to(Wt, km.shape)
        e = kf * np.arange(0.5, 0.3 / kf + 0.5 + 1e-9, 2); e = e[e <= 0.3 + 1e-12]; np.save(R + "pkinfer_nmodes.npy", np.array([Wt[(km >= a) & (km < c)].sum() / 2 for a, c in zip(e[:-1], e[1:])]))
    mode = sys.argv[1]; boxes = sys.argv[2:] or (["3001", "3005", "3013", "3020", "3031"] if mode == "samplers" else BOXES_ALL)
    b0 = boxes[0]; r_chk = residual(b0)[0]
    if PRIOR == "tight":
        print(f"[check] tight-prior residual vs galpk_prep's (ph{b0}): max |diff| / |r| = {np.abs(r_chk - np.load(R + f'galpk_{T}_k0.3_ph{b0}.npz')['r']).max() / np.abs(r_chk).max():.2e}", flush=True)
    fo = OUT + f"cosmo3_gal_pkinfer_{mode}{TAG}.json"; res = json.load(open(fo)) if os.path.exists(fo) else {}
    samplers = os.environ.get("PI_SAMPLERS", "hmc,nuts,mclmc").split(",") if mode == "samplers" else [os.environ.get("PI_SAMPLER", "mclmc")]
    for b in boxes:
        todo = [nm for nm in samplers if nm not in res.get(b, {})]          # resumable
        if not todo:
            continue
        S = build(b); res.setdefault(b, {})
        for nm in todo:
            W, ngr, wall = run_sampler(nm, S, jax.random.PRNGKey(int(b)))
            rec, Xg = summarise(S, W, ngr, wall, nm); res[b][nm] = rec
            if os.environ.get("PI_SAVE") == "1":           # chains (good chains only): omega_m, lnA, h, Omega_m, sigma_8
                np.savez(R + f"pkinfer_chain_{nm}_{PRIOR}{TAG if TAG.startswith('_94') else ''}_ph{b}.npz", X=Xg.astype(np.float32), truth=np.array(rec["truth"]))
            print(f"ph{b} {nm:5s} | {wall:6.1f}s, {ngr:.0f} grad/chain, stuck {rec['n_stuck']} | ESS/kgrad " + " ".join(f"{v:6.2f}" for v in rec["ess_per_kgrad"]) + " | R-hat " + " ".join(f"{v:.3f}" for v in rec["rhat"])
                  + " | " + " ".join(f"{NM[i]} {rec['mean'][i]:.4f}±{rec['sd'][i]:.4f} ({rec['pull'][i]:+.2f})" for i in (0, 1, 2, 4)), flush=True)
            json.dump(res, open(fo, "w"), indent=1)
        del S; jax.clear_caches()                          # compiled code accumulates per box (XLA CPU "Failed to materialize symbols" after ~4 boxes)
    if mode == "coverage":
        nm = samplers[0]; tb = [b for b in res if b != "3001" and nm in res[b]]
        D = {b: (np.array(res[b][nm]["shift_theta"]), np.array(res[b][nm]["cov_theta"])) for b in tb}

        def cc(bs):
            Sh = np.array([D[x][0] for x in bs]); C1 = np.cov(Sh.T); w, V = np.linalg.eigh(C1 - np.mean([D[x][1] for x in bs], 0)); return Sh.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(bs)
        raw = np.array([D[b][0] / np.sqrt(np.diag(D[b][1])) for b in tb]); cv = []
        for b in tb:
            dl, Ce = cc([x for x in tb if x != b]); cv.append((D[b][0] - dl) / np.sqrt(np.diag(D[b][1] + Ce)))
        cv = np.array(cv); dl, Ce = cc(tb); q = np.array([res[b][nm]["quantile"] for b in tb])
        summ = dict(n=len(tb), raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(), cv_mean=cv.mean(0).tolist(), cv_sd=cv.std(0).tolist(), n_beyond2=int((np.abs(cv) > 2).sum()),
                    width=np.mean([np.sqrt(np.diag(D[b][1])) for b in tb], 0).tolist(), calibrated_width=np.mean([np.sqrt(np.diag(D[b][1] + Ce)) for b in tb], 0).tolist(),
                    quantile_median=np.median(q, 0).tolist(), mean_offset_pct=(100 * np.mean([np.array(res[b][nm]["mean"]) - res[b][nm]["truth"] for b in tb], 0) / np.array(res[tb[0]][nm]["truth"])).tolist())
        res["_summary"] = summ; json.dump(res, open(fo, "w"), indent=1)
        g = lambda v, f: " ".join(format(x, f) for x in v)
        print(f"\n{nm}, prior {PRIOR}: {len(tb)} LOO boxes (omega_m / lnA / h) | raw pulls mean {g(summ['raw_mean'], '+.2f')} sd {g(summ['raw_sd'], '.2f')} | CV-calibrated mean {g(summ['cv_mean'], '+.2f')} "
              f"sd {g(summ['cv_sd'], '.2f')} (|z|>2 {summ['n_beyond2']}/{cv.size}) | width {g(summ['width'], '.4f')} -> calibrated {g(summ['calibrated_width'], '.4f')}")
        print(f"   mean offset % (omega_m lnA h Omega_m sigma_8): {g(summ['mean_offset_pct'], '+.2f')} | truth quantile median {g(summ['quantile_median'], '.2f')}")
