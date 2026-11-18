"""SAMPLING_RESULTS 9.90 (user, 2026-11-06: "Try doing P(k) sampling in terms of linear HEFT components, not emulating full field params at
once. P(K) should be decomposable linearly by the HEFT bias terms").

The galaxy P0 / P2 of the fixed-phase HEFT forward is EXACTLY quadratic in the bias coefficients: P^l(k) = sum_ij v_i v_j P^l_ij(k; theta),
v = (1, x) (channel 0 = the held c_1 = 1 part). Only the component cross multipoles P^l_ij depend on cosmology, so only they are emulated --
per box (its own fixed phases: no sample variance in the emulator), per (i <= j, l, k-bin), as a cubic polynomial in theta over a box of
+-4 sigma of the 9.84 direct P(k) posterior about the truth (39 design forwards from `cosmo3_dm_fixed.py pkdesign`, 8 more held out to
validate). The coefficients x are then SAMPLED jointly with theta by HMC -- exact in x, no Laplace step, no emulation in the bias directions.

Likelihood (9.84's P0 + P2, k <= 0.3): d = P_data - mu, mu / C = mean / scatter of the OTHER train boxes' post-fit residuals at the truth
(galpk_heftthr_*: leave-one-out per box, shrink 0.2, x (1 + 1/n)); x ~ N(mu_x, sd_x) (OM_BM_MU / OM_BM_SD, as the field likelihood); theta flat
inside the design box.

    python cosmo3_gal_pkcomp.py [boxes...]   -> results/cosmo3_gal_pkcomp.json (+ per-box chains in $R/pkcomp_chain_*.npz)
"""
import glob, json, os, re, sys, time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; OUT = "/global/u1/c/cjacobus/LocalPM/results/"; T = "heftthr"; KM = "0.3"
LAM = 0.2; NWALK = int(os.environ.get("PC_NWALK", 16)); NHMC = int(os.environ.get("PC_N", 3000)); LEAP = 12
mu_all = np.array([float(v) for v in os.environ.get("OM_BM_MU", "0.17908,1.24808,0.47837,-0.10194,-2.00395").split(",")])
sd_all = np.array([float(v) for v in os.environ.get("OM_BM_SD", "5,0.2,0.1,0.1,0.5").split(",")]); BMU, BSD = mu_all[1:], sd_all[1:]
DESIGN = os.environ.get("PC_DESIGN", "")              # "" = the 47-point design (+ re-centred _rc where made); "wide" = the 80-point design inside the CAMB table
Zu = np.load(R + "pkcomp_design_u.npz"); NTR0 = int(Zu["ntrain"]); HW0 = Zu["hw"]
Zs = np.load(R + "pkcomp_s8grid.npz"); s8i = RegularGridInterpolator((Zs["om"], Zs["h"]), Zs["G"], method="cubic", bounds_error=False, fill_value=None)   # linear extrapolation past the table edge (h < 0.54: CAMB table edge)
DEG = int(os.environ.get("PC_DEG", 3))


from itertools import combinations_with_replacement as _cwr
MONO = [m for d_ in range(DEG + 1) for m in _cwr(range(3), d_)]      # monomials of total degree <= DEG in the 3 theta coordinates


def feats(u):
    u = np.atleast_2d(u); return np.stack([np.prod(u[:, list(m)], 1) if m else np.ones(len(u)) for m in MONO], 1)


def feats_j(u):
    return jnp.stack([jnp.prod(u[jnp.asarray(m)]) if m else jnp.ones(()) for m in MONO])


resid = {re.search(r"_ph(\d+)\.npz", f).group(1): np.load(f) for f in glob.glob(R + f"galpk_{T}_k{KM}_ph*.npz")}
TRAIN = sorted(b for b in resid if b != "3001")


def cov_excluding(b):
    bs = [x for x in TRAIN if x != b]; Rr = np.array([resid[x]["r"] for x in bs]); n = len(bs)
    S = np.cov(Rr.T); return Rr.mean(0), ((1 - LAM) * S + LAM * np.diag(np.diag(S))) * (1 + 1.0 / n)


def run_box(b):
    t0 = time.time(); fz = R + f"pkcomp_{T}_{T}_k{KM}_ph{b}"; fz = fz + "_wide.npz" if DESIGN == "wide" else (fz + "_rc.npz" if os.path.exists(fz + "_rc.npz") else fz + ".npz")   # re-centred design if made
    Z = np.load(fz); P = Z["P"]; th0 = Z["th0"]; c0 = Z["c0"] if "c0" in Z else th0; Pd = Z["Pd"]; n_, K1 = P.shape[0], P.shape[1]
    HW = Z["hw"] if "hw" in Z else HW0; NTR = int(Z["ntrain"]) if "ntrain" in Z else NTR0
    u = (Z["th"] - c0) / HW; iu = np.triu_indices(K1); Y = P[:, iu[0], iu[1]].reshape(n_, -1)          # (n, pairs * 2 * nb)
    Ftr = feats(u[:NTR]); B = np.linalg.lstsq(Ftr, Y[:NTR], rcond=None)[0]
    mu, C = cov_excluding(b); Ci = np.linalg.inv(C); sdC = np.sqrt(np.diag(C)); d = Pd.ravel() - mu
    xr = resid[b]["x"]; v = np.r_[1.0, xr]
    def full(Yrow):
        M_ = np.zeros((K1, K1) + P.shape[3:]); M_[iu] = Yrow.reshape((len(iu[0]),) + P.shape[3:]); M_[iu[1], iu[0]] = M_[iu]; return M_
    errs = [(np.einsum("i,j,ijlb->lb", v, v, full(feats(u[i])[0] @ B)) - np.einsum("i,j,ijlb->lb", v, v, P[i])).ravel() / sdC for i in range(NTR, n_)]
    errs = np.array(errs); emu_chi2 = np.array([e @ (Ci * np.outer(sdC, sdC)) @ e for e in errs])
    # JAX likelihood in (u, x)
    Bj = jnp.asarray(B); iu0, iu1 = jnp.asarray(iu[0]), jnp.asarray(iu[1]); dj = jnp.asarray(d); Cij = jnp.asarray(Ci); shp = (len(iu[0]),) + P.shape[3:]
    off = jnp.asarray(np.where(iu[0] == iu[1], 1.0, 2.0))
    def model(u_, x_):
        Pp = (feats_j(u_) @ Bj).reshape(shp); vv = jnp.concatenate([jnp.ones(1), x_])
        return jnp.einsum("p,plb->lb", off * vv[iu0] * vv[iu1], Pp).ravel()
    def U(z):
        u_, x_ = z[:3], z[3:]; r = dj - model(u_, x_)
        return 0.5 * r @ Cij @ r + 0.5 * jnp.sum(((x_ - BMU) / BSD) ** 2)
    Uj = jax.jit(U); gU = jax.jit(jax.grad(U)); HU = jax.jit(jax.hessian(U))
    PRIOR_START = os.environ.get("PC_START", "truth") == "prior"      # 9.90 realistic chain: nothing from the truth (start, MAP search)
    rs = np.random.default_rng(1000 + int(b)); starts = [np.r_[rs.uniform(-0.9, 0.9, 3), BMU] for _ in range(8)] if PRIOR_START else [np.r_[(th0 - c0) / HW, xr]]
    fit_ = lambda z0: minimize(lambda z: float(Uj(z)), z0, jac=lambda z: np.asarray(gU(z)), method="L-BFGS-B", bounds=[(-0.98, 0.98)] * 3 + [(None, None)] * len(xr), options=dict(gtol=1e-9, maxiter=5000))
    opt = min((fit_(z0) for z0 in starts), key=lambda o: o.fun)   # MAP inside the design box (best of the starts)
    zm = opt.x; H = np.asarray(HU(zm)); w = np.linalg.eigvalsh(H)
    Minv = np.linalg.inv(H) if np.all(w > 0) else np.diag(1 / np.maximum(np.diag(H), 1e-6)); Lm = np.linalg.cholesky(np.linalg.inv(Minv))   # mass = H
    # HMC, NWALK chains vmapped; hard wall |u| < 1 (flat prior inside the design box)
    def energy(z):
        return jnp.where(jnp.all(jnp.abs(z[:3]) < 1.0), Uj(z), jnp.inf)
    Lmj, Minvj = jnp.asarray(Lm), jnp.asarray(Minv)
    def step(z, key, eps):
        k1, k2 = jax.random.split(key); p = Lmj @ jax.random.normal(k1, (z.size,)); z1 = z; p1 = p - 0.5 * eps * gU(z1)
        def lf(c, _):
            z_, p_ = c; z_ = z_ + eps * Minvj @ p_; p_ = p_ - eps * gU(z_); return (z_, p_), None
        (z1, p1), _ = jax.lax.scan(lf, (z1, p1), None, LEAP - 1); z1 = z1 + eps * Minvj @ p1; p1 = p1 - 0.5 * eps * gU(z1)
        H0 = energy(z) + 0.5 * p @ Minvj @ p; H1 = energy(z1) + 0.5 * p1 @ Minvj @ p1; a = jnp.minimum(1.0, jnp.exp(jnp.nan_to_num(H0 - H1, nan=-jnp.inf)))
        acc = jax.random.uniform(k2) < a; return jnp.where(acc, z1, z), a
    vstep = jax.jit(jax.vmap(step, in_axes=(0, 0, None)))
    key = jax.random.PRNGKey(int(b)); zs = jnp.asarray(zm + (np.linalg.cholesky(np.linalg.inv(H) if np.all(w > 0) else Minv) @ np.random.default_rng(int(b)).normal(size=(zm.size, NWALK))).T * (1.0 if PRIOR_START else 0.5))
    zs = jnp.where(jnp.all(jnp.abs(zs[:, :3]) < 1, 1)[:, None], zs, jnp.asarray(zm)[None])
    # (walkers dispersed over the whole prior box do NOT burn in: the shared step size collapses to the curvature of the far walkers, 9.90;
    #  with PC_START=prior the walkers start from the truth-free multi-start MAP's Laplace spread instead)
    eps = 0.15; chain = []; accs = []
    for it in range(NHMC):
        key, sk = jax.random.split(key); zs, a = vstep(zs, jax.random.split(sk, NWALK), eps); am = float(a.mean())
        if it < NHMC // 4:
            eps *= np.exp(0.05 * (am - 0.8))
        else:
            chain.append(np.asarray(zs)); accs.append(am)
    ch = np.array(chain); flat = ch.reshape(-1, ch.shape[-1]); th = c0 + flat[:, :3] * HW
    Om = th[:, 0] / th[:, 2] ** 2; s8 = s8i(np.c_[th[:, 0], th[:, 2]]) * np.exp(th[:, 1] / 2); s8t = float(s8i([[th0[0], th0[2]]])[0] * np.exp(th0[1] / 2))
    # split-R-hat over walkers for theta
    m_w = ch[:, :, :3].mean(0); v_w = ch[:, :, :3].var(0, ddof=1); n_c = ch.shape[0]; rhat = np.sqrt(((n_c - 1) / n_c * v_w.mean(0) + m_w.var(0, ddof=1)) / v_w.mean(0))
    edge = float((np.abs(flat[:, :3]) > 0.9).any(1).mean())
    Sth = np.cov(th.T); mth = th.mean(0); tr = dict(omega_m=th0[0], lnA=th0[1], h=th0[2], Omega_m=th0[0] / th0[2] ** 2, sigma_8=s8t)
    post = dict(omega_m=th[:, 0], lnA=th[:, 1], h=th[:, 2], Omega_m=Om, sigma_8=s8)
    rec = dict(box=b, design=os.path.basename(fz), center=c0.tolist(), n_samples=int(len(flat)), acc=float(np.mean(accs)), eps=eps, rhat=rhat.tolist(), frac_near_edge=edge,
               emu_err_max_over_sd=float(np.abs(errs).max()), emu_err_rms_over_sd=float(np.sqrt((errs ** 2).mean())), emu_chi2_heldout=emu_chi2.tolist(),
               map_u=zm[:3].tolist(), map_x=zm[3:].tolist(), x_mean=flat[:, 3:].mean(0).tolist(), x_sd=flat[:, 3:].std(0).tolist(), x_truthfit=xr.tolist(),
               chi2_map=float(2 * opt.fun - np.sum(((zm[3:] - BMU) / BSD) ** 2)), ndata=int(d.size),
               mean={k: float(v_.mean()) for k, v_ in post.items()}, sd={k: float(v_.std()) for k, v_ in post.items()},
               pull={k: float((v_.mean() - tr[k]) / v_.std()) for k, v_ in post.items()}, quantile={k: float((v_ < tr[k]).mean()) for k, v_ in post.items()}, truth={k: float(v_) for k, v_ in tr.items()},
               cov_theta=Sth.tolist(), shift_theta=(mth - th0).tolist(), time_s=time.time() - t0)
    np.savez(R + f"pkcomp_chain_{T}_ph{b}.npz", z=ch, th0=th0, c0=c0, HW=HW)
    print(f"ph{b}: emu held-out |err|/sd max {rec['emu_err_max_over_sd']:.3f} rms {rec['emu_err_rms_over_sd']:.3f} | acc {rec['acc']:.2f} R-hat {max(rhat):.3f} edge {edge:.3f} | "
          + " ".join(f"{k} {rec['mean'][k]:.4f}+-{rec['sd'][k]:.4f} ({rec['pull'][k]:+.2f})" for k in post) + f" | chi2 {rec['chi2_map']:.1f}/{d.size}  ({rec['time_s']:.0f}s)", flush=True)
    return rec


def calib_cov(D, bs):
    S = np.array([D[b][0] for b in bs]); dl = S.mean(0); C1 = np.cov(S.T); Hi = np.mean([D[b][1] for b in bs], 0)
    w, V = np.linalg.eigh(C1 - Hi); return dl, (V * np.maximum(w, 0)) @ V.T + C1 / len(bs)


if __name__ == "__main__":
    boxes = [] if sys.argv[1:] == ["summary"] else sys.argv[1:] or sorted({re.search(r"_ph(\d+)", f).group(1) for f in glob.glob(R + f"pkcomp_{T}_{T}_k{KM}_ph*.npz")})
    fo = OUT + f"cosmo3_gal_pkcomp{os.environ.get('PC_TAG', '')}.json"; recs = json.load(open(fo)) if os.path.exists(fo) else {}
    for b in boxes:
        recs[b] = run_box(b); json.dump(recs, open(fo, "w"), indent=1)
    tb = sorted(b for b in recs if b != "3001" and not b.startswith("_"))
    if len(tb) >= 6:
        D = {b: (np.array(recs[b]["shift_theta"]), np.array(recs[b]["cov_theta"])) for b in tb}
        raw = np.array([D[b][0] / np.sqrt(np.diag(D[b][1])) for b in tb]); cv = []
        for b in tb:
            dl, Ce = calib_cov(D, [x for x in tb if x != b]); cv.append((D[b][0] - dl) / np.sqrt(np.diag(D[b][1] + Ce)))
        cv = np.array(cv); dl, Ce = calib_cov(D, tb); wl = np.mean([np.sqrt(np.diag(D[b][1])) for b in tb], 0); wc = np.mean([np.sqrt(np.diag(D[b][1] + Ce)) for b in tb], 0)
        g3 = lambda v, f=".4f": " ".join(format(x, f) for x in v)
        print(f"\n{len(tb)} train boxes (each with its own leave-one-out covariance), omega_m / lnA / h: raw pulls mean {g3(raw.mean(0), '+.2f')} sd {g3(raw.std(0), '.2f')} | "
              f"CV-calibrated mean {g3(cv.mean(0), '+.2f')} sd {g3(cv.std(0), '.2f')} (|z|>2 {int((np.abs(cv) > 2).sum())}/{cv.size}) | posterior width {g3(wl)} -> calibrated {g3(wc)} | sqrt C_extra {g3(np.sqrt(np.diag(Ce)))}")
        for k in ("Omega_m", "sigma_8"):
            p = np.array([recs[b]["pull"][k] for b in tb]); print(f"   {k}: raw pulls mean {p.mean():+.2f} sd {p.std():.2f}; mean width {np.mean([recs[b]['sd'][k] for b in tb]):.4f}")
        for k in ("omega_m", "lnA", "h", "Omega_m", "sigma_8"):
            q = np.array([recs[b]["quantile"][k] for b in tb]); print(f"   {k}: truth quantile in the posterior: mean {q.mean():.2f} (0.5), sd {q.std():.2f} (0.29), outside 2.5-97.5% {int(((q < 0.025) | (q > 0.975)).sum())}/{len(q)}; median {np.median(q):.2f}")
        recs["_summary"] = dict(n=len(tb), raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(), cv_mean=cv.mean(0).tolist(), cv_sd=cv.std(0).tolist(),
                                n_beyond2=int((np.abs(cv) > 2).sum()), width=wl.tolist(), calibrated_width=wc.tolist(), sqrt_Cextra=np.sqrt(np.diag(Ce)).tolist(), delta=dl.tolist())
        json.dump(recs, open(fo, "w"), indent=1)
