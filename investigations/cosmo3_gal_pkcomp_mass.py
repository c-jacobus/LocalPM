"""SAMPLING_RESULTS 9.92 (user, 2026-11-07: "Attempt the lighter mass on P(k) here to see if it impacts the convergence time or posterior
distribution. If successful we will port over").

The free-phase chain's theta mass is the curvature of U in theta at FIXED phases -- far narrower than the phase-marginal width, so the
steps are tiny and a lighter theta mass mixes 8-19x faster (9.91). The cheap analogue on the 9.90 P(k) sampler: the nuisances are the 4 HEFT
coefficients x instead of the phases, and the analogue mass is BLOCK-DIAGONAL CONDITIONAL: theta block = d2U/dtheta2 at fixed x, x block =
d2U/dx2 at fixed theta (both at the MAP), i.e. blind to the theta-x correlation exactly as the free-phase theta mass is blind to theta-phase
correlation. The theta block is scaled by TMS in {1, 0.3, 0.1, 0.03, 0.01}; reference = the full joint Hessian mass (9.90's production
choice), long chains. Per arm, same HMC as 9.90 (32 walkers, 12 leapfrog steps, step size dual-averaged to acceptance 0.8 over the first 25%,
hard wall at the prior box), walkers started from the truth-free MAP's Laplace spread x 3 (a burn-in test):
  * convergence: first iteration (in gradient evaluations) after which split R-hat over walkers < 1.01 for all theta, on a growing window;
  * efficiency: ESS per 1000 gradient evaluations (batch means over the pooled post-burn-in chain);
  * posterior: means / sds of omega_m, ln A_s, h vs the reference, in reference-sd units.
    PC_DESIGN=wide PC_DEG=4 python cosmo3_gal_pkcomp_mass.py [boxes]   -> results/cosmo3_gal_pkcomp_mass.json, figures/cosmo3_gal_pkcomp_mass.{png,pdf}"""
import json, os, sys, time
import numpy as np
os.environ.setdefault("PC_DESIGN", "wide"); os.environ.setdefault("PC_DEG", "4"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
import cosmo3_gal_pkcomp as PC                        # noqa: E402  (module only: feats, cov_excluding, resid, priors, paths)
import jax, jax.numpy as jnp                          # noqa: E402
from scipy.optimize import minimize                   # noqa: E402
NW, LEAP, NIT = 32, 12, int(os.environ.get("PM_N", 4000)); ARMS = [("full", None), ("cond 1", 1.0), ("cond 0.3", 0.3), ("cond 0.1", 0.1), ("cond 0.03", 0.03), ("cond 0.01", 0.01), ("marginal", "schur")]


def build(b):
    fz = PC.R + f"pkcomp_{PC.T}_{PC.T}_k{PC.KM}_ph{b}_wide.npz"; Z = np.load(fz); P = Z["P"]; th0 = Z["th0"]; c0 = Z["c0"]; HW = Z["hw"]; NTR = int(Z["ntrain"])
    K1 = P.shape[1]; u = (Z["th"] - c0) / HW; iu = np.triu_indices(K1); Y = P[:, iu[0], iu[1]].reshape(len(P), -1)
    B = np.linalg.lstsq(PC.feats(u[:NTR]), Y[:NTR], rcond=None)[0]; mu, C = PC.cov_excluding(b); d = Z["Pd"].ravel() - mu
    Bj, dj, Cij = jnp.asarray(B), jnp.asarray(d), jnp.asarray(np.linalg.inv(C)); iu0, iu1 = jnp.asarray(iu[0]), jnp.asarray(iu[1]); shp = (len(iu[0]),) + P.shape[3:]
    off = jnp.asarray(np.where(iu[0] == iu[1], 1.0, 2.0)); xr = PC.resid[b]["x"]

    def U(z):
        Pp = (PC.feats_j(z[:3]) @ Bj).reshape(shp); vv = jnp.concatenate([jnp.ones(1), z[3:]]); r = dj - jnp.einsum("p,plb->lb", off * vv[iu0] * vv[iu1], Pp).ravel()
        return 0.5 * r @ Cij @ r + 0.5 * jnp.sum(((z[3:] - PC.BMU) / PC.BSD) ** 2)
    Uj, gU, HU = jax.jit(U), jax.jit(jax.grad(U)), jax.jit(jax.hessian(U))
    rs = np.random.default_rng(1000 + int(b)); starts = [np.r_[rs.uniform(-0.9, 0.9, 3), PC.BMU] for _ in range(8)]
    fit = lambda z0: minimize(lambda z: float(Uj(z)), z0, jac=lambda z: np.asarray(gU(z)), method="L-BFGS-B", bounds=[(-0.98, 0.98)] * 3 + [(None, None)] * len(xr), options=dict(gtol=1e-9, maxiter=5000))
    zm = min((fit(z0) for z0 in starts), key=lambda o: o.fun).x                     # truth-free MAP (9.90 PC_START=prior)
    return Uj, gU, np.asarray(HU(zm)), zm, c0, HW, th0


def hmc(Uj, gU, Mass, z_init, seed):
    Minv = jnp.asarray(np.linalg.inv(Mass)); Lm = jnp.asarray(np.linalg.cholesky(Mass))
    energy = lambda z: jnp.where(jnp.all(jnp.abs(z[:3]) < 1.0), Uj(z), jnp.inf)

    def step(z, key, eps):
        k1, k2 = jax.random.split(key); p = Lm @ jax.random.normal(k1, (z.size,)); p1 = p - 0.5 * eps * gU(z)
        def lf(c, _):
            z_, p_ = c; z_ = z_ + eps * Minv @ p_; return (z_, p_ - eps * gU(z_)), None
        (z1, p1), _ = jax.lax.scan(lf, (z, p1), None, LEAP - 1); z1 = z1 + eps * Minv @ p1; p1 = p1 - 0.5 * eps * gU(z1)
        a = jnp.minimum(1.0, jnp.exp(jnp.nan_to_num(energy(z) + 0.5 * p @ Minv @ p - energy(z1) - 0.5 * p1 @ Minv @ p1, nan=-jnp.inf)))
        return jnp.where(jax.random.uniform(k2) < a, z1, z), a
    vstep = jax.jit(jax.vmap(step, in_axes=(0, 0, None))); key = jax.random.PRNGKey(seed); zs = jnp.asarray(z_init); eps = 0.15
    da = dict(mu=np.log(10 * eps), H=0.0, le=np.log(eps)); out = np.zeros((NIT,) + z_init.shape); acc = np.zeros(NIT); nad = NIT // 4
    for it in range(NIT):
        key, sk = jax.random.split(key); zs, a = vstep(zs, jax.random.split(sk, NW), eps); am = float(a.mean()); out[it] = np.asarray(zs); acc[it] = am
        if it < nad:                                                   # dual averaging to 0.8, then frozen
            t = it + 1; da["H"] = (1 - 1 / (t + 10)) * da["H"] + (0.8 - am) / (t + 10); le = da["mu"] - np.sqrt(t) / 0.05 * da["H"]
            da["le"] = t ** -0.75 * le + (1 - t ** -0.75) * da["le"]; eps = float(np.exp(le))
        elif it == nad:
            eps = float(np.exp(da["le"]))
    return out, acc, eps


def rhat(ch):                                                          # split R-hat per coordinate, ch (n, walkers, d)
    n = len(ch) // 2; c = np.concatenate([ch[:n], ch[n:2 * n]], 1); m = c.mean(0); v = c.var(0, ddof=1)
    W = v.mean(0); Bv = n * m.var(0, ddof=1); return np.sqrt(((n - 1) / n * W + Bv / n) / W)


def tau_int(x, c=5.0):                                                 # integrated autocorrelation time per walker (FFT, Sokal window), mean over walkers
    taus = []
    for w in range(x.shape[1]):
        y = x[:, w] - x[:, w].mean(); n = len(y); f = np.fft.rfft(y, 2 * n); ac = np.fft.irfft(f * f.conj())[:n]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]; ts = 2 * np.cumsum(ac) - 1; m = np.arange(n) < c * ts; win = np.argmin(m) if not m.all() else n - 1; taus.append(ts[win])
    return float(np.mean(taus)) if taus else np.nan


if __name__ == "__main__":
    boxes = sys.argv[1:] or ["3001", "3005", "3013", "3031", "3020"]; res = {}
    for b in boxes:
        t0 = time.time(); Uj, gU, H, zm, c0, HW, th0 = build(b); rng = np.random.default_rng(int(b))
        Hc = np.zeros_like(H); Hc[:3, :3] = H[:3, :3]; Hc[3:, 3:] = H[3:, 3:]                  # conditional blocks
        Lf = np.linalg.cholesky(np.linalg.inv(H)); z_init = []
        while len(z_init) < NW:                                        # starts at 3x the Laplace spread, REDRAWN until inside the box (a clipped start
            zz = zm + 3.0 * Lf @ rng.normal(size=len(zm))              # sits on the hard wall, where every trajectory is rejected: frozen walkers)
            if np.all(np.abs(zz[:3]) < 0.9):
                z_init.append(zz)
        z_init = np.array(z_init); res[b] = {}
        cond = np.linalg.eigvalsh(H[:3, :3]) / np.linalg.eigvalsh(np.linalg.inv(np.linalg.inv(H)[:3, :3]))
        print(f"ph{b}: conditional / marginal theta curvature eigenvalue ratios {np.round(np.sort(cond), 1)}", flush=True)
        for name, tms in ARMS:
            if tms is None:
                M_ = H
            elif tms == "schur":                                       # theta block = MARGINAL curvature (inverse of the theta block of H^-1); for a
                M_ = Hc.copy(); M_[:3, :3] = np.linalg.inv(np.linalg.inv(H)[:3, :3])   # free-phase chain: the inverse of the chain's own theta covariance
            else:
                M_ = Hc.copy(); M_[:3, :3] *= tms
            ch, acc, eps = hmc(Uj, gU, M_, z_init, int(b) + 7); th = c0 + ch[:, :, :3] * HW
            q = ch[-NIT // 4::10]; Uw = np.array([[float(Uj(q[t, w])) for w in range(NW)] for t in range(len(q))]).mean(0)
            good = Uw - Uw.min() < 15.0                                # walkers stuck in a secondary basin (mean U > 15 above the best walker) are excluded and counted
            th = th[:, good]; conv = None
            for n in range(50, NIT + 1, 25):
                if np.all(rhat(th[n // 2:n]) < 1.01):
                    conv = n; break
            burn = max(NIT // 4, (conv or NIT) // 2); post = th[burn:]
            taus = [tau_int(post[:, :, i]) for i in range(3)]; e = [post.shape[0] * post.shape[1] / t for t in taus]; ngrad = (NIT - burn) * post.shape[1] * LEAP
            res[b][name] = dict(tms=tms, n_stuck=int((~good).sum()), tau=taus, eps=eps, acc=float(acc[NIT // 4:].mean()), conv_iter=conv, conv_grad_per_walker=(conv * LEAP if conv else None),
                                rhat_final=rhat(post).tolist(), ess=e, ess_per_1000_grad=[v / ngrad * 1000 if v == v else None for v in e],
                                mean=post.reshape(-1, 3).mean(0).tolist(), sd=post.reshape(-1, 3).std(0).tolist(), truth=th0.tolist())
            r = res[b][name]; print(f"  {name:10s} eps {eps:.4f} acc {r['acc']:.2f} stuck {r['n_stuck']:2d} | tau " + " ".join(f"{v:5.1f}" for v in taus) + " | R-hat<1.01 at iter " + str(conv) + " | ESS/1000 grad " + " ".join(f"{v:.2f}" if v else "-" for v in r["ess_per_1000_grad"])
                                     + " | mean " + " ".join(f"{v:.4f}" for v in r["mean"]) + " sd " + " ".join(f"{v:.4f}" for v in r["sd"]), flush=True)
        ref = res[b]["full"]
        for name in res[b]:
            res[b][name]["mean_shift_in_ref_sd"] = ((np.array(res[b][name]["mean"]) - ref["mean"]) / np.array(ref["sd"])).tolist()
            res[b][name]["sd_ratio"] = (np.array(res[b][name]["sd"]) / np.array(ref["sd"])).tolist()
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(PC.OUT + "cosmo3_gal_pkcomp_mass.json", "w"), indent=1)
