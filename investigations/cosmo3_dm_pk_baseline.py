"""P(k)-ONLY baseline for the DM-only joint-HMC self-mocks (SAMPLING_RESULTS 9.160; user 2026-11-17: "queue the P(k)-only baseline on the same mocks").

    environment = the chains' (cosmo3_jh128_env.sh, then the run's XENV, e.g. cosmo3_jh_dm_mf2w_L2_env.sh); SB_N=0 SB_RUN=gate_alpha
    python cosmo3_dm_pk_baseline.py design K NW     # GPU: emulator design, worker K of NW
    python cosmo3_dm_pk_baseline.py cov K NW        # GPU: covariance simulations at the fiducial, worker K of NW
    python cosmo3_dm_pk_baseline.py data            # GPU: the mocks' band powers (the chains' own mocks: cosmo3_muse.sim_at's random stream)
    python cosmo3_dm_pk_baseline.py fit             # CPU: emulator, checks, Metropolis posterior per mock -> results/cosmo3_dm_pk_baseline_<PKB_TAG>.json

SAME DATA as the field-level chains: the pyramid likelihood at level l is the exact likelihood of the coarse data y = A_l d (omega_hmc_open.gpyr_A; 32^3
cells of 15.6 Mpc/h at l = 2), so the summary is the band power of y over ALL its modes (bins of 2 k_f from k_f to the corner of the coarse grid's
Fourier cube) -- nothing the field likelihood does not also see, and every scale it sees.
Likelihood: Gaussian in the band powers, mean mu(theta) = <P[A signal]>(theta) + <P[A noise]>, covariance from PKB_NC random-phase simulations at the fiducial
scaled with the mean, C(theta) = D C_fid D, D = diag(mu(theta) / mu_fid), with its log-determinant and the Hartlap factor. mu(theta): a polynomial in
(omega_m, ln A, h) of ln <P[A signal]> per bin over the chains' flat prior box, from a Sobol design; each design point = PKB_NP FIXED-AMPLITUDE PAIRED
realisations (|s_k| at its rms, phases +-: the sample variance of the mean cancels to leading order), the same phases at every theta. Checked on held-out
points (error / the bin's sigma) and against the random-phase mean at the fiducial. Flat prior in the chains' box. No phases are known anywhere.
"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
MODE = sys.argv[1]; ARGS = sys.argv[2:]; sys.argv = [sys.argv[0], "none"]; TAG = os.environ.get("PKB_TAG", "mf2"); ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs") / f"cosmo3_dm_pk_baseline_{TAG}"; OUT.mkdir(exist_ok=True); t0 = time.time()
TH_T = onp.array([0.14302696453119998, 3.0366466285505247, 0.6736]); LO, HI = onp.array([0.115, 2.6, 0.56]), onp.array([0.175, 3.5, 0.80])
ND, NV, NP, NC = [int(os.environ.get(k, d)) for k, d in (("PKB_ND", 384), ("PKB_NV", 48), ("PKB_NP", 8), ("PKB_NC", 512))]
SEEDS = [int(v) for v in os.environ.get("PKB_SEEDS", "1000,1001,1002,1003,1004,1005,1006,1007,1008").split(",")]
from scipy.stats import qmc                            # noqa: E402
TH_D = onp.vstack([TH_T, LO + (HI - LO) * qmc.Sobol(3, seed=1).random(ND), LO + (HI - LO) * qmc.Sobol(3, seed=2).random(NV)])


def save(path, **kw):
    tmp = str(path) + ".tmp.npz"; onp.savez(tmp, **kw); os.replace(tmp, path)


if MODE != "fit":
    import jax, jax.numpy as jnp                       # noqa: E402
    import cosmo3_sbi_score as S                       # noqa: E402
    M = S.M; T3 = S.T3; L = int(os.environ["OM_LIK_GPYR"]); n = M.RES; nc = n >> L; BOX = M.BOX; kf = 2 * onp.pi / BOX; assert os.environ.get("MU_DM") == "1" and L > 0
    k1 = 2 * onp.pi * onp.fft.fftfreq(nc, BOX / nc); k3 = 2 * onp.pi * onp.fft.rfftfreq(nc, BOX / nc); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; nb = int(onp.ceil((KM.max() / kf - 1) / 2)); IB = onp.floor((KM / kf - 1) / 2).astype(int); ok = (IB >= 0) & (IB < nb); IBj = jnp.asarray(onp.where(ok, IB, nb))
    NM = onp.bincount(IB[ok], W[ok], nb); KC = onp.bincount(IB[ok], (W * KM)[ok], nb) / NM; Wj = jnp.asarray(W * ok); nrm = BOX ** 3 / nc ** 6; SIGN = 1.0 / onp.sqrt(M.N_BAR * M.DX ** 3)

    def bp(y):
        Y = jnp.fft.rfftn(y); return jnp.zeros(nb + 1).at[IBj].add(Wj * (Y.real ** 2 + Y.imag ** 2))[:nb] / jnp.asarray(NM) * nrm

    def signal(s, th):
        Sv, vf, tb = T3.pack(th); G = S.GCH(s, Sv, vf * 0.0, dict(tb, vir_alpha=0.0)); _Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); return -dd

    f_sig = jax.jit(lambda s, th: bp(M.gpyr_A(signal(s, th), L))); f_all = jax.jit(lambda s, th, nz: bp(M.gpyr_A(signal(s, th) + nz, L))); f_nz = jax.jit(lambda nz: bp(M.gpyr_A(nz, L)))
    f_abs = jax.jit(lambda s, th: signal(s, th))

    def fixed(seed):                                   # fixed-amplitude whitened field: |s_k| at its rms, the phases of a white draw
        sk = onp.fft.rfftn(onp.random.default_rng(seed).standard_normal(M.SHAPE)); a = onp.abs(sk); return onp.fft.irfftn(sk / onp.where(a > 0, a, 1.0) * n ** 1.5, s=M.SHAPE, axes=(0, 1, 2))

    _K2 = float(os.environ.get("OM_NOISE_K2", 0.0))     # 9.175: the recalibrated noise N(k) = (1 + c L(k)) / n of the K2 chains (L = the 7-point Laplacian symbol, fine cells)
    _kf1 = 2 * onp.pi * onp.fft.fftfreq(n, M.DX); _kf3 = 2 * onp.pi * onp.fft.rfftfreq(n, M.DX)
    _LF = 6 - 2 * onp.cos(_kf1 * M.DX)[:, None, None] - 2 * onp.cos(_kf1 * M.DX)[None, :, None] - 2 * onp.cos(_kf3 * M.DX)[None, None, :]
    colour = (lambda x: onp.fft.irfftn(onp.fft.rfftn(x) * onp.sqrt(1.0 + _K2 * _LF), s=M.SHAPE)) if _K2 else (lambda x: x)   # same operation as cosmo3_muse.sim_at
    print(f"[pkb:{TAG}] {MODE}: RES {n}, box {BOX}, MF {os.environ.get('OM_MF', 1)}, level {L} ({nc}^3 cells of {BOX / nc:.2f} Mpc/h), {nb} bins k {KC[0]:.4f} .. {KC[-1]:.4f} "
          f"(modes {int(NM.min())} .. {int(NM.max())}), N_BAR {M.N_BAR}, noise sd per fine cell {SIGN:.4f}, K2 {_K2}", flush=True)

if MODE == "design":
    K, NW = int(ARGS[0]), int(ARGS[1]); f = OUT / f"design_w{K}.npz"; idx = [i for i in range(len(TH_D)) if i % NW == K]; done = {}
    if f.exists():
        z = onp.load(f); done = {int(i): (b, s8) for i, b, s8 in zip(z["i"], z["bp"], z["s8"])}
    SF = [jnp.asarray(fixed(7000 + j)) for j in range(NP)]
    for c, i in enumerate(idx):
        if i in done:
            continue
        th = jnp.asarray(TH_D[i]); b = onp.mean([onp.asarray(f_sig(sg * s, th)) for s in SF for sg in (1.0, -1.0)], 0); done[i] = (b, float(T3.jit_s8(th)))
        if c % 10 == 0 or c == len(idx) - 1:
            ks = sorted(done); save(f, i=onp.array(ks), bp=onp.array([done[k][0] for k in ks]), s8=onp.array([done[k][1] for k in ks]), kc=KC, nm=NM)
            print(f"[pkb:{TAG}] design worker {K}: {len(done)} / {len(idx)} points  ({time.time() - t0:.0f}s)", flush=True)
elif MODE == "cov":
    K, NW = int(ARGS[0]), int(ARGS[1]); th = jnp.asarray(TH_T); out = []; nzp = []
    for i in range(K, NC, NW):
        rng = onp.random.default_rng(50000 + i); s = jnp.asarray(rng.standard_normal(M.SHAPE)); nz = jnp.asarray(colour(rng.standard_normal(M.SHAPE) * SIGN)); out.append(onp.asarray(f_all(s, th, nz))); nzp.append(onp.asarray(f_nz(nz)))
    save(OUT / f"cov_w{K}.npz", bp=onp.array(out), nz=onp.array(nzp)); print(f"[pkb:{TAG}] cov worker {K}: {len(out)} simulations  ({time.time() - t0:.0f}s)", flush=True)
elif MODE == "ext":
    # 9.162: the band powers of EXTERNAL data on this grid (PKB_EXT = npz with `d`, e.g. the Abacus matter field the chains use) -> data_<PKB_EXT_NAME>.npz;
    # fitted with `fit` under PKB_DATA=data_<name>.npz PKB_SUF=_<name>. The model mean keeps its white-noise term: N_BAR is the forward's residual
    # against this very data at the true phases, which the data carries in place of the mock's noise.
    dx = onp.load(os.environ["PKB_EXT"])["d"].astype(onp.float64); nm = os.environ.get("PKB_EXT_NAME", "ext"); b = onp.asarray(f_nz(jnp.asarray(dx)))
    save(OUT / f"data_{nm}.npz", seeds=onp.array([int(os.environ.get("PKB_EXT_ID", 3001))]), bp=b[None]); print(f"[pkb:{TAG}] external data {os.environ['PKB_EXT']}: mean {dx.mean():.4f} sigma {dx.std():.4f}; band powers {onp.round(b, 1)}", flush=True)
elif MODE == "data":
    th = jnp.asarray(TH_T); out = []
    for sd in SEEDS:                                    # cosmo3_muse.sim_at's stream: phases, len(BMU) = 4 unused normals, noise
        rng = onp.random.default_rng(sd); s = jnp.asarray(rng.standard_normal(M.SHAPE)); _ = rng.standard_normal(4); nz = colour(rng.standard_normal(M.SHAPE) * SIGN); out.append(onp.asarray(f_all(s, th, jnp.asarray(nz))))
        if sd == SEEDS[0]:                              # ABSOLUTE checks of the mock (CLAUDE.md READ FIRST): the evolved matter field and the data
            g = onp.asarray(f_abs(s, th), float); d = g + nz; sk = lambda x: float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
            print(f"[pkb:{TAG}] absolute check, seed {sd} at the truth (sigma_8 {float(T3.jit_s8(th)):.4f}): matter delta at dx {M.DX:.2f}: sigma {g.std():.4f}, skewness {sk(g):+.2f}, "
                  f"max {g.max():+.1f}, min {g.min():+.2f}, fraction > 10: {float((g > 10).mean()):.2e}; data sigma {d.std():.4f}", flush=True)
    save(OUT / "data.npz", seeds=onp.array(SEEDS), bp=onp.array(out)); print(f"[pkb:{TAG}] data: {len(SEEDS)} mocks  ({time.time() - t0:.0f}s)", flush=True)
elif MODE == "fit":
    import glob, itertools
    Z = [onp.load(f) for f in sorted(glob.glob(str(OUT / "design_w*.npz")))]; ii = onp.concatenate([z["i"] for z in Z]); o = onp.argsort(ii); ii = ii[o]; BD = onp.concatenate([z["bp"] for z in Z])[o]; S8 = onp.concatenate([z["s8"] for z in Z])[o]
    KC, NMD = Z[0]["kc"], Z[0]["nm"]; CZ = [onp.load(f) for f in sorted(glob.glob(str(OUT / "cov_w*.npz")))]; BC = onp.concatenate([z["bp"] for z in CZ]); PN = onp.concatenate([z["nz"] for z in CZ]).mean(0)
    GB = NMD >= 30                                       # bins with fewer than 30 modes (the corner of the coarse Fourier cube) are dropped: not Gaussian
    BD, BC, PN, KC = BD[:, GB], BC[:, GB], PN[GB], KC[GB]; nb = BD.shape[1]; ncov = len(BC)
    assert len(ii) == len(TH_D), f"design incomplete: {len(ii)} of {len(TH_D)}"; TH = TH_D[ii]; C0 = onp.cov(BC.T); MU0 = BC.mean(0); SG = onp.sqrt(onp.diag(C0)); hart = (ncov - nb - 2) / (ncov - 1)
    u = lambda th: 2 * (onp.atleast_2d(th) - LO) / (HI - LO) - 1

    def feats(th, deg):
        x = u(th); return onp.stack([onp.prod([x[:, a] ** e[a] for a in range(3)], 0) for e in itertools.product(range(deg + 1), repeat=3) if sum(e) <= deg], 1)
    tr = onp.arange(len(TH)) <= ND; va = ~tr; best = None
    for deg in (3, 4, 5, 6):
        cf = onp.linalg.lstsq(feats(TH[tr], deg), onp.log(BD[tr]), rcond=None)[0]; e_ = (onp.exp(feats(TH[va], deg) @ cf) - BD[va]) / SG; et = (onp.exp(feats(TH[tr], deg) @ cf) - BD[tr]) / SG
        print(f"[pkb:{TAG}] emulator degree {deg} ({cf.shape[0]} terms, {int(tr.sum())} training points): held-out error / sigma_bin rms {onp.sqrt((e_ ** 2).mean()):.3f}, worst bin rms {onp.sqrt((e_ ** 2).mean(0)).max():.3f}, "
              f"max {onp.abs(e_).max():.3f}; training rms {onp.sqrt((et ** 2).mean()):.3f}")
        sc = float(onp.sqrt((e_ ** 2).mean(0)).max())
        if best is None or sc < best[0]:
            best = (sc, deg, cf)
    _sc, DEG, CF = best; C8 = onp.linalg.lstsq(feats(TH, 4), onp.log(S8), rcond=None)[0]; s8f = lambda th: onp.exp(feats(th, 4) @ C8); mu_raw = lambda th: onp.exp(feats(th, DEG) @ CF) + PN
    # 9.160 b: the design's 2 NP common phases leave the SAME sample noise in the emulator mean at every theta (measured: up to 0.45 of one mock's sigma at
    # k ~ 0.2, where fixed amplitudes no longer cancel the variance). PKB_RECAL=1 (default): rescale the signal part per bin so that the mean at the fiducial
    # is the random-phase mean of the NC covariance simulations (error sigma / sqrt(NC)).
    RC = (MU0 - PN) / (mu_raw(TH_T)[0] - PN) if os.environ.get("PKB_RECAL", "1") == "1" else onp.ones(nb); print(f"[pkb:{TAG}] recalibration of the emulator mean at the fiducial, per bin: {onp.round(RC, 4)}")
    mu = lambda th: onp.exp(feats(th, DEG) @ CF) * RC + PN
    MUF = mu(TH_T)[0]; dz = (MU0 - mu_raw(TH_T)[0]) / (SG / onp.sqrt(ncov)); CI = onp.linalg.inv(C0)
    if os.environ.get("PKB_EXPORT") == "1":             # 9.175: the emulator of the coarse EVOLVED band power, ln P_b(theta) = feats(theta, DEG) @ CF (signal only), for the
        save(OUT / "emulator.npz", CF=CF, DEG=DEG, KC=KC, LO=LO, HI=HI); print(f"[pkb:{TAG}] emulator exported: degree {DEG}, {nb} bins k {KC[0]:.4f} .. {KC[-1]:.4f}"); sys.exit(0)   # sampler's calibrated cosmology move (cosmo3_muse.py MU_J_TMOVE_MAP=v5)
    print(f"[pkb:{TAG}] degree {DEG} chosen; sigma_8 emulator max error {onp.abs(s8f(TH) / S8 - 1).max():.1e}; {nb} bins, {ncov} covariance simulations (Hartlap {hart:.3f}); noise share of the band power, first / last bin: "
          f"{PN[0] / MUF[0]:.3f} / {PN[-1] / MUF[-1]:.3f}\n[pkb:{TAG}] CHECK fixed-paired emulator mean vs the random-phase mean at the fiducial, (random - emulator) / (sigma / sqrt(N)) per bin: {onp.round(dz, 1)}"
          f"  (before the recalibration); as a fraction of one mock's sigma: max {onp.abs((MU0 - mu_raw(TH_T)[0]) / SG).max():.3f}")

    def lnp(th, d):
        th = onp.atleast_2d(th); inb = onp.all((th > LO) & (th < HI), 1); m = mu(onp.clip(th, LO, HI)); r = (d - m) * (MUF / m); return onp.where(inb, -0.5 * hart * onp.einsum("ni,ij,nj->n", r, CI, r) - onp.log(m / MUF).sum(1), -onp.inf)
    if os.environ.get("PKB_FISHER") == "1":             # 9.165: the Fisher matrix of THIS likelihood at the truth = the mean over the covariance simulations (as data) of the
        hs = 2e-3 * (HI - LO); ee = onp.eye(3) * hs    # Hessian of -ln p (central differences), and its Gaussian covariance in (Omega_m, sigma_8, h). No prior box. -> results json
        def hess(d):
            H = onp.zeros((3, 3))
            for i_ in range(3):
                for j_ in range(i_, 3):
                    pts = onp.array([TH_T + ee[i_] + ee[j_], TH_T + ee[i_] - ee[j_], TH_T - ee[i_] + ee[j_], TH_T - ee[i_] - ee[j_]]); v = lnp(pts, d); H[i_, j_] = H[j_, i_] = -(v[0] - v[1] - v[2] + v[3]) / (4 * hs[i_] * hs[j_])
            return H
        F = onp.mean([hess(d_) for d_ in BC], 0); dmu = onp.array([(mu(TH_T + ee[i_])[0] - mu(TH_T - ee[i_])[0]) / (2 * hs[i_]) for i_ in range(3)]); Fm = hart * dmu @ CI @ dmu.T
        q_ = lambda th: onp.array([th[0] / th[2] ** 2, s8f(th)[0], th[2]]); Jq = onp.array([(q_(TH_T + ee[i_]) - q_(TH_T - ee[i_])) / (2 * hs[i_]) for i_ in range(3)]).T; Cq = Jq @ onp.linalg.inv(F) @ Jq.T; Cqm = Jq @ onp.linalg.inv(Fm) @ Jq.T
        print(f"[pkb:{TAG}] FISHER at the truth (theta = omega_m, ln A, h): mean Hessian over {len(BC)} simulations; sd (Omega_m, sigma_8, h) {onp.round(onp.sqrt(onp.diag(Cq)), 5)}; mean-derivative term alone {onp.round(onp.sqrt(onp.diag(Cqm)), 5)}; "
              f"correlations {onp.round((Cq / onp.sqrt(onp.outer(onp.diag(Cq), onp.diag(Cq))))[[0, 0, 1], [1, 2, 2]], 3)}")
        (ROOT / "results" / f"cosmo3_dm_pk_fisher_{TAG}.json").write_text(json.dumps(dict(F_theta=F.tolist(), F_theta_mean_term=Fm.tolist(), J=Jq.tolist(), cov_q=Cq.tolist(), sd_q=onp.sqrt(onp.diag(Cq)).tolist(), truth_q=q_(TH_T).tolist()), indent=1)); sys.exit(0)
    SUF = os.environ.get("PKB_SUF", ""); D = onp.load(OUT / os.environ.get("PKB_DATA", "data.npz")); res = dict(tag=TAG, truth=dict(Om=float(TH_T[0] / TH_T[2] ** 2), s8=float(s8f(TH_T)[0]), h=float(TH_T[2])), kc=KC.tolist(), degree=DEG, ncov=ncov, mocks={}); TR = onp.array([res["truth"][k] for k in ("Om", "s8", "h")]); NWK, NST = 64, 6000
    for sd, d in zip(D["seeds"], D["bp"][:, GB]):
        rng = onp.random.default_rng(int(sd)); x = TH_T + 0.02 * (HI - LO) * rng.standard_normal((NWK, 3)); lp = lnp(x, d); P = onp.diag((0.05 * (HI - LO)) ** 2); keep = []; na = 0
        for t in range(NST):                            # random-walk Metropolis, 64 walkers, proposal covariance adapted during the first third
            if t < NST // 3 and t % 100 == 99:
                P = 2.38 ** 2 / 3 * onp.cov(x.T) + 1e-12 * onp.eye(3)
            y = x + rng.multivariate_normal(onp.zeros(3), P, NWK); ly = lnp(y, d); a = onp.log(rng.random(NWK)) < ly - lp; x = onp.where(a[:, None], y, x); lp = onp.where(a, ly, lp); na += a.mean()
            if t >= NST // 3:
                keep.append(x.copy())
        X = onp.array(keep); half = len(X) // 2; q = onp.stack([X[..., 0] / X[..., 2] ** 2, s8f(X.reshape(-1, 3)).reshape(X.shape[:2]), X[..., 2]], -1)
        rh = onp.sqrt(1 + onp.array([q[:half].mean(0), q[half:].mean(0)]).reshape(-1, 3).var(0, ddof=1) / q.var(0).mean(0)); Q = q.reshape(-1, 3); m_, s_ = Q.mean(0), Q.std(0); Cq = onp.cov(Q.T); ev, evec = onp.linalg.eigh(Cq)
        dm2 = float((m_ - TR) @ onp.linalg.solve(Cq, m_ - TR)); edge = [float(((X[..., a] < LO[a] + 0.03 * (HI - LO)[a]) | (X[..., a] > HI[a] - 0.03 * (HI - LO)[a])).mean()) for a in range(3)]
        chi = float(-2 * (lnp(TH_T, d)[0] + onp.log(1.0))); res["mocks"][int(sd)] = dict(mean=m_.tolist(), sd=s_.tolist(), pull=((m_ - TR) / s_).tolist(), cov=Cq.tolist(), axis_sd=onp.sqrt(ev).tolist(), axes=evec.T.tolist(), maha2=dm2, rhat=rh.tolist(),
                                                                                        acc=float(na / NST), edge=edge, chi2_truth=float(hart * ((d - MUF) @ CI @ (d - MUF))))
        save(OUT / f"samples{SUF}_{int(sd)}.npz", q=Q[::20].astype(onp.float32), theta=X.reshape(-1, 3)[::20].astype(onp.float32))
        print(f"[pkb:{TAG}] mock {int(sd)}: Omega_m {m_[0]:.4f} +- {s_[0]:.4f} ({(m_[0] - TR[0]) / s_[0]:+.2f})  sigma_8 {m_[1]:.4f} +- {s_[1]:.4f} ({(m_[1] - TR[1]) / s_[1]:+.2f})  h {m_[2]:.4f} +- {s_[2]:.4f} ({(m_[2] - TR[2]) / s_[2]:+.2f}); "
              f"3-D distance^2 {dm2:.2f}; principal sd {onp.round(onp.sqrt(ev), 5)}; chi2 at the truth {res['mocks'][int(sd)]['chi2_truth']:.1f} / {nb}; R-hat {onp.round(rh, 3)}; acceptance {na / NST:.2f}; "
              f"posterior mass within 3% of a box edge (omega_m, ln A, h) {onp.round(edge, 2)}", flush=True)
    A_ = onp.array([[v["pull"] for v in res["mocks"].values()]])[0]; Sd = onp.array([v["sd"] for v in res["mocks"].values()]); res["summary"] = dict(pull_mean=A_.mean(0).tolist(), pull_rms=onp.sqrt((A_ ** 2).mean(0)).tolist(), sd_mean=Sd.mean(0).tolist(),
                                                                                                                                            maha2_mean=float(onp.mean([v["maha2"] for v in res["mocks"].values()])))
    print(f"[pkb:{TAG}] {len(A_)} mocks: pull mean (Omega_m, sigma_8, h) {onp.round(A_.mean(0), 2)}, rms {onp.round(onp.sqrt((A_ ** 2).mean(0)), 2)}; mean sd {onp.round(Sd.mean(0), 4)}; mean 3-D distance^2 {res['summary']['maha2_mean']:.2f} (expect 3)")
    (ROOT / "results" / f"cosmo3_dm_pk_baseline_{TAG}{SUF}.json").write_text(json.dumps(res, indent=1))
