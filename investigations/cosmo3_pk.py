"""SAMPLING_RESULTS 9.47: (omega_m, ln 10^10 A_s, h) from the HEFT galaxy POWER SPECTRUM alone, phases marginalised by simulation (user, 2026-10-31). The Abacus data test of 9.43, in three parameters.

Design: one simulation per theta and per phase seed (a scrambled Sobol sequence over phi = (Omega_m, ln sigma_8, h)), not nodes x seeds: the mean cross-multipoles X_l,ij(phi) of the channels (5 HEFT + coloured noise) and the
channel means are a polynomial emulator (total degree OM_C3P_DEG, 4), so P_l(phi, x, a) is an exact quadratic form in c~ = (1 - m(phi) . x, x, a), the mean-1 field of 9.44. Summary y = (log P0, P2), 2 k_f bins, k_max cut. Covariance:
the residuals of the sims near the box's centre, at the sampled (x, a), constant in phi (no per-node log det noise: the bimodal chains of 9.43). Flat prior in theta = density proportional to h^2 in phi.

    python cosmo3_pk.py sims W NW     (GPU; env abacus_heft_chain_env.sh, OM_FS, OM_SIG; OM_C3P_N sims)
    python cosmo3_pk.py data          (GPU: self-mocks at the truth, and the Abacus boxes' summaries)
    python cosmo3_pk.py fit           (numpy: the emulator + a held-out test)
    python cosmo3_pk.py infer TARGET  (numpy; TARGET = a phase or m<k>; OM_SBI_KCUT, C3P_FREE=0|1)
    C3P_CAMB (9.48): CAMB's linear spectrum (camb_vs_ic.py table, the JaxCosmo env's install) instead of EH: ln P(k; omega_m, h), so A_s is CAMB's physical one; it reproduces Abacus's IC power where EH misses by -3.6% at k 0.094.
    C3P_PRIOR (9.52): a JSON prior p(ln sigma_p, beta, f_s, x, a | phi) from cosmo_prior.py, calibrated on other cosmologies; C3P_BASEBOX: a target that is one continuous box (cosmo_prior_box.py), NSTACK its volume / 0.125 Gpc^3, k >= 0.06 (bins of 2 k_f(500) sample different modes in a bigger box).
    python cosmo3_pk.py box PHASE     (CPU, 9.48: one more Abacus small box's real HOD galaxies -> its summary, boxes/ph<P>.npz)
    python cosmo3_pk.py mocks N       (GPU, 9.48: N self-mocks at the truth -> mocks/m<k>.npz)
    python cosmo3_pk.py infer stackA<N> | stackM<N>  (9.48: N independent periodic boxes share theta and the coefficients: the mean summary, covariance / N)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]; ARGV = list(sys.argv)
OUT = Path(os.environ.get("C3P_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat")); OUT.mkdir(parents=True, exist_ok=True)
MS = int(os.environ.get("C3P_MOCK_SEED", 0)); MDIR = "mocks" if MS == 0 else f"mocks_s{MS}"   # 7.56 i: a second self-mock realisation (phases + noise) per seed; pair with C3P_SUFFIX=_s{MS}
BOX_, RES_ = 500.0, 256
LO = onp.array([0.15, onp.log(0.68), 0.55]); HI = onp.array([0.50, onp.log(0.95), 0.85])      # phi box: Omega_m, ln sigma_8, h
# C3P_FOG6=1 (9.51): the FoG family free too, by per-particle sampling (fog_sampled.py): phi = (Omega_m, ln sigma_8, h, ln sigma_p, beta, f_s), sigma_i = sigma_p exp(beta (p_L - 1.5)); beta = 0 is the mixture
FOG6 = os.environ.get("C3P_FOG6", "0") == "1"
if FOG6:
    LO = onp.r_[LO, onp.log(1.5), 0.0, 0.2]; HI = onp.r_[HI, onp.log(9.0), 2.2, 1.0]
VIR5 = os.environ.get("C3P_VIR5", "0") == "1"       # 7.56 i: phi = (Omega_m, ln sigma_8, h, alpha, f_s): the virial kick's amplitude and kicked fraction free
if VIR5:
    LO = onp.r_[LO, 0.35, 0.5]; HI = onp.r_[HI, 0.9, 1.0]
PGD5 = os.environ.get("C3P_PGD", "0") == "1"           # 9.62: phi = (Omega_m, ln sigma_8, h, ln alpha): PGD + the virial width from one potential (fog_sampled.make_pgd), alpha free, alpha_v 1, f_s 0.7
if PGD5:
    LO = onp.r_[LO, onp.log(0.02)]; HI = onp.r_[HI, onp.log(0.45)]
S3W = os.environ.get("C3P_S3W", "0") == "1"            # 9.68: S3 ladder with its per-level satellite LOS widths FREE: phi = (..., w0, w1), width_l = calibrated_l x exp(w0 + w1 (l - 8.5) / 4.5) over levels 4..13
if S3W:
    LO = onp.r_[LO, -0.7, -0.7]; HI = onp.r_[HI, 0.7, 0.7]                # widths within 1/4 .. 4x of the calibration at every level (omega_hmc_open OM_S3W_MAX 4)
DIM = len(LO)
PGD_X0 = [1.3529, 0.4332, -0.0834, 0.3386]             # 9.62: HEFT + PGD + virialised, the train boxes' fit (REALISTIC_HALO_MODEL 7.57 c)
N = int(os.environ.get("OM_C3P_N", 12000)); KMAX = 0.4; DKF = int(os.environ.get("C3P_DKF", 2)); DEG = int(os.environ.get("OM_C3P_DEG", 4))   # 9.66: C3P_DKF = the bin width in k_f (the explicit binning test); 2 is the chains'
TRAIN, TEST = ["3000", "3002", "3004", "3007", "3011"], ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]
OMT, S8T, HT = 0.31522, 0.8079, 0.6736
log = lambda *a: print(*a, flush=True)

if MODE == "box":
    os.environ.setdefault("JAX_PLATFORMS", "cpu"); ph = ARGV[2]; sys.argv = [ARGV[0]]
    sys.path.insert(0, str(Path(__file__).resolve().parent)); (OUT / "boxes").mkdir(exist_ok=True)
    import jax.numpy as jnp
    import abacus_tracer_validation as AV
    from hyppm.paint import deposit_plain
    Mh, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    sg, info = AV.hod_galaxies("sat", Mh, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + 3)
    T = onp.asarray(deposit_plain(jnp.asarray(sg), jnp.ones((len(sg), 1)), RES_, BOX_, worder=AV.WORDER)).astype(onp.float64)
    d = T / T.mean() - 1.0; F = onp.fft.rfftn(d)
    kf = 2 * onp.pi / BOX_; k1 = onp.fft.fftfreq(RES_, 1.0 / RES_) * kf; k3 = onp.fft.rfftfreq(RES_, 1.0 / RES_) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = onp.where(km > 0, kz / onp.where(km > 0, km, 1.0), 0.0)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    ed = kf * (0.5 + DKF * onp.arange(int((KMAX / kf - 0.5) / DKF) + 1)); ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1); nb = len(ed) - 1
    cnt = onp.bincount(ib[ok], w[ok], nb); P = abs(F) ** 2 * BOX_ ** 3 / RES_ ** 6
    y = onp.stack([onp.bincount(ib[ok], (w * P)[ok], nb) / cnt, 5 * onp.bincount(ib[ok], (w * P * 0.5 * (3 * mu ** 2 - 1))[ok], nb) / cnt])
    onp.savez(OUT / "boxes" / f"ph{ph}.tmp.npz", y=y, n_gal=info["n_gal"], f_sat=info["f_sat"], sigma=d.std()); os.replace(OUT / "boxes" / f"ph{ph}.tmp.npz", OUT / "boxes" / f"ph{ph}.npz")
    log(f"[box] ph{ph}: {info['n_gal']} galaxies, f_sat {info['f_sat']:.3f}, ABSOLUTE sigma(delta) {d.std():.3f} skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.0f}")
    sys.exit(0)

if MODE in ("sims", "data", "mocks", "kdirect", "sbc", "local", "pgdgate", "fixedscan", "fixedchain"):
    os.environ["OM_PARAM"] = "whitened"; sys.argv = [ARGV[0], "import"]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jax
    import jax.numpy as jnp
    import cosmo3 as C3
    M = C3.M
    PO = M.Posterior(); T3 = C3.Theta3(); t0 = time.time()
    kf = 2 * onp.pi / BOX_; k1 = onp.fft.fftfreq(RES_, 1.0 / RES_) * kf; k3 = onp.fft.rfftfreq(RES_, 1.0 / RES_) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = onp.where(km > 0, kz / onp.where(km > 0, km, 1.0), 0.0)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    ed = kf * (0.5 + DKF * onp.arange(int((KMAX / kf - 0.5) / DKF) + 1)); ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1); nb = len(ed) - 1
    cnt = onp.bincount(ib[ok], w[ok], nb); kc = 0.5 * (ed[1:] + ed[:-1])
    ibj, wj, L2j = jnp.asarray(onp.where(ok, ib, nb)), jnp.asarray(onp.where(ok, w, 0.0)), jnp.asarray(0.5 * (3 * mu ** 2 - 1)); norm = BOX_ ** 3 / RES_ ** 6
    R_ = json.load(open(M.RESDIR / f"abacus_heft_fixed_a{os.environ.get('C3P_CAL', '1.0177')}.json"))["hods"]["sat"]["mean1"]; assert FOG6 or (abs(M.FS - R_["fs"]) < 1e-9 and abs(M.SIG - R_["sigma"]) < 1e-9)
    if FOG6:
        import fog_sampled as FS_
        fg_state, fg_channels = FS_.make(M)
    # C3P_VIR_FIXED="alpha,f_s" (7.56): every sim of a 3-D design (DIM 3, FOG6 off) paints with the virial kick held at (alpha, f_s)
    VIRF = [float(v) for v in os.environ.get("C3P_VIR_FIXED", "").split(",") if v]
    FOGF = [float(v) for v in os.environ.get("C3P_FOG_FIXED", "").split(",") if v]    # 9.64: the 9.51 kernel HELD at (ln sigma_p, beta, f_s) in a 3-D design
    VFS = float(os.environ.get("C3P_VF_SCALE", 1.0))                                 # 9.64: scale the RSD velocity factor (a growth-rate test: Abacus f_cb 0.6364 vs LCDM 0.639 at z = 0.2)
    if FOGF:
        import fog_sampled as FSF_
        fgf_state, fgf_channels = FSF_.make(M)
    if PGD5:
        import fog_sampled as FSP_
        pg_channels = FSP_.make_pgd(M)
    if os.environ.get("C3P_KD_VIR") or VIRF or VIR5:        # the virial kick from the forward's own potential well, sampled
        import fog_sampled as FS_
        fgv_state, fgv_channels = FS_.make_vir(M, r_cells=float(os.environ.get("C3P_VIR_RCELLS", 4.0)))
    ed2 = kf * (0.5 + 2 * onp.arange(int((KMAX / kf - 0.5) / 2) + 1)); kc2 = 0.5 * (ed2[1:] + ed2[:-1])          # the calibration record's P_e lives on the 2 k_f bins whatever C3P_DKF is
    Pe = onp.interp(km, kc2 if len(R_["Pe"]) == len(kc2) else kc, onp.asarray(R_["Pe"])); filt = jnp.asarray(onp.where(km > 0, onp.sqrt(Pe * M.N_BAR), 0.0)); sig_n = 1.0 / onp.sqrt(M.N_BAR * M.DX ** 3)

    @jax.jit
    def cross(G):
        F = jax.vmap(jnp.fft.rfftn)(G); K = G.shape[0]
        def one(i, j):
            P = (F[i] * jnp.conj(F[j])).real * norm * wj
            return jnp.stack([jax.ops.segment_sum(P.ravel(), ibj.ravel(), nb + 1)[:-1], 5 * jax.ops.segment_sum((P * L2j).ravel(), ibj.ravel(), nb + 1)[:-1]])
        X = jnp.stack([jnp.stack([one(i, j) for j in range(K)], -1) for i in range(K)], -1)
        return X / jnp.asarray(cnt)[None, :, None, None], jnp.mean(G, axis=(1, 2, 3))

    # C3P_TF (9.48): the measured correction to EH, ln r(k) (a fit to Abacus's IC power on boxes outside the data stack); exact at the fiducial cosmology, EH's theta-dependence elsewhere
    TF = onp.load(os.environ["C3P_TF"]) if os.environ.get("C3P_TF") else None
    if TF is not None:
        rint = lambda k_: onp.interp(k_, TF["k"], TF["lnr"], left=TF["lnr"][0], right=TF["lnr"][-1])
        rgrid = jnp.asarray(onp.exp(0.5 * rint(km))); r8 = jnp.asarray(rint(onp.asarray(T3.k8)))
        from discodj.cosmology.cosmo_utils import get_sigma8_squared_from_Pk as _s8
        s8c = jax.jit(lambda th: jnp.sqrt(_s8(T3.k8, jnp.exp(T3.lnP(th, T3.k8) + r8))))

    CT = None
    if os.environ.get("C3P_CAMB"):
        from scipy.interpolate import make_interp_spline
        CT = onp.load(os.environ["C3P_CAMB"]); lnk_c = onp.log(CT["k"]); kup = onp.where(onp.asarray(T3.ku) > 0, onp.asarray(T3.ku), 1.0); AS_REF = 2.083e-9; K0_ = onp.asarray(T3.K0); KI_ = onp.asarray(T3.KI)
        sp_w = make_interp_spline(CT["W"], CT["lnP"], axis=0, k=3); sp8 = make_interp_spline(CT["W"], onp.log(CT["s8"]), axis=0, k=3)

        def camb_lnP(wm, h):
            return make_interp_spline(CT["H"], sp_w(wm), axis=0, k=3)(h)

        def camb_s8(wm, h):
            return float(onp.exp(make_interp_spline(CT["H"], sp8(wm), axis=0, k=3)(h)))

    def channels(th, s, nseed, fog=None):
        if CT is not None:                             # th[1] = ln(10^10 A_s), CAMB's: P scales with A_s, the shape from the table
            lnP_ = onp.interp(onp.log(kup), lnk_c, camb_lnP(float(th[0]), float(th[2]))) + float(th[1]) - onp.log(AS_REF * 1e10)
            Sk = jnp.asarray(onp.where(K0_, 0.0, onp.exp(0.5 * lnP_[KI_]) / M.DX ** 1.5)); _sv, vf, tb = T3.ev(float(th[0]) / float(th[2]) ** 2)
        else:
            Sk, vf, tb = T3.pack(jnp.asarray(th))
        if TF is not None:
            Sk = Sk * rgrid
        if VFS != 1.0:
            vf = vf * VFS
        if FOGF and fog is None:                       # 9.64: the 9.51 kernel held
            spos, ops, pL = fgf_state(jnp.asarray(s), Sk, vf, tb); G = fgf_channels(spos, ops, pL, FOGF[0] - 1.5 * FOGF[1], FOGF[1], FOGF[2], jax.random.PRNGKey(nseed))
        elif PGD5:                                     # fog = (ln alpha,) of the design point
            G = pg_channels(jnp.asarray(s), Sk, vf, tb, float(onp.exp(fog[0])), jax.random.PRNGKey(nseed))
        elif FOG6 and isinstance(fog, tuple) and fog[0] == "vir":
            spos, ops, depth = fgv_state(jnp.asarray(s), Sk, vf, tb); G = fgv_channels(spos, ops, depth, float(fog[1]), float(fog[2]), jax.random.PRNGKey(nseed))
        elif VIRF and fog is None:
            spos, ops, depth = fgv_state(jnp.asarray(s), Sk, vf, tb); G = fgv_channels(spos, ops, depth, VIRF[0], VIRF[1], jax.random.PRNGKey(nseed))
        elif VIR5 and fog is not None:                  # fog = (alpha, f_s) of the design point
            spos, ops, depth = fgv_state(jnp.asarray(s), Sk, vf, tb); G = fgv_channels(spos, ops, depth, float(fog[0]), float(fog[1]), jax.random.PRNGKey(nseed))
        elif FOG6:
            spos, ops, pL = fg_state(jnp.asarray(s), Sk, vf, tb); G = fg_channels(spos, ops, pL, float(fog[0]) - 1.5 * float(fog[1]), float(fog[1]), float(fog[2]), jax.random.PRNGKey(nseed))
        elif S3W and fog is not None:                  # 9.68: fog = (w0, w1): the ladder's satellite widths scaled per level (omega_hmc_open s3_channels, tab["s3_wf"])
            lv_ = onp.arange(4, 14, dtype=float); G = M.GALAXY_CH(jnp.asarray(s), Sk, vf, dict(tb, s3_wf=jnp.asarray(onp.exp(float(fog[0]) + float(fog[1]) * (lv_ - 8.5) / 4.5))))
        else:
            G = M.GALAXY_CH(jnp.asarray(s), Sk, vf, tb)
        n = jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(onp.random.default_rng(nseed).standard_normal(M.SHAPE) * sig_n)) * filt, s=M.SHAPE)
        return cross(jnp.concatenate([G, n[None]]))

    def theta_of_phi(phi):
        if CT is not None:
            wm_, h_ = float(phi[0]) * float(phi[2]) ** 2, float(phi[2])
            return onp.array([wm_, onp.log(AS_REF * 1e10) + 2 * (float(phi[1]) - onp.log(camb_s8(wm_, h_))), h_])
        th_ = T3.theta_of(float(phi[0]), float(onp.exp(phi[1])), float(phi[2]))
        if TF is not None:                             # sigma_8 means the corrected spectrum's
            th_[1] = th_[1] + 2 * onp.log(float(onp.exp(phi[1])) / float(s8c(jnp.asarray(th_))))
        return th_

    if MODE == "sims":
        from scipy.stats import qmc
        W, NW = int(ARGV[2]), int(ARGV[3])
        U_ = qmc.Sobol(DIM, scramble=True, seed=20261031).random(N); PHI = LO + U_ * (HI - LO)
        done = set()
        for f in OUT.glob("w*_b*.npz"):
            z_ = onp.load(f); done |= set(z_["ids"].tolist())
            assert onp.allclose(PHI[z_["ids"][0]], z_["phi"][0]), "the Sobol sequence changed under a resume"
        jobs = [i for i in range(N)[W::NW] if i not in done]; log(f"[c3p] worker {W}/{NW}: {len(jobs)} sims to do (of {N}), {len(done)} done")
        buf = []; bn = len(list(OUT.glob(f"w{W}_b*.npz")))

        def flush():
            global buf, bn
            if buf:
                onp.savez(OUT / f"w{W}_b{bn:04d}.tmp.npz", ids=onp.array([b[0] for b in buf]), phi=onp.array([b[1] for b in buf]), th=onp.array([b[2] for b in buf]), X=onp.array([b[3] for b in buf]), m=onp.array([b[4] for b in buf]))
                os.replace(OUT / f"w{W}_b{bn:04d}.tmp.npz", OUT / f"w{W}_b{bn:04d}.npz"); bn += 1; buf = []
        for n_, i in enumerate(jobs):
            th = theta_of_phi(PHI[i]); s = onp.random.default_rng(3_000_000 + i).standard_normal(M.SHAPE)
            X, m = channels(th, s, 4_000_000 + i, PHI[i][3:] if (FOG6 or VIR5 or PGD5) else None); buf.append((i, PHI[i], th, onp.asarray(X, onp.float64), onp.asarray(m, onp.float64)))
            if len(buf) == 100:
                flush()
            if n_ % 100 == 0:
                log(f"[c3p] worker {W}: {n_ + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
        flush(); log(f"[c3p] worker {W} done ({time.time() - t0:.0f}s)")
    elif MODE == "pgdgate":                            # 9.62: one design sim at the truth on the self-mock's own phases against that mock's P0, P2 (absolute): the design's PGD forward = the chain's
        th0 = theta_of_phi(onp.array([OMT, onp.log(S8T), HT, onp.log(0.1)])); s = onp.random.default_rng(M.SEED).standard_normal(M.SHAPE); t1 = time.time(); X, m = channels(th0, s, 7, (onp.log(0.1),)); X = onp.asarray(X); m = onp.asarray(m); log(f"[gate] one sim {time.time() - t1:.0f}s; channel means {onp.round(m, 4)}")
        x_ = onp.array(PGD_X0); c = onp.r_[1.0 - (m[1:5] / m[0]) @ x_, x_, 1.0]; Pm = onp.einsum("lbij,i,j->lb", X, c, c); y = onp.load(os.environ["C3P_Y_FILE"])["y"]; log(f"[gate] k {onp.round(kc[:14], 3)}"); log(f"[gate] P0 design / mock {onp.round(Pm[0][:14] / y[0][:14], 3)}"); log(f"[gate] P2 design, mock {onp.round(Pm[1][:14], 0)} / {onp.round(y[1][:14], 0)}"); sys.exit(0)
    elif MODE == "local":                              # 9.52: sims concentrated where the calibrated prior lives, for a low-degree correction of the emulator (cosmo_prior_emufix.py)
        from scipy.stats import qmc
        W, NW = int(ARGV[2]), int(ARGV[3]); END_ = float(os.environ["C3P_LOCAL_END"]); LS_ = os.environ.get("C3P_LOCAL_SET", "local"); (OUT / LS_).mkdir(exist_ok=True); LL = onp.array([0.26, onp.log(0.70), 0.61, 1.0, 0.35, 0.35]); LH = onp.array([0.38, onp.log(0.92), 0.74, 1.85, 1.55, 1.0]); SS_ = 0
        if LS_ != "local":                             # 9.53: the 9-parameter prior's beta reaches past the first set's 1.55, where the correction diverges (chi^2 at truth 83 vs 20 inside)
            LL = onp.array([0.26, onp.log(0.70), 0.61, 0.85, 1.3, 0.3]); LH = onp.array([0.38, onp.log(0.92), 0.74, 1.95, 2.15, 1.0]); SS_ = 200000
        if os.environ.get("C3P_LOCAL_BOX"):            # 9.56: the targeted design, a box around a posterior (json: lo, hi)
            bx_ = json.load(open(os.environ["C3P_LOCAL_BOX"])); LL = onp.array(bx_["lo"]); LH = onp.array(bx_["hi"]); SS_ = 400000
        PH_ = LL + qmc.Sobol(DIM, scramble=True, seed=20261102 + SS_).random(2 ** 16) * (LH - LL); buf = []; bn = 0
        for i in range(2 ** 16)[W::NW]:
            th = theta_of_phi(PH_[i]); s = onp.random.default_rng(7_000_000 + SS_ + i).standard_normal(M.SHAPE); X, m = channels(th, s, 8_000_000 + SS_ + i, PH_[i][3:]); buf.append((i, PH_[i], th, onp.asarray(X, onp.float64), onp.asarray(m, onp.float64)))
            if len(buf) == 100 or time.time() > END_:
                onp.savez(OUT / LS_ / f"w{W}_b{bn:04d}.tmp.npz", ids=onp.array([b[0] for b in buf]), phi=onp.array([b[1] for b in buf]), th=onp.array([b[2] for b in buf]), X=onp.array([b[3] for b in buf]), m=onp.array([b[4] for b in buf])); os.replace(OUT / LS_ / f"w{W}_b{bn:04d}.tmp.npz", OUT / LS_ / f"w{W}_b{bn:04d}.npz"); bn += 1; buf = []; log(f"[local] worker {W}: {bn * 100} sims ({time.time() - t0:.0f}s)")
                if time.time() > END_:
                    break
    elif MODE == "sbc":                                # 9.52: closure: theta from a box inside the emulator's, (kernel, x, a) DRAWN from the prior at that theta, 64 sims per mock (8 Gpc^3)
        W, NW = int(ARGV[2]), int(ARGV[3]); Pr = json.load(open(os.environ["C3P_PRIOR"])); SD_ = os.environ.get("C3P_SBC_DIR", "sbc"); (OUT / SD_).mkdir(exist_ok=True); NM = int(os.environ.get("C3P_SBC_N", 24)); SO_ = int(os.environ.get("C3P_SBC_SEED", 0)); rg = onp.random.default_rng(20261101 + SO_); PhiLo, PhiHi = onp.array([0.27, onp.log(0.72), 0.62]), onp.array([0.36, onp.log(0.88), 0.72])
        Lc = onp.linalg.cholesky(onp.array(Pr["cov"])); dr = [(PhiLo + rg.random(3) * (PhiHi - PhiLo), rg.standard_normal(len(Pr["mean"]))) for _ in range(NM)]; kL, kH = LO[3:], HI[3:]
        if os.environ.get("C3P_SBC_BOX"):              # 9.56: truths inside the targeted box's inner part: phi uniform there, eta from the prior conditional on the kernel being inside too (the selection is noted in the write-up)
            bx_ = json.load(open(os.environ["C3P_SBC_BOX"])); bl_, bh_ = onp.array(bx_["lo"]), onp.array(bx_["hi"]); cc_ = 0.5 * (bl_ + bh_); bl_, bh_ = cc_ - 0.3 * (bh_ - bl_), cc_ + 0.3 * (bh_ - bl_); dr = []
            while len(dr) < NM:
                ph_ = bl_[:3] + rg.random(3) * (bh_[:3] - bl_[:3])
                for _ in range(20000):
                    z_ = rg.standard_normal(len(Pr["mean"])); et_ = onp.array(Pr["mean"]) + onp.array(Pr["B"]) @ (ph_ - onp.array(Pr["phi0"])) + Lc @ z_
                    if onp.all(et_[:3] > bl_[3:]) and onp.all(et_[:3] < bh_[3:]):
                        dr.append((ph_, z_)); break
        for i, (ph_, z_) in enumerate(dr):
            f = OUT / SD_ / f"mk{i}_w{W}.npz"
            if f.exists():
                continue
            eta = onp.array(Pr["mean"]) + onp.array(Pr["B"]) @ (ph_ - onp.array(Pr["phi0"])) + Lc @ z_; eta[:3] = onp.clip(eta[:3], kL + 0.02, kH - 0.02); th_ = theta_of_phi(ph_); Xs, ms = [], []
            for k in range(int(os.environ.get("C3P_SBC_NSIM", 64)))[W::NW]:
                X, m = channels(th_, onp.random.default_rng(9_000_000 + SO_ + 1000 * i + k).standard_normal(M.SHAPE), 9_500_000 + SO_ + 1000 * i + k, eta[:3]); Xs.append(onp.asarray(X)); ms.append(onp.asarray(m))
            onp.savez(str(f) + ".tmp.npz", X=onp.array(Xs), m=onp.array(ms), phi=ph_, eta=eta, th=th_); os.replace(str(f) + ".tmp.npz", f)
            log(f"[sbc] worker {W} mock {i}: phi {onp.round(ph_, 3)} eta {onp.round(eta, 2)} ({time.time() - t0:.0f}s)")
    elif MODE == "kdirect":                            # 9.51: no emulator: fresh sims at the TRUE theta per fixed FoG kernel, seeds disjoint from the mocks'
        W, NW = int(ARGV[2]), int(ARGV[3]); (OUT / "kdirect").mkdir(exist_ok=True); th0 = theta_of_phi(onp.array([OMT, onp.log(S8T), HT])); KD = dict(mix=(onp.log(7.5), 0.0, 0.28), b05=(onp.log(5.0), 0.5, 0.5), b10=(onp.log(4.0), 1.0, 0.62), b175=(onp.log(2.0), 1.75, 0.98), b13=(onp.log(3.3), 1.36, 0.59))
        TH_ = {}
        if os.environ.get("C3P_KD_POINTS"):            # name:Om,s8,h,sigma_p,beta,f_s;... : the point's own theta too
            KD = {}
            for it_ in os.environ["C3P_KD_POINTS"].split(";"):
                nk, v_ = it_.split(":"); v_ = [float(q) for q in v_.split(",")]; KD[nk] = (onp.log(v_[3]), v_[4], v_[5]); TH_[nk] = theta_of_phi(onp.array([v_[0], onp.log(v_[1]), v_[2]]))
        if os.environ.get("C3P_KD_VIR"):               # name:alpha,f_s;... (7.56 proposal 1), at the true theta
            KD = {}
            for it_ in os.environ["C3P_KD_VIR"].split(";"):
                nk, v_ = it_.split(":"); v_ = [float(q) for q in v_.split(",")]; KD[nk] = ("vir", v_[0], v_[1])
        for nk, fg in KD.items():
            f = OUT / "kdirect" / f"{nk}_w{W}.npz"
            if f.exists():
                continue
            Xs, ms = [], []; th0 = TH_.get(nk, th0)
            for k in range(int(os.environ.get("C3P_KD_N", 864)))[W::NW]:
                X, m = channels(th0, onp.random.default_rng(7_000_000 + k).standard_normal(M.SHAPE), 8_000_000 + k, fg); Xs.append(onp.asarray(X)); ms.append(onp.asarray(m))
            onp.savez(str(f) + ".tmp.npz", X=onp.array(Xs), m=onp.array(ms)); os.replace(str(f) + ".tmp.npz", f); log(f"[kd] worker {W} {nk} ({time.time() - t0:.0f}s)")
    elif MODE == "fixedscan":                          # 9.65: P(k) at the TRUE phases, no emulator: the model's (P0, P2) for listed boxes at listed theta points, plus NREP noise draws at the truth
        # C3P_FS_BOXES="3001,3003,..." (each needs abacus_heft_fixed_a*/data_ph{PH}_sat{C3P_FS_SUFFIX}.npz, its whitened true phases `s`), C3P_FS_POINTS="name:Om,s8,h;...", C3P_FS_NREP (8)
        (OUT / "fixedscan").mkdir(exist_ok=True); bx = os.environ["C3P_FS_BOXES"].split(","); sfx = os.environ.get("C3P_FS_SUFFIX", "_camb"); NREP = int(os.environ.get("C3P_FS_NREP", 8)); OSFX = os.environ.get("C3P_FS_OUT", "")
        PTS = {"truth": theta_of_phi(onp.array([OMT, onp.log(S8T), HT]))}
        for it_ in [v for v in os.environ.get("C3P_FS_POINTS", "").split(";") if v]:
            nk, v_ = it_.split(":"); v_ = [float(q) for q in v_.split(",")]; PTS[nk] = theta_of_phi(onp.array([v_[0], onp.log(v_[1]), v_[2]]))
        fg0 = (("vir", VIRF[0], VIRF[1]) if (FOG6 and VIRF) else ((onp.log(float(os.environ.get("C3P_FS_PGD_ALPHA", 0.1))),) if PGD5 else None))   # 9.68: PGD + virialised at a held alpha
        for ph in bx:
            z_ = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a{os.environ.get('C3P_CAL', '1.0177')}/data_ph{ph}_sat{sfx}.npz"); s_ = z_["s"].astype(onp.float64)
            out_ = dict(ph=ph, kc=kc, cnt=cnt, points=list(PTS.keys()), theta=onp.array(list(PTS.values())))
            for nk, th_ in PTS.items():
                X, m = channels(th_, s_, 9_900_000 + int(ph), fg0); out_[f"X_{nk}"], out_[f"m_{nk}"] = onp.asarray(X), onp.asarray(m)
            Xr, mr = [], []
            for r_ in range(NREP):                        # the stochastic scatter at fixed phases: the noise channel's draws at the truth
                X, m = channels(PTS["truth"], s_, 9_950_000 + 100 * int(ph) + r_, fg0); Xr.append(onp.asarray(X)); mr.append(onp.asarray(m))
            out_["X_rep"], out_["m_rep"] = onp.array(Xr), onp.array(mr)
            onp.savez(OUT / "fixedscan" / f"ph{ph}{OSFX}.npz", **out_); log(f"[fs] ph{ph}: {len(PTS)} points + {NREP} noise draws ({time.time() - t0:.0f}s)")
    elif MODE == "fixedchain":                         # 9.66: adaptive random-walk Metropolis on theta = (omega_m, ln A_s, h) at the TRUE phases of C3P_FS_BOXES, P(k) likelihood,
        # one forward per box per step, (x, a) profiled JOINTLY across the boxes at every step (warm-started), diagonal stochastic covariance from the fixedscan noise draws.
        from scipy.optimize import minimize
        bx = os.environ["C3P_FS_BOXES"].split(","); sfx = os.environ.get("C3P_FS_SUFFIX", "_camb"); KC = float(os.environ.get("OM_SBI_KCUT", 0.3)); VF_ = [float(v) for v in os.environ.get("C3P_FS_VARFAC", "2.0").split(",")]   # 9.68: "v0,v2" = per multipole (the empirical pull variance at the truth, x 2)
        TAG = os.environ.get("C3P_FC_TAG", "fc"); NST = int(os.environ.get("C3P_FC_N", 600)); END_ = float(os.environ.get("C3P_FC_END", 1e18)); fg0 = (("vir", VIRF[0], VIRF[1]) if (FOG6 and VIRF) else None)
        # 9.68: C3P_FOG6=1 without C3P_FOG_FIXED / C3P_VIR_FIXED samples the 9.51 kernel (ln sigma_p, beta, f_s) WITH theta (6-D chain, flat in the FOG6 box, start C3P_FC_KSTART);
        # C3P_FC_COV=full uses the full (Hartlap-corrected) covariance of the noise draws per box instead of its diagonal; C3P_FC_REP=_rep64 reads ph{PH}_rep64.npz (the 64-draw files)
        KFREE = bool(FOG6 and fg0 is None and not FOGF); NEX = 3 if KFREE else (2 if S3W else 0); NTH = 3 + NEX; RSFX = os.environ.get("C3P_FC_REP", ""); COVM = os.environ.get("C3P_FC_COV", "diag")
        use_ = kc <= KC; KKf = onp.r_[use_, use_]; D_ = onp.load(OUT / "data.npz"); x0f = onp.asarray(D_["x0"]); VF = onp.r_[onp.full(int(use_.sum()), VF_[0]), onp.full(int(use_.sum()), VF_[-1])]
        K_ = int(D_["X_m0"].shape[-1]) - 1; NX_ = K_ - 1; IDET_ = 0 if K_ == 5 else K_ - 1; free_ = [i for i in range(K_) if i != IDET_]   # chan_setup / make_ctil are defined below this block
        def ctf(mm, x, a):
            mm = onp.asarray(mm); x = onp.asarray(x); lead = mm.shape[:-1]; c = onp.zeros(lead + (K_ + 1,)); c[..., free_] = onp.broadcast_to(x, lead + (K_ - 1,)); c[..., IDET_] = (1.0 - mm[..., free_] @ x) / mm[..., IDET_]; c[..., K_] = a; return c
        SDf = (onp.array([0.2, 0.1, 0.1, 0.5]) if K_ == 5 else onp.full(NX_, 0.5)); SDaf = 0.15
        # 9.68 (user: physical priors on all of these terms): C3P_POS=1 -> every channel coefficient >= 0 (the free ones through x = exp(y), the mean-1-determined one by a wall);
        # C3P_PRIOR_SD="s1,..." -> the per-coefficient Gaussian widths (S3: the field chains' 9.38 widths 0.25,0.25,0.4,0.3,0.35,0.6); C3P_PRIOR_COSMO=<results/cosmo_prior2_k0.3.json>
        # -> the 9.52 prior calibrated on 26 Abacus cosmologies, eta | phi ~ N(mean + B (phi - phi0), cov) over (ln sigma_p, beta, f_s, c_delta, c_d2, c_s2, c_lap) -- the kernel
        # rows only when it is sampled; 'a' and 'e' are left out (the 9.52 noise model has a k^2 term this likelihood does not) and a keeps its N(1, 0.15) prior.
        POSc = os.environ.get("C3P_POS", "0") == "1"; PSD_ = [float(v) for v in os.environ.get("C3P_PRIOR_SD", "").split(",") if v]
        if PSD_:
            SDf = onp.array(PSD_)
        CPR = None
        if os.environ.get("C3P_PRIOR_COSMO"):
            J_ = json.load(open(os.environ["C3P_PRIOR_COSMO"])); sel_ = list(range(0, 7)) if KFREE else list(range(3, 7))
            CPR = dict(mu=onp.array(J_["mean"])[sel_], B=onp.array(J_["B"])[sel_], phi0=onp.array(J_["phi0"]), Pi=onp.linalg.inv(onp.array(J_["cov"])[onp.ix_(sel_, sel_)]), sel=sel_)
            assert K_ == 5, "C3P_PRIOR_COSMO is the HEFT prior"
        def phi_of_theta(th_):
            wm_, h_ = float(th_[0]), float(th_[2]); return onp.array([wm_ / h_ ** 2, onp.log(camb_s8(wm_, h_)) + 0.5 * (float(th_[1]) - onp.log(AS_REF * 1e10)), h_])
        S_, Y_, IV_ = {}, {}, {}
        for ph in bx:
            S_[ph] = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a{os.environ.get('C3P_CAL', '1.0177')}/data_ph{ph}_sat{sfx}.npz")["s"].astype(onp.float64)
            y_ = onp.load(OUT / "boxes" / f"ph{ph}.npz")["y"]; Y_[ph] = onp.concatenate([onp.log(y_[0]), y_[1]])[KKf]
            z_ = onp.load(OUT / "fixedscan" / f"ph{ph}{RSFX}.npz"); c_ = ctf(z_["m_rep"], x0f, 1.0); P_ = onp.einsum("rlbij,ri,rj->rlb", z_["X_rep"], c_, c_)
            W_ = onp.concatenate([onp.log(P_[:, 0]), P_[:, 1]], -1)[:, KKf]
            if COVM == "full":
                nr_, nb_ = W_.shape; assert nr_ > nb_ + 2, f"full covariance needs more draws than bins + 2 ({nr_} vs {nb_})"
                IV_[ph] = onp.linalg.inv(onp.outer(onp.sqrt(VF), onp.sqrt(VF)) * onp.cov(W_.T, ddof=1) + 1e-14 * onp.eye(nb_)) * (nr_ - nb_ - 2) / (nr_ - 1)      # Hartlap-corrected precision
            else:
                IV_[ph] = 1.0 / (VF * W_.var(0, ddof=1) + 1e-14)
        log(f"[fc] {TAG}: {len(bx)} boxes, k_max {KC} ({int(KKf.sum())} bins per box), K {K_}, kernel {'held 9.51' if FOGF else ('virial' if fg0 else ('9.51 SAMPLED' if KFREE else ('S3 widths SAMPLED' if S3W else 'default')))}, covariance {COVM} x {VF_} from {RSFX or 'the scan'} draws, prior {'9.52 cosmology suite' if CPR else 'sd ' + str(SDf.tolist())}{' + POSITIVE coefficients' if POSc else ''}, {NST} steps or until {END_:.0f}")
        qprev = onp.r_[x0f, 1.0]

        def nlp(th_):
            XM = {}
            for ph in bx:
                X, m = channels(th_[:3], S_[ph], 9_900_000 + int(ph), tuple(float(v) for v in th_[3:]) if NEX else fg0); XM[ph] = (onp.asarray(X), onp.asarray(m))

            def chi_all(q):
                q = onp.r_[onp.exp(q[:NX_]), q[NX_]] if POSc else q
                tot_ = 0.0
                for ph in bx:
                    X, m = XM[ph]; cc = ctf(m, q[:NX_], q[NX_]); Pm = onp.einsum("lbij,i,j->lb", X, cc, cc)
                    if onp.any(Pm[0][use_] <= 0) or q[NX_] <= 0 or (POSc and cc[IDET_] < 0):
                        return 1e12
                    mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KKf]; r = Y_[ph] - mu; tot_ += float(r @ IV_[ph] @ r) if COVM == "full" else float((r * r * IV_[ph]).sum())
                if CPR is not None:
                    eta_ = onp.r_[th_[3:6], q[:NX_]] if KFREE else q[:NX_]; d_ = eta_ - (CPR["mu"] + CPR["B"] @ (phi_of_theta(th_) - CPR["phi0"]))
                    return tot_ + float(d_ @ CPR["Pi"] @ d_) + ((q[NX_] - 1) / SDaf) ** 2
                return tot_ + (((q[:NX_] - x0f) / SDf) ** 2).sum() + ((q[NX_] - 1) / SDaf) ** 2
            st_ = onp.r_[onp.log(onp.maximum(qprev[:NX_], 1e-3)), qprev[NX_]] if POSc else qprev
            r_ = minimize(chi_all, st_, method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-5, fatol=1e-6)); qb_ = onp.r_[onp.exp(r_.x[:NX_]), r_.x[NX_]] if POSc else r_.x; fb_ = float(r_.fun)
            if POSc:                                     # polish on x >= 0 (L-BFGS-B): Nelder-Mead in ln x crawls along the boundary
                r2_ = minimize(lambda q: chi_all(onp.r_[onp.log(onp.maximum(q[:NX_], 1e-12)), q[NX_]]), qb_, method="L-BFGS-B", bounds=[(0.0, None)] * NX_ + [(1e-3, None)], options=dict(maxiter=2000))
                if r2_.fun < fb_:
                    qb_, fb_ = onp.asarray(r2_.x), float(r2_.fun)
            return 0.5 * fb_, qb_

        LOt = onp.array([0.10, 2.3, 0.55]); HIt = onp.array([0.20, 3.8, 0.85])
        th = theta_of_phi(onp.array([OMT, onp.log(S8T), HT])) if not os.environ.get("C3P_FC_START") else onp.array([float(v) for v in os.environ["C3P_FC_START"].split(",")])
        if NEX:                                          # the kernel starts at the stack-B calibrated 9.51 values (9.64) / the S3 widths at their calibration (w = 0) unless C3P_FC_KSTART says otherwise; flat prior = the family's box
            LOt = onp.r_[LOt, LO[3:3 + NEX]]; HIt = onp.r_[HIt, HI[3:3 + NEX]]
            if len(th) == 3:
                th = onp.r_[th, [float(v) for v in os.environ.get("C3P_FC_KSTART", "1.6094,0.75,0.5" if KFREE else "0,0").split(",")]]
        u, qprev = nlp(th); sig0 = onp.array([float(v) for v in os.environ.get("C3P_FC_PROP", "0.002,0.02,0.006").split(",")])
        if NEX and len(sig0) == 3:
            sig0 = onp.r_[sig0, [0.05, 0.08, 0.04] if KFREE else [0.06, 0.08]]
        C = onp.diag(sig0 ** 2) * (2.38 ** 2 / NTH)
        rng = onp.random.default_rng(777 + sum(map(ord, TAG))); TH, UU, QQ, acc = [th.copy()], [u], [qprev.copy()], 0
        log(f"[fc] start theta {onp.round(th, 4)} -ln p {u:.2f} ({time.time() - t0:.0f}s)")
        fo = OUT / "fixedscan" / f"chain_{TAG}_k{KC:g}.npz"
        for it in range(1, NST + 1):
            prop = th + rng.multivariate_normal(onp.zeros(NTH), C)
            if onp.all(prop > LOt) and onp.all(prop < HIt):
                up, qp = nlp(prop)
                if onp.log(rng.random()) < u - up:
                    th, u, qprev, acc = prop, up, qp, acc + 1
            TH.append(th.copy()); UU.append(u); QQ.append(qprev.copy())
            if it >= 100 and it % 20 == 0:
                A_ = onp.array(TH[it // 2:]); C = (2.38 ** 2 / NTH) * onp.cov(A_.T) + onp.diag((0.1 * sig0) ** 2)
            if it % 10 == 0:
                om_ = th[0] / th[2] ** 2; log(f"[fc] it {it:4d} acc {acc / it:.2f} Om {om_:.4f} lnA {th[1]:.3f} h {th[2]:.4f} a {qprev[NX_]:.3f}" + (f" sig_p {onp.exp(th[3]):.2f} beta {th[4]:.3f} f_s {th[5]:.3f}" if KFREE else (f" w0 {th[3]:+.3f} w1 {th[4]:+.3f}" if S3W else "")) + f" -ln p {u:.2f} ({time.time() - t0:.0f}s)")
            if it % 20 == 0 or time.time() > END_:
                onp.savez(fo, th=onp.array(TH), nlp=onp.array(UU), q=onp.array(QQ), acc=acc, boxes=bx, kcut=KC)
                if time.time() > END_:
                    log(f"[fc] time limit reached at it {it}"); break
        onp.savez(fo, th=onp.array(TH), nlp=onp.array(UU), q=onp.array(QQ), acc=acc, boxes=bx, kcut=KC); log(f"[fc] done: {len(TH)} states, acc {acc / max(1, len(TH) - 1):.2f} -> {fo}")
    elif MODE == "mocks":
        (OUT / MDIR).mkdir(exist_ok=True); th0 = theta_of_phi(onp.array([OMT, onp.log(S8T), HT])); FOG0 = (onp.log(0.1),) if PGD5 else ((onp.log(7.5), 0.0, 0.28) if FOG6 else ((0.6, 0.9) if VIR5 else None))
        for k in range(int(ARGV[2])):
            f = OUT / MDIR / f"m{k}.npz"
            if not f.exists():
                X, m = channels(th0, onp.random.default_rng(5_000_000 + 100_000 * MS + k).standard_normal(M.SHAPE), 6_000_000 + 100_000 * MS + k, FOG0); onp.savez(f, X=onp.asarray(X), m=onp.asarray(m))
        log(f"[c3p] {ARGV[2]} mocks ({time.time() - t0:.0f}s)")
    else:
        th0 = theta_of_phi(onp.array([OMT, onp.log(S8T), HT])); FOG0 = (onp.log(0.1),) if PGD5 else ((onp.log(7.5), 0.0, 0.28) if FOG6 else ((0.6, 0.9) if VIR5 else None)); out = dict(kc=kc, cnt=cnt, th0=th0)
        for k in range(8):
            s = onp.random.default_rng(100 + k).standard_normal(M.SHAPE); X, m = channels(th0, s, 12345 + k, FOG0)
            out[f"X_m{k}"], out[f"m_m{k}"] = onp.asarray(X), onp.asarray(m)
        for ph in TRAIN + TEST:
            T = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")["T_sat"].astype(onp.float64)
            X, _ = cross(jnp.asarray((T / T.mean() - 1.0)[None])); out[f"y_{ph}"] = onp.asarray(X)[:, :, 0, 0]
        x0_ = onp.array(PGD_X0) if PGD5 else onp.asarray(R_["x"]) if M.TRACER != "s3" else onp.asarray(json.loads((M.RESDIR / "abacus_fog_forward_ph3001.json").read_text())["targets"]["sat"]["coef"]["S3"], float)[:-1]
        onp.savez(OUT / "data.npz", x0=x0_, **out); log(f"[c3p] data done: fiducial theta {onp.round(th0, 4)} ({time.time() - t0:.0f}s)")
    sys.exit(0)


def chan_setup(D_):
    """K galaxy channels (HEFT 5: O_1 first; the S3 ladder 7: 3 cen hats, 3 sat hats, O_1 LAST), NX = K - 1 free coefficients, the
    determined one IDET fixed by the mean-1 constraint sum_i c_i m_i = 1 (7.56 i: the quadratic form generalised to the ladder)."""
    K_ = int(D_["X_m0"].shape[-1]) - 1
    return K_, K_ - 1, (0 if K_ == 5 else K_ - 1)


def make_ctil(K_, IDET_):
    free = [i for i in range(K_) if i != IDET_]

    def ctil_(mm, x, a):
        mm = onp.asarray(mm); x = onp.asarray(x); lead = mm.shape[:-1]
        c = onp.zeros(lead + (K_ + 1,)); c[..., free] = onp.broadcast_to(x, lead + (K_ - 1,))
        c[..., IDET_] = (1.0 - mm[..., free] @ x) / mm[..., IDET_]; c[..., K_] = a
        return c
    return ctil_


def features(phi, deg=DEG):
    """total-degree polynomial in phi scaled to [-1, 1]."""
    z = 2 * (onp.atleast_2d(phi) - LO) / (HI - LO) - 1
    terms = [onp.ones(len(z))]
    if DIM == 3:
        for a in range(deg + 1):
            for b in range(deg + 1 - a):
                for c in range(deg + 1 - a - b):
                    if a + b + c > 0:
                        terms.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
        return onp.stack(terms, -1)
    from itertools import combinations_with_replacement as cwr
    for d_ in range(1, deg + 1):
        for idx in cwr(range(DIM), d_):
            terms.append(onp.prod(z[:, list(idx)], axis=1))
    return onp.stack(terms, -1)


def load_sims():
    fs = sorted(OUT.glob("w*_b*.npz")); Z = [onp.load(f) for f in fs]
    ids = onp.concatenate([z["ids"] for z in Z]); o = onp.argsort(ids)
    return ids[o], onp.concatenate([z["phi"] for z in Z])[o], onp.concatenate([z["th"] for z in Z])[o], onp.concatenate([z["X"] for z in Z])[o], onp.concatenate([z["m"] for z in Z])[o]


if MODE == "fit":
    t0 = time.time(); ids, phi, th, X, m = load_sims(); n = len(ids); log(f"[fit] {n} sims")
    te = onp.random.default_rng(1).random(n) < 0.1; tr = ~te;   # never a stride: every 10th Sobol point covers half the box in one axis
    F = features(phi); log(f"[fit] degree {DEG}: {F.shape[1]} terms; train {tr.sum()}, held-out {te.sum()}")
    sh = X.shape[1:]; Xf = X.reshape(n, -1)
    bX = onp.linalg.lstsq(F[tr], Xf[tr], rcond=None)[0]; bm = onp.linalg.lstsq(F[tr], m[tr], rcond=None)[0]; bA = onp.linalg.lstsq(F[tr], th[tr, 1], rcond=None)[0]
    log(f"[fit] lnA(phi) emulator rms {onp.std(F[te] @ bA - th[te, 1]):.2e}; m(phi) residual sd, channels: {onp.round((F[te] @ bm - m[te]).std(0), 4)}")
    D = onp.load(OUT / "data.npz"); x0 = D["x0"]; kc = D["kc"]; K, NX, IDET = chan_setup(D); ctil = make_ctil(K, IDET)
    c0 = lambda mm: ctil(mm, x0, 1.0)
    # held-out test at the calibrated x: mean of (sim - emulator) per bin, in units of its standard error, in a coarse split of the box
    cs = c0(m[te]); Xe = (F[te] @ bX).reshape((te.sum(),) + sh); me = F[te] @ bm; ce = c0(me)
    Ps = onp.einsum("rlbij,ri,rj->rlb", X[te], cs, cs); Pe_ = onp.einsum("rlbij,ri,rj->rlb", Xe, ce, ce)
    d0 = onp.log(Ps[:, 0]) - onp.log(Pe_[:, 0]); d2 = Ps[:, 1] - Pe_[:, 1]
    d0 = d0 + 0.5 * d0.var(0)                           # the mean of a log vs the log of a mean, as the likelihood applies it
    z0 = d0.mean(0) / (d0.std(0) / onp.sqrt(te.sum())); z2 = d2.mean(0) / (d2.std(0) / onp.sqrt(te.sum()))
    log(f"[fit] held-out log P0 sim - emulator, mean per bin {onp.round(d0.mean(0), 4)} (z {onp.round(z0, 1)}); sd per sim {onp.round(d0.std(0), 3)}")
    log(f"[fit] held-out P2, z {onp.round(z2, 1)}; k {onp.round(kc, 3)}")
    Om = phi[te, 0]; s8 = phi[te, 1]
    for lab, sel in (("Omega_m low", Om < 0.27), ("Omega_m high", Om > 0.38), ("sigma_8 low", s8 < onp.log(0.76)), ("sigma_8 high", s8 > onp.log(0.87))):
        log(f"[fit]   {lab}: {sel.sum()} sims; log P0 sim - emulator, bins 0, 3, 7, 14: {onp.round(d0[sel].mean(0)[[0, 3, 7, 14]], 4)}, its error {onp.round(d0[sel].std(0)[[0, 3, 7, 14]] / onp.sqrt(sel.sum()), 4)}")
    onp.savez(OUT / "emu.npz", bX=bX, bm=bm, bA=bA, sh=onp.array(sh), deg=DEG)
    log(f"[fit] done ({time.time() - t0:.0f}s)"); sys.exit(0)

# ============================================================================== infer (numpy)
tgt = ARGV[2]; FREE = os.environ.get("C3P_FREE", "1") == "1"; KCUT = float(os.environ.get("OM_SBI_KCUT", 0.3)); t0 = time.time()
ids, phi, th, X, m = load_sims(); E = onp.load(os.environ.get("C3P_EMU", OUT / "emu.npz")); bX, bm, bA = E["bX"], E["bm"], E["bA"]; sh = tuple(E["sh"]); D = onp.load(OUT / "data.npz"); x0 = D["x0"]; kc = D["kc"]
use = kc <= KCUT; nb = len(kc); KEEP = onp.r_[use, use]; pd = int(KEEP.sum()); K, NX, IDET = chan_setup(D)
ONLY = os.environ.get("C3P_ONLY", "")                   # 7.57 g: 'P0' or 'P2' keeps one multipole in the likelihood (the other's bins are dropped from the data vector and covariance)
if ONLY in ("P0", "P2"):
    KEEP = onp.r_[use if ONLY == "P0" else onp.zeros_like(use), use if ONLY == "P2" else onp.zeros_like(use)]; pd = int(KEEP.sum())
SD = (onp.array([0.4, 0.2, 0.2, 1.0]) if PGD5 else onp.array([0.2, 0.1, 0.1, 0.5])) if K == 5 else onp.full(NX, 0.5); SDa = 0.15
near = (onp.abs(phi[:, 0] - 0.325) < 0.075) & (onp.abs(phi[:, 1] - onp.log(0.81)) < 0.07) & (onp.abs(phi[:, 2] - 0.70) < 0.09)
Xn, mn = X[near], m[near]; Xne = (features(phi[near]) @ bX).reshape((near.sum(),) + sh)   # residual sims
if near.sum() > 1500:
    Xn, mn, Xne = Xn[:1500], mn[:1500], Xne[:1500]


ctil = make_ctil(K, IDET)


def cov_of(x, a):
    """the summary's covariance at (x, a), from the residuals of the sims near the centre: constant in phi."""
    c_ = ctil(mn, x, a); P = onp.einsum("rlbij,ri,rj->rlb", Xn, c_, c_); Pm = onp.einsum("rlbij,ri,rj->rlb", Xne, c_, c_)
    Z = onp.concatenate([onp.log(P[:, 0]) - onp.log(Pm[:, 0]), P[:, 1] - Pm[:, 1]], -1)[:, KEEP]
    return onp.cov(Z, rowvar=False), Z.var(0)


NSTACK = 1
K2 = os.environ.get("C3P_K2", "0") == "1"              # 9.53: the k^2 noise term, P0 += a^2 e (k / 0.2)^2 X_nn, parameter e last
PR = json.load(open(os.environ["C3P_PRIOR"])) if os.environ.get("C3P_PRIOR") else None
if PR is not None:                                     # eta = (ln sigma_p, beta, f_s, x, a): N(mean(phi), C)
    PRm, PRB, PRp0, PRCi, PRlogdet = onp.array(PR["mean"]), onp.array(PR["B"]), onp.array(PR["phi0"]), onp.linalg.inv(onp.array(PR["cov"])), None
    log(f"[inf] prior from {PR['n_cosmo']} cosmologies: eta(phi0) {onp.round(PRm, 3)}; sd {onp.round(onp.sqrt(onp.diag(PR['cov'])), 3)}")
if os.environ.get("C3P_BASEBOX"):                      # continuous boxes: mean of their (log P0, P2); N_eff = total volume / 0.125 Gpc^3
    fl = os.environ["C3P_BASEBOX"].split(","); Ys = onp.array([onp.load(p, allow_pickle=True)["y"] for p in fl]); NSTACK = int(os.environ.get("C3P_NEFF", 64 * len(fl))); yd = onp.concatenate([onp.log(Ys[:, 0]).mean(0), Ys[:, 1].mean(0)])[KEEP]
    use[kc < 0.06] = False; KEEP = onp.r_[use, use]; pd = int(KEEP.sum()); yd = onp.concatenate([onp.log(Ys[:, 0]).mean(0), Ys[:, 1].mean(0)])[KEEP]; JEN = 1.0 / NSTACK; log(f"[inf] BASEBOX target: {len(fl)} box(es), N_eff {NSTACK}, {pd} bins, k >= 0.06")
elif tgt.startswith("stack"):                            # N independent boxes, one theta and one set of coefficients: the mean of (log P0, P2), covariance / N
    NSTACK = int(tgt[6:])
    if tgt[5] == "A":
        fl = sorted(p for p in (OUT / "boxes").glob("ph*.npz") if p.stem[2:] not in TRAIN)[:NSTACK]; assert len(fl) == NSTACK, (len(fl), NSTACK)
        Ys = [onp.load(p)["y"] for p in fl]
    elif tgt[5] == "B":                                # 9.64: stackB<N>[_<i>]: N boxes OUTSIDE stack A (the sorted non-train boxes beyond the first 216), block i
        blk = int(tgt.split("_")[1]) if "_" in tgt else 0; NSTACK = int(tgt[6:].split("_")[0])
        fo_ = sorted(p for p in (OUT / "boxes").glob("ph*.npz") if p.stem[2:] not in TRAIN)[216:]; fl = fo_[blk * NSTACK:(blk + 1) * NSTACK]; assert len(fl) == NSTACK, (len(fl), NSTACK, len(fo_))
        Ys = [onp.load(p)["y"] for p in fl]
    else:
        Ys = []
        for k in range(NSTACK):
            z_ = onp.load(OUT / MDIR / f"m{k}.npz"); c_ = ctil(z_["m"], x0, 1.0); Ys.append(onp.einsum("lbij,i,j->lb", z_["X"], c_, c_))
    Ys = onp.array(Ys); yd = onp.concatenate([onp.log(Ys[:, 0]).mean(0), Ys[:, 1].mean(0)])[KEEP]
elif tgt.startswith("m"):
    c_ = ctil(D[f"m_{tgt}"], x0, 1.0); Pd = onp.einsum("lbij,i,j->lb", D[f"X_{tgt}"], c_, c_); yd = onp.concatenate([onp.log(Pd[0]), Pd[1]])[KEEP]
else:
    Pd = onp.load(os.environ["C3P_Y_FILE"])["y"] if os.environ.get("C3P_Y_FILE") else D[f"y_{tgt}"]; yd = onp.concatenate([onp.log(Pd[0]), Pd[1]])[KEEP]     # 9.58: C3P_Y_FILE = the P0, P2 of a given field (the field chains' own mock)
Ri = None


def neglnp(p, Cdata=None):
    ph = p[:DIM]
    if onp.any(ph <= LO) or onp.any(ph >= HI):
        return onp.inf
    x, a = (p[DIM:DIM + NX], p[DIM + NX]) if FREE else (x0, 1.0); e_ = p[DIM + NX + 1] if K2 else 0.0
    if a <= 0 or abs(e_) > 10:
        return onp.inf
    F = features(ph)[0]; Xb = (F @ bX).reshape(sh); mb = F @ bm; c_ = ctil(mb, x, a); Pm = onp.einsum("lbij,i,j->lb", Xb, c_, c_)
    if K2:
        Pm[0] += a ** 2 * e_ * (kc / 0.2) ** 2 * Xb[0, :, K, K]
    if onp.any(Pm[0][use] <= 0):
        return onp.inf
    C, v = Cdata if Cdata is not None else cov_of(x, a)
    mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KEEP]; n0_ = 0 if ONLY == "P2" else int(use.sum()); mu[:n0_] -= 0.5 * v[:n0_] * (JEN if os.environ.get("C3P_BASEBOX") else 1.0)
    r = yd - mu - MSHIFT; L = onp.linalg.cholesky(C / NSTACK + MERR); z = onp.linalg.solve(L, r)
    lp = 0.5 * z @ z + onp.sum(onp.log(onp.diag(L))) - 2 * onp.log(ph[2])       # flat in theta: density h^2 in phi
    if PR is not None:
        eta = onp.r_[ph[3:], x, a, e_] if K2 else onp.r_[ph[3:], x, a]; de = eta - (PRm + PRB @ (ph[:3] - PRp0)); lp += 0.5 * de @ PRCi @ de
    elif FREE:
        lp += 0.5 * onp.sum(((x - x0) / SD) ** 2) + 0.5 * ((a - 1.0) / SDa) ** 2
    if PGD5:                                           # 9.62: the physical prior on alpha, as the field chains
        lp += 0.5 * ((ph[3] - onp.log(0.1)) / 0.5) ** 2
    return lp


MJ_ = json.load(open(os.environ["C3P_MODERR"])) if os.environ.get("C3P_MODERR") else {}; MERR = onp.array(MJ_["M"]) if "M" in MJ_ else 0.0; MSHIFT = onp.array(MJ_["shift"]) if "shift" in MJ_ else 0.0     # 9.53: model-error covariance, does not shrink with volume
if os.environ.get("C3P_Y_NU"):                          # 9.63: the data's cb power converted to the model's total-matter convention, P -> P / (P_cb / P_tot)(k) (nu_effect_camb.py); P2 by the same factor
    _nu = onp.load(os.environ["C3P_Y_NU"]); _r = onp.interp(kc[use], _nu["k"], _nu["r_cb_tot"]); _nu0 = int(use.sum()); yd = yd.copy(); yd[:_nu0] -= onp.log(_r); yd[_nu0:] /= _r; log(f"[inf] C3P_Y_NU: P_cb / P_tot over the bins {onp.round(_r, 4)}")
if os.environ.get("C3P_EVALTRUTH"):                     # 9.52: the emulator's chi^2 at a closure mock's own truth: emulator error, independent of any chain
    q_ = onp.load(os.environ["C3P_BASEBOX"]); pt = onp.r_[q_["phi"], q_["eta"][:3]]; xt, at = q_["eta"][3:7], q_["eta"][7]; Ft = features(pt)[0]; ct = ctil(Ft @ bm, xt, at); Xt_ = (Ft @ bX).reshape(sh); Pt = onp.einsum("lbij,i,j->lb", Xt_, ct, ct); Ct, vt = cov_of(xt, at)
    if K2:
        Pt[0] += at ** 2 * q_["eta"][8] * (kc / 0.2) ** 2 * Xt_[0, :, K, K]
    mt = onp.concatenate([onp.log(Pt[0]), Pt[1]])[KEEP]; mt[:int(use.sum())] -= 0.5 * vt[:int(use.sum())] * JEN; rt = yd - mt; zt = rt / onp.sqrt(onp.diag(Ct) / NSTACK)
    json.dump(dict(chi2=float(NSTACK * rt @ onp.linalg.solve(Ct, rt)), dof=pd, z=zt.tolist(), r=rt.tolist(), phi=q_["phi"].tolist(), eta=q_["eta"].tolist()), open(os.environ["C3P_EVALTRUTH"], "w")); sys.exit(0)
if os.environ.get("C3P_PULLS"):                         # 7.57 g: the per-bin pulls of the data against the emulator at a FIXED theta (default the truth), (x, a[, e]) profiled under the chain's own priors
    from scipy.optimize import minimize
    pt = onp.array([OMT, onp.log(S8T), HT] + ([onp.log(float(os.environ.get("C3P_PULLS_ALPHA", 0.1)))] if PGD5 else []))
    if os.environ.get("C3P_PULLS_PHI"):
        pt = onp.array([float(v) for v in os.environ["C3P_PULLS_PHI"].split(",")])
    q0 = onp.r_[x0, 1.0] if not K2 else onp.r_[x0, 1.0, 0.0]
    fq = lambda q: neglnp(onp.r_[pt, q], None)
    best = None
    for q_start in (q0, q0 * onp.r_[onp.ones(NX), 1.2, onp.ones(int(K2))] if K2 else q0 * onp.r_[onp.ones(NX), 1.2]):
        r_ = minimize(fq, q_start, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-6, fatol=1e-8))
        if best is None or r_.fun < best.fun:
            best = r_
    q = best.x; x, a = q[:NX], q[NX]; e_ = q[NX + 1] if K2 else 0.0
    F = features(pt)[0]; Xb = (F @ bX).reshape(sh); mb = F @ bm; c_ = ctil(mb, x, a); Pm = onp.einsum("lbij,i,j->lb", Xb, c_, c_)
    if K2:
        Pm[0] += a ** 2 * e_ * (kc / 0.2) ** 2 * Xb[0, :, K, K]
    C, v = cov_of(x, a); n0 = int(use.sum()); mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KEEP]; mu[:n0] -= 0.5 * v[:n0]
    r = yd - mu - MSHIFT; Cf = C / NSTACK + MERR; sig = onp.sqrt(onp.diag(Cf)); z = r / sig; chi2 = float(r @ onp.linalg.solve(Cf, r))
    # the noise channel's own power, for the stochastic fraction of the model per bin
    Pn = a ** 2 * Xb[0, :, K, K]
    def mu_of(q_):                                     # the model vector at this theta as a function of the profiled (x, a[, e]), for the Jacobian the model-error builder needs
        x_, a_ = q_[:NX], q_[NX]; e2 = q_[NX + 1] if K2 else 0.0; c2 = ctil(mb, x_, a_); P2_ = onp.einsum("lbij,i,j->lb", Xb, c2, c2)
        if K2:
            P2_[0] += a_ ** 2 * e2 * (kc / 0.2) ** 2 * Xb[0, :, K, K]
        m_ = onp.concatenate([onp.log(P2_[0]), P2_[1]])[KEEP]; m_[:n0] -= 0.5 * v[:n0]; return m_
    J = onp.stack([(mu_of(q + h_ * onp.eye(len(q))[i]) - mu_of(q - h_ * onp.eye(len(q))[i])) / (2 * h_) for i, h_ in enumerate([1e-3] * len(q))], 1)
    out_ = dict(target=tgt, phi=pt.tolist(), x=x.tolist(), a=float(a), e=float(e_), x0=onp.asarray(x0).tolist(), chi2=chi2, dof=pd, neglnp=float(best.fun),
                nstack=int(NSTACK), C=Cf.tolist(), C1=C.tolist(), J=J.tolist(),
                chi2_diag_P0=float((z[:n0] ** 2).sum()), chi2_diag_P2=float((z[n0:] ** 2).sum()), k=kc[use].tolist(),
                z0=z[:n0].tolist(), z2=z[n0:].tolist(), r0=r[:n0].tolist(), r2=r[n0:].tolist(), sig0=sig[:n0].tolist(), sig2=sig[n0:].tolist(),
                dat_lnP0=yd[:n0].tolist(), mdl_lnP0=mu[:n0].tolist(), dat_P2=yd[n0:].tolist(), mdl_P2=mu[n0:].tolist(), P0_model=Pm[0][use].tolist(), P_noise=Pn[use].tolist())
    log(f"[pulls] {tgt} at phi {onp.round(pt, 4)}: profiled x {onp.round(x, 3)} (x0 {onp.round(onp.asarray(x0), 3)}), a {a:.3f}, e {e_:+.3f}; chi2 {chi2:.1f} / {pd} (diag P0 {out_['chi2_diag_P0']:.1f}, P2 {out_['chi2_diag_P2']:.1f})")
    log("[pulls] k      " + " ".join(f"{v:6.3f}" for v in kc[use]))
    log("[pulls] z(lnP0)" + " ".join(f"{v:+6.1f}" for v in z[:n0]))
    log("[pulls] r(lnP0)" + " ".join(f"{v:+6.3f}" for v in r[:n0]))
    log("[pulls] z(P2)  " + " ".join(f"{v:+6.1f}" for v in z[n0:]))
    log("[pulls] r(P2)/P0" + " ".join(f"{v:+6.3f}" for v in r[n0:] / Pm[0][use]))
    log("[pulls] noise/P0" + " ".join(f"{v:6.3f}" for v in Pn[use] / Pm[0][use]))
    json.dump(out_, open(os.environ["C3P_PULLS"], "w"), indent=1); sys.exit(0)
if os.environ.get("C3P_EMUMOCK"):                       # 9.53: closure with no sim-vs-emulator mismatch: the data ARE the emulator at the mock's truth plus noise from the likelihood's own covariance
    q_ = onp.load(os.environ["C3P_BASEBOX"]); pt = onp.r_[q_["phi"], q_["eta"][:3]]; xt, at = q_["eta"][3:7], q_["eta"][7]; Ft = features(pt)[0]; ct = ctil(Ft @ bm, xt, at); Xt_ = (Ft @ bX).reshape(sh); Pt = onp.einsum("lbij,i,j->lb", Xt_, ct, ct); Ct, vt = cov_of(xt, at)
    if K2:
        Pt[0] += at ** 2 * q_["eta"][8] * (kc / 0.2) ** 2 * Xt_[0, :, K, K]
    mt = onp.concatenate([onp.log(Pt[0]), Pt[1]])[KEEP]; mt[:int(use.sum())] -= 0.5 * vt[:int(use.sum())] * JEN; yd = mt + onp.linalg.cholesky(Ct / NSTACK) @ onp.random.default_rng(int.from_bytes(tgt.encode(), "little") % 2 ** 31 + 77).standard_normal(pd)
if os.environ.get("C3P_EVALCHAIN"):                     # 9.54: this likelihood + prior on another run's chain samples: does this run's own chain miss a better region?
    out_ = {}
    for f_ in os.environ["C3P_EVALCHAIN"].split(","):
        A_ = onp.load(f_); P_ = A_[:, A_.shape[1] // 3:].reshape(-1, A_.shape[-1]); P_ = P_[:: max(1, len(P_) // 500)]; nl = onp.array([neglnp(p_, None) for p_ in P_]); out_[f_.split("/")[-1]] = dict(mean=float(nl.mean()), min=float(nl.min()), sd=float(nl.std()), s8=float(onp.exp(P_[:, 1]).mean())); log(f"[evalchain] {f_.split('/')[-1]}: neglnp mean {nl.mean():.2f} min {nl.min():.2f} sd {nl.std():.2f}, sigma_8 {onp.exp(P_[:, 1]).mean():.3f}")
    sys.exit(0)
WARM = onp.concatenate([(lambda A_: A_[:, A_.shape[1] // 3:].reshape(-1, A_.shape[-1]))(onp.load(f_)) for f_ in os.environ["C3P_WARM"].split(",")]) if os.environ.get("C3P_WARM") else None
C0 = cov_of(x0, 1.0); NS = int(os.environ.get("C3P_NS", 30000)); ND = (DIM + NX + 1 + int(K2)) if FREE else DIM; chains = []
starts = ((0.25, onp.log(0.78), 0.62), (0.40, onp.log(0.85), 0.75), (0.32, onp.log(0.80), 0.68), (0.30, onp.log(0.88), 0.80))
if PGD5:
    starts = tuple(st + (onp.log(v_),) for st, v_ in zip(starts, (0.06, 0.16, 0.1, 0.08)))
if VIR5:
    starts = tuple(st + v_ for st, v_ in zip(starts, ((0.5, 0.8), (0.7, 0.95), (0.6, 0.7), (0.55, 0.9))))
if FOG6:                                                # the mixture, a conditional kernel, in between
    starts = tuple(st[:2] + (0.67 + 0.02 * (k_ - 1.5),) + fg for k_, (st, fg) in enumerate(zip(starts, ((onp.log(7.5), 0.05, 0.3), (onp.log(2.5), 1.6, 0.95), (onp.log(5.0), 0.8, 0.6), (onp.log(3.0), 1.2, 0.8)))))
for k, st in enumerate(starts):
    rng = onp.random.default_rng(int.from_bytes(tgt.encode(), "little") % 2 ** 31 + k); x = (onp.r_[st, x0, 1.0, 0.0] if K2 else onp.r_[st, x0, 1.0]) if FREE else onp.array(st)
    if PR is not None and WARM is None and os.environ.get("C3P_START_PRIOR"):      # 9.53: start (kernel, x, a, e) from a prior draw at the chain's phi: with all chains at (x0, 1, 0) R-hat cannot see an incomplete walk along the (a, e) ridge
        Lp_ = onp.linalg.cholesky(onp.array(PR["cov"]))
        for _ in range(200):
            y_ = onp.r_[st[:3], PRm + PRB @ (onp.array(st[:3]) - PRp0) + Lp_ @ rng.standard_normal(len(PRm))]
            if onp.isfinite(neglnp(y_, None)):
                x = y_; break
    if WARM is not None:                                # 9.53: a stack starts from a draw of its own boxes' posterior, with their covariance / volume ratio: 30000 steps from (a, e) = (1, 0) never reach the ridge at N_eff 256
        x = WARM[rng.integers(len(WARM))]
    cd = None if FREE else C0; f = neglnp(x, cd); C = onp.diag(onp.r_[0.01, 0.005, 0.01, 0.02 * onp.ones(ND - 3)] ** 2) if WARM is None else onp.cov(WARM.T) * 2.38 ** 2 / ND * float(os.environ.get("C3P_WARM_SHRINK", 0.25)); out = onp.empty((NS, ND)); acc = 0
    for t in range(NS):
        if t > 1500 and t % 300 == 0:
            C = onp.cov(out[t // 2:t].T) * 2.38 ** 2 / ND + 1e-12 * onp.eye(ND)
        y = x + rng.multivariate_normal(onp.zeros(ND), C); fy = neglnp(y, cd)
        if onp.log(rng.uniform()) < f - fy:
            x, f = y, fy; acc += 1
        out[t] = x
    chains.append(out)
    log(f"[inf] {tgt} chain {k}: acc {acc / NS:.2f}, Om {out[NS // 3:, 0].mean():.4f} s8 {onp.exp(out[NS // 3:, 1]).mean():.4f} h {out[NS // 3:, 2].mean():.4f}  ({time.time() - t0:.0f}s)")
A = onp.array(chains); P = A[:, NS // 3:]; flat = P.reshape(-1, ND); Fp = features(flat[:, :DIM]); lnA = Fp @ bA
Om, s8, h = flat[:, 0], onp.exp(flat[:, 1]), flat[:, 2]; wm = Om * h ** 2
w_ = P[:, :, 0].mean(1); n_ = P.shape[1]; Bv = n_ * w_.var(ddof=1); Wv = P[:, :, 0].var(1, ddof=1).mean(); rhat = float(onp.sqrt(((n_ - 1) / n_ * Wv + Bv / n_) / Wv))
ep = 0.02; edge = {nm: float(onp.mean((flat[:, i] < LO[i] + ep * (HI - LO)[i]) | (flat[:, i] > HI[i] - ep * (HI - LO)[i]))) for i, nm in enumerate((("Om", "lns8", "h", "ln_alpha") if PGD5 else ("Om", "lns8", "h", "alpha", "fs") if VIR5 else ("Om", "lns8", "h", "lnsp", "beta", "fs"))[:DIM])}
res = dict(target=tgt, free=FREE, kcut=KCUT, rhat_Om=rhat, chain_means_Om=w_.tolist(), edge_frac=edge, near=int(near.sum()))
for nm, v in (("Om", Om), ("s8", s8), ("h", h), ("omega_m", wm), ("lnA", lnA), ("S8", s8 * onp.sqrt(Om / 0.3))):
    res[nm] = [float(v.mean()), float(v.std())]
res["corr"] = onp.corrcoef(onp.stack([Om, s8, h])).tolist()
fs_ = onp.array([neglnp(p_, None if FREE else C0) for p_ in flat[::max(1, len(flat) // 400)]]); pb = flat[::max(1, len(flat) // 400)][onp.argmin(fs_)]
xb, ab = (pb[DIM:DIM + NX], pb[DIM + NX]) if FREE else (x0, 1.0); Fb = features(pb[:DIM])[0]; cb = ctil(Fb @ bm, xb, ab); Xb_ = (Fb @ bX).reshape(sh); Pb = onp.einsum("lbij,i,j->lb", Xb_, cb, cb); Cb, vb = cov_of(xb, ab)
if K2:
    Pb[0] += ab ** 2 * pb[DIM + NX + 1] * (kc / 0.2) ** 2 * Xb_[0, :, K, K]; res["e"] = [float(flat[:, DIM + NX + 1].mean()), float(flat[:, DIM + NX + 1].std())]
mub = onp.concatenate([onp.log(Pb[0]), Pb[1]])[KEEP]; n0b_ = 0 if ONLY == "P2" else int(use.sum()); mub[:n0b_] -= 0.5 * vb[:n0b_] * (JEN if os.environ.get("C3P_BASEBOX") else 1.0); rb = yd - mub - MSHIFT; res["chi2_best"] = float(rb @ onp.linalg.solve(Cb / NSTACK + MERR, rb)); res["dof"] = pd; res["n_stack"] = NSTACK
if FREE:
    res["x"] = [flat[:, DIM:DIM + NX].mean(0).tolist(), flat[:, DIM:DIM + NX].std(0).tolist()]; res["a"] = [float(flat[:, DIM + NX].mean()), float(flat[:, DIM + NX].std())]
if PGD5:
    res["ln_alpha"] = [float(flat[:, 3].mean()), float(flat[:, 3].std())]; res["alpha"] = [float(onp.exp(flat[:, 3]).mean()), float(onp.exp(flat[:, 3]).std())]
if VIR5:
    res["alpha"] = [float(flat[:, 3].mean()), float(flat[:, 3].std())]; res["f_s"] = [float(flat[:, 4].mean()), float(flat[:, 4].std())]
if FOG6:
    res["sigma_p"] = [float(onp.exp(flat[:, 3]).mean()), float(onp.exp(flat[:, 3]).std())]; res["beta"] = [float(flat[:, 4].mean()), float(flat[:, 4].std())]; res["f_s"] = [float(flat[:, 5].mean()), float(flat[:, 5].std())]
Path(f"/global/u1/c/cjacobus/LocalPM/results/cosmo3_pk{OUT.name[len('cosmo3_pk_sat'):]}{os.environ.get('C3P_SUFFIX', '')}_{tgt}_{'free' if FREE else 'held'}_k{KCUT:g}.json").write_text(json.dumps(res, indent=1))
onp.save(OUT / f"chains{os.environ.get('C3P_SUFFIX', '')}_{tgt}_{'free' if FREE else 'held'}_k{KCUT:g}.npy", A[:, ::10])
log(f"[inf] {tgt} {'FREE' if FREE else 'HELD'} k_max {KCUT}: Om {res['Om'][0]:.4f} +- {res['Om'][1]:.4f}, s8 {res['s8'][0]:.4f} +- {res['s8'][1]:.4f}, h {res['h'][0]:.4f} +- {res['h'][1]:.4f}, omega_m {res['omega_m'][0]:.4f} +- {res['omega_m'][1]:.4f}, lnA {res['lnA'][0]:.3f} +- {res['lnA'][1]:.3f}; R-hat(Om) {rhat:.3f}, chains {onp.round(w_, 3)}; edge {edge}  ({time.time() - t0:.0f}s)")
