"""SAMPLING_RESULTS 9.72 (user, 2026-11-03: "step back and ensure the forward and sampler are correct. Run a fixed-phase field-level and
P(k) only non-RSD inference on abacus and self-mock using Dark Matter density field only").

theta = (omega_m, ln 1e10 A_s, h) with n_s, omega_b held, CAMB linear spectrum (cosmo3.Theta3, C3_CAMB), the production periodic
split forward (omega_hmc_open OM_FORWARD=split: 2LPT at a = 0.1 + 12 BullFrog steps, multigrid long range + Gaussian-sum short range,
CIC) at a = 1/1.2, REAL space, the CIC matter density of the 256^3 particles on the 256^3 mesh. No tracer, no RSD, no bias.
FIXED phases: delta_L(theta) = irfft(rfft(s) * S_k(theta)) with s the box's own whitened true phases (the same s as every ph3001 data
file), so the only free quantities are theta.

Data:
  abacus: Abacus ph3001's own z = 0.2 matter, subsample A (halo + field, 3% of 1728^3), CIC on the same mesh with the same deposit.
  mock:   the forward at the true theta on the same phases + Gaussian noise of power N(k) (seed 5).
Noise / model error N(k): the shell power of (Abacus - forward(true theta)) at fixed phases, i.e. the forward's total error against
Abacus (incl. the subsample's shot noise V/N_sub ~ 0.8). Calibrated at the truth: a diagnostic of whether that error is degenerate
with theta, not a truth-free noise model. The mock uses the same N(k), so the mock tests the sampler and the likelihood code exactly.

Likelihoods (both on |k| <= KMAX, hard cut):
  field: U = 1/2 sum_k w_k |d_k - m_k(theta)|^2 / (N(k) N^6 / V)                 (rfft weights w = 1, 2: the exact real-field sum)
  pk:    U = 1/2 sum_b (P_d,b - P_m,b(theta) - N_b)^2 / Var_b,  Var_b = (2 P_m,b N_b + N_b^2) / n_b,  n_b = (sum_b w) / 2 complex modes,
         P_m,b at the true theta (fixed covariance). The exact mean and variance of the fixed-phase bandpower under the field model.
Sampler: adaptive random-walk Metropolis on theta (as cosmo3.py fixed), proposal from the finite-difference Hessian of U at the start,
then the chain's own covariance; flat prior inside the CAMB table (omega_m 0.085-0.235, h 0.54-0.86). The FD Hessian is also the
Laplace check of the chain's widths.

    python cosmo3_dm_fixed.py prep                       -> $R/cosmo3_dm/data_ph3001.npz, results/cosmo3_dm_prep.json
    DM_DATA=abacus|mock DM_LIK=field|pk DM_KMAX=0.4 python cosmo3_dm_fixed.py run   -> results/cosmo3_dm_{data}_{lik}_k{kmax}.{npz,json}
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import cosmo3 as C3                                    # noqa: E402

M = C3.M; log = M.log
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm"); R.mkdir(exist_ok=True)
RESD = Path(__file__).resolve().parents[1] / "results"
PH = os.environ.get("DM_PH", "3001")
SET = os.environ.get("DM_SET", "")                     # 9.74: a variant tag on every data / chain / record file ("" = 9.72's)
S_FILE = os.environ.get("DM_S_FILE", f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph{PH}_sat_camb.npz")
RES, BOX, DX = M.RES, M.BOX, M.DX
assert M.FWD == "split" and M.NC == RES and M.A_END != 1.0 and os.environ.get("C3_CAMB"), "needs the periodic split forward at z = 0.2 with CAMB"
t0 = time.time()

T3 = C3.Theta3()
nbody, lpt2 = M.make_split_nbody()
km = M.kgrid(); kf = 2 * onp.pi / BOX
W = onp.full(km.shape[-1], 2.0); W[0] = 1.0
if RES % 2 == 0:
    W[-1] = 1.0
W = onp.broadcast_to(W, km.shape)
NORM = BOX ** 3 / RES ** 6                              # raw |F|^2 -> power


def matter(s, th):
    """1 + delta of the CIC matter density, real space, z = A_END, at whitened phases s and theta."""
    Sv, _vf, tb = T3.pack(th)
    dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3)
    x, _pi = nbody(*lpt2(dL), tb)
    return M.deposit_plain(jnp.mod(x, BOX), jnp.ones((RES ** 3, 1)), RES, BOX, worder=2)


matter_j = jax.jit(matter)


def shells(F2, kmax, width=2):
    """bin edges [0.5 kf, 2.5 kf), ... (width kf units) up to kmax; returns centres, weighted mean of F2 * NORM, weight sums."""
    edges = kf * onp.arange(0.5, kmax / kf + 0.5 + 1e-9, width)
    edges = edges[edges <= kmax + 1e-12]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (km >= a) & (km < b)
        out.append((0.5 * (a + b), float((W[m] * F2[m]).sum() / W[m].sum()) * NORM, float(W[m].sum())))
    return onp.array(out)


def stats(f):
    d = f - 1.0
    return dict(sigma=float(d.std()), skew=float(((d - d.mean()) ** 3).mean() / d.std() ** 3), max=float(d.max()), frac10=float((d > 10).mean()))


if MODE == "phases":
    # 9.74: the whitened true phases with the EXACT Abacus normalisation: delta_L (our z = 0 convention) = IC(z = 99) x D_aba(1/1.2) / D_aba(0.01)
    # x D_ours(1) / D_ours(1/1.2), so that our forward's linear growth to a = 1/1.2 lands on Abacus's own linear cb field there (Abacus's
    # growth: clustering fraction 0.99549, no radiation; abacus_growth_check.py reproduces its header to 1e-7), whitened against the
    # CB spectrum of the C3_CAMB table at the true theta. Replaces the 9.43 fudge (IC x D_ours(1)/D_ours(0.01) / 1.0177, whitened vs P_tot).
    import abacus_tracer_validation as AV
    import abacus_growth_check as GC
    a = onp.array([0.01, M.A_END, 1.0]); Da = GC.D_abacus(a); Do = GC.D_ours(a)
    fac = (Da[1] / Da[0]) * (Do[2] / Do[1]); log(f"[phases] growth: Abacus D(a_end)/D(0.01) {Da[1] / Da[0]:.5f}, ours {Do[1] / Do[0]:.5f}; IC -> delta_L factor {fac:.5f} "
                                               f"(= D_ours(1)/D_ours(0.01) / {(Do[2] / Do[0]) / fac:.6f}; the old fudge divided by 1.0177)")
    dL = AV.load_ic(PH) * fac
    th0 = T3.theta_of(M.OM_TRUE); Sv = onp.asarray(T3.pack(jnp.asarray(th0))[0])
    F = onp.fft.rfftn(dL); s_ = onp.fft.irfftn(onp.where(Sv > 0, F / onp.where(Sv > 0, Sv, 1.0), 0.0), s=(RES,) * 3)
    log(f"[phases] whitened s: mean {s_.mean():+.2e}, std {s_.std():.5f} (unit = the spectrum matches the IC's power), kurtosis {((s_ - s_.mean()) ** 4).mean() / s_.var() ** 2 - 3:+.4f}")
    onp.savez(R / f"s_ph{PH}{SET}.npz", s=s_, fac=fac, th0=th0); log(f"[phases] -> {R / f's_ph{PH}{SET}.npz'}"); sys.exit(0)

BANDS = onp.array([float(v) for v in os.environ.get("DM_BANDS", "0,0.1,0.15,0.2,0.25,0.3,0.35,0.4").split(",")])
FD_H = onp.array([float(v) for v in os.environ.get("DM_FD", "0.0005,0.005,0.002").split(",")])


def band_templates(s_, th0_, Tsh, lab_):
    """9.79: T * d m / d theta_i at theta0 (central FD), rfft, as a (3,) list of complex arrays (T per shell, 1 outside the shells)."""
    Tm_ = onp.where(lab_ >= 0, Tsh[onp.maximum(lab_, 0)], 1.0); out = []
    for i in range(3):
        e = onp.eye(3)[i] * FD_H[i]
        out.append(Tm_ * (onp.fft.rfftn(onp.asarray(matter_j(s_, jnp.asarray(th0_ + e)))) - onp.fft.rfftn(onp.asarray(matter_j(s_, jnp.asarray(th0_ - e))))) / (2 * FD_H[i]))
    return out


if MODE == "bandcal":
    # 9.79: per box (DM_PH, its T from DM_TFIELD -- leave-one-out for train boxes) and per k band b (DM_BANDS), the parameter shift the band's
    # post-T residual induces on its own, beta_b = G_b^-1 g_b (G_b = t_b' N^-1 t_b, g_b = t_b' N^-1 (d - T m0)), and G_b^-1 (the noise-only
    # covariance of beta_b). -> $R/cosmo3_dm/bandcal_ph{PH}.npz
    Z = onp.load(R / f"data_ph{PH}{SET}.npz"); s = jnp.asarray(Z["s"]); th0 = onp.asarray(Z["th0"]); Zt = onp.load(os.environ["DM_TFIELD"])
    kt = onp.asarray(Zt["k"]); e2 = kf * onp.arange(0.5, kt[-1] / kf + 1.5 + 1e-9, 2)[: len(kt) + 1]; lab = onp.full(km.shape, -1)
    for i, (a, b) in enumerate(zip(e2[:-1], e2[1:])):
        lab[(km >= a) & (km < b)] = i
    Tsh, Nsh = onp.asarray(Zt["T"]), onp.asarray(Zt["N"]); wN = onp.where(lab >= 0, W * NORM / Nsh[onp.maximum(lab, 0)], 0.0)
    t = band_templates(s, th0, Tsh, lab); Tm = onp.where(lab >= 0, Tsh[onp.maximum(lab, 0)], 1.0)
    r_ = onp.fft.rfftn(Z["abacus"] - 1.0) - Tm * onp.fft.rfftn(Z["model0"] - 1.0)
    beta, Ginv = [], []
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        m_ = (km >= a) & (km < b) & (lab >= 0); w_ = wN[m_]
        G = onp.array([[float((w_ * (t[i][m_].conj() * t[j][m_]).real).sum()) for j in range(3)] for i in range(3)]); g = onp.array([float((w_ * (t[i][m_].conj() * r_[m_]).real).sum()) for i in range(3)])
        Gi = onp.linalg.inv(G); beta.append(Gi @ g); Ginv.append(Gi)
        log(f"[bandcal] ph{PH} band {a:.2f}-{b:.2f}: beta / sqrt(G^-1) " + " ".join(f"{v:+.2f}" for v in (Gi @ g) / onp.sqrt(onp.diag(Gi))))
    onp.savez(R / f"bandcal{os.environ.get('DM_BCSUF', '')}_ph{PH}.npz", bands=BANDS, beta=onp.array(beta), Ginv=onp.array(Ginv)); log(f"[bandcal] -> bandcal_ph{PH}.npz  ({time.time() - t0:.0f}s)")
    # 9.80 JOINT calibration: the band shifts estimated exactly as the likelihood sees them -- together with the per-shell T-error columns
    # (B_j m0, prior C = the run's marginalised T covariance) on the shells <= K, for each K in DM_BANDCAL_K. beta = band part of
    # (G + blockdiag(C^-1, 0))^-1 g; its noise covariance M G M (M = that inverse). -> bandcalj{SUF}_k{K}_ph{PH}.npz (beta, Nfull)
    F0 = onp.fft.rfftn(Z["model0"] - 1.0); lam = float(os.environ.get("DM_TCOV_SHRINK", 0.2)); nt = int(Zt["n_train"])
    for K in [float(v) for v in os.environ.get("DM_BANDCAL_K", "0.3,0.4").split(",")]:
        nbk = int((0.5 * (e2[:-1] + e2[1:]) <= K + 1e-9).sum()); nbk = int(((e2[1:] <= K + 1e-12)).sum())
        A0 = onp.array([(wN * abs(F0) ** 2)[lab == i].sum() for i in range(nbk)]); S_ = onp.asarray(Zt["S"])[:nbk, :nbk]; S_ = (1 - lam) * S_ + lam * onp.diag(onp.diag(S_))
        ev, V = onp.linalg.eigh(S_ - onp.diag(1.0 / A0)); Cf = (V * onp.maximum(ev, 0.0)) @ V.T + S_ / nt
        bk = [(a, b) for a, b in zip(BANDS[:-1], BANDS[1:]) if b <= K + 1e-9]; inK = (lab >= 0) & (lab < nbk)
        cols = [onp.where(lab == j, F0, 0.0) for j in range(nbk)] + [onp.where((km >= a) & (km < b) & inK, t[i], 0.0) for a, b in bk for i in range(3)]
        nc = len(cols); G = onp.zeros((nc, nc)); g = onp.zeros(nc); rr = onp.where(inK, r_, 0.0)
        for p_ in range(nc):
            g[p_] = float((wN * (cols[p_].conj() * rr).real).sum())
            for q_ in range(p_, nc):
                G[p_, q_] = G[q_, p_] = float((wN * (cols[p_].conj() * cols[q_]).real).sum())
        P = onp.zeros((nc, nc)); P[:nbk, :nbk] = onp.linalg.inv(Cf); Mi = onp.linalg.inv(G + P); est = Mi @ g; Nn = Mi @ G @ Mi
        bj = est[nbk:].reshape(-1, 3); Nf = Nn[nbk:, nbk:]
        log(f"[bandcal] JOINT k<={K}: beta / sd(noise) " + " | ".join(" ".join(f"{v:+.2f}" for v in bj[i] / onp.sqrt(onp.diag(Nf)[3 * i:3 * i + 3])) for i in range(len(bk))))
        onp.savez(R / f"bandcalj{os.environ.get('DM_BCSUF', '')}_k{K:g}_ph{PH}.npz", bands=onp.array([bk[0][0]] + [b for a, b in bk]), beta=bj, Nfull=Nf, K=K)
    sys.exit(0)

if MODE == "tref":
    # 9.74: fixed-phase matter bandpowers (width 2 k_f, k <= 0.6) at a 7-point theta design (the truth, +-1 step per parameter;
    # DM_STEP "d_omega_m,d_lnA,d_h") for THIS forward (OM_RES, OM_MF, OM_NP) on the phases s_ph{PH}{SET}.npz (whitened at this RES):
    # the ingredients of the cosmology-dependent transfer function T^2(k; theta) = T0^2(k) R(k; theta) / R(k; theta0), R = P_ref / P_prod.
    s = jnp.asarray(onp.load(R / f"s_ph{PH}{SET}.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE)
    st = onp.array([float(v) for v in os.environ.get("DM_STEP", "0.015,0.15,0.04").split(",")])
    TH = onp.array([th0] + [th0 + sg * st[i] * onp.eye(3)[i] for i in range(3) for sg in (-1, 1)])
    DEP = int(os.environ.get("DM_DEP_RES", RES))     # deposit on the DATA's mesh (256) so the CIC window cancels in R = P_ref / P_prod
    k1d = 2 * onp.pi * onp.fft.fftfreq(DEP, BOX / DEP); kzd = 2 * onp.pi * onp.fft.rfftfreq(DEP, BOX / DEP)
    kmd = onp.sqrt(k1d[:, None, None] ** 2 + k1d[None, :, None] ** 2 + kzd[None, None, :] ** 2); Wd = onp.full(kmd.shape[-1], 2.0); Wd[0] = 1.0; Wd[-1] = 1.0; Wd = onp.broadcast_to(Wd, kmd.shape)

    @jax.jit
    def mdep(th):
        Sv, _vf, tb = T3.pack(th); dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3); x, _pi = nbody(*lpt2(dL), tb)
        return M.deposit_plain(jnp.mod(x, BOX), jnp.full((RES ** 3, 1), (DEP / RES) ** 3), DEP, BOX, worder=2)

    def shd(F2):
        e = kf * onp.arange(0.5, 0.6 / kf + 0.5 + 1e-9, 2); e = e[e <= 0.6 + 1e-12]
        return onp.array([(0.5 * (a + b_), float((Wd[m] * F2[m]).sum() / Wd[m].sum()) * BOX ** 3 / DEP ** 6) for a, b_ in zip(e[:-1], e[1:]) for m in [(kmd >= a) & (kmd < b_)]])
    out = []
    for t_ in TH:
        F = onp.fft.rfftn(onp.asarray(mdep(jnp.asarray(t_))) - 1.0); b = shd(abs(F) ** 2); out.append(b[:, 1])
        log(f"[tref] theta {onp.round(t_, 4)}: P at k {b[3, 0]:.3f} / {b[-1, 0]:.3f} = {b[3, 1]:.1f} / {b[-1, 1]:.2f}  ({time.time() - t0:.0f}s)")
    fn = R / f"tref_ph{PH}{SET}_r{RES}_mf{os.environ.get('OM_MF', '1')}_np{M.SPLIT_NP}.npz"
    onp.savez(fn, k=b[:, 0], P=onp.array(out), theta=TH, step=st); log(f"[tref] -> {fn}"); sys.exit(0)

if MODE == "prep":
    from abacusnbody.data.read_abacus import read_asdf
    base = Path(f"/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/AbacusSummit_small_c000_ph{PH}/halos/z0.200")
    th0 = T3.theta_of(M.OM_TRUE)
    s = jnp.asarray(onp.load(S_FILE)["s"])
    # Abacus matter on the forward's own deposit, in chunks of particles
    G = jnp.zeros((RES,) * 3); ntot = 0
    for sub in ("halo_rv_A", "field_rv_A"):
        for fn in sorted((base / sub).glob("*.asdf")):
            p = onp.asarray(read_asdf(str(fn), load=["pos"], verbose=False)["pos"], onp.float64)
            p = (p + 0.5 * BOX) % BOX; ntot += len(p)
            for i in range(0, len(p), 1 << 23):
                q = jnp.asarray(p[i:i + (1 << 23)])
                G = G + M.deposit_plain(q, jnp.ones((len(q), 1)), RES, BOX, worder=2)
    A = onp.asarray(G) / (ntot / RES ** 3)
    log(f"[prep] Abacus ph{PH} z=0.2 subsample A: {ntot} particles ({ntot / 1728 ** 3:.4f} of 1728^3), shot noise V/N {BOX ** 3 / ntot:.3f} (Mpc/h)^3  ({time.time() - t0:.0f}s)")
    m0 = onp.asarray(matter_j(s, jnp.asarray(th0)))
    from hyppm import calibration
    dL = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(s) * T3.pack(jnp.asarray(th0))[0], s=(RES,) * 3))
    s8, s8e = float(calibration.sigma_R(dL, BOX, 8.0)), float(calibration.expected_sigma_R(M.pack(M.OM_TRUE)["P"], BOX, 8.0))
    sa, sm = stats(A), stats(m0)
    log(f"[prep] ABSOLUTE CHECK: sigma_8(delta_L at the true theta, z=0) {s8:.4f} vs the table's band-limited expected {s8e:.4f}; derived sigma_8(theta0) "
        f"{float(T3.jit_s8(jnp.asarray(th0))):.4f}")
    log(f"[prep] ABSOLUTE CHECK evolved z=0.2 matter, Abacus: sigma {sa['sigma']:.3f} skew {sa['skew']:+.2f} max {sa['max']:.0f} frac(>10) {sa['frac10']:.4f}; "
        f"forward: sigma {sm['sigma']:.3f} skew {sm['skew']:+.2f} max {sm['max']:.0f} frac(>10) {sm['frac10']:.4f}")
    assert sa["skew"] > 3 and sm["skew"] > 3 and abs(s8 / s8e - 1) < 0.05
    FA, FM = onp.fft.rfftn(A - 1.0), onp.fft.rfftn(m0 - 1.0); FE = FA - FM
    bA = shells(abs(FA) ** 2, 1.2); bM = shells(abs(FM) ** 2, 1.2); bE = shells(abs(FE) ** 2, 1.2); bX = shells((FA * FM.conj()).real, 1.2)
    k = bA[:, 0]; PA, PM, PE, PX = bA[:, 1], bM[:, 1], bE[:, 1], bX[:, 1]; r = PX / onp.sqrt(PA * PM)
    log("[prep] forward(true theta, true phases) vs Abacus matter, per shell:")
    log("   k      P_aba      P_fwd/P_aba  r        1-r       P_err      P_err/P_aba")
    for i in range(len(k)):
        if i < 12 or i % 4 == 0:
            log(f"   {k[i]:.3f}  {PA[i]:9.1f}  {PM[i] / PA[i]:.4f}      {r[i]:.5f}  {1 - r[i]:.2e}  {PE[i]:9.2f}  {PE[i] / PA[i]:.2e}")
    # mock: forward(true) + noise of power N(k) = P_err (interpolated in k), seed 5
    Nk = onp.interp(km, k, PE)
    wn = onp.fft.rfftn(onp.random.default_rng(5).standard_normal((RES,) * 3)) * onp.sqrt(Nk * RES ** 3 / BOX ** 3)
    mock = m0 + onp.fft.irfftn(wn, s=(RES,) * 3)
    onp.savez(R / f"data_ph{PH}{SET}.npz", abacus=A, mock=mock, model0=m0, s=onp.asarray(s), th0=th0, k=k, P_err=PE, P_aba=PA, P_fwd=PM, r=r, ntot=ntot)
    (RESD / f"cosmo3_dm_prep_ph{PH}{SET}.json").write_text(json.dumps(dict(ph=PH, ntot=ntot, sigma8_lin=s8, sigma8_expected=s8e, abacus=sa, forward=sm,
        k=k.tolist(), P_aba=PA.tolist(), P_fwd=PM.tolist(), P_err=PE.tolist(), r=r.tolist()), indent=1))
    log(f"[prep] -> {R / f'data_ph{PH}{SET}.npz'}  ({time.time() - t0:.0f}s)"); sys.exit(0)

if MODE == "diag":
    # 9.73: which fix closes the forward's matter deficit against Abacus at the true phases and theta? For the dynamics set by the env
    # (OM_NP, OM_A_INI) and PGD displacements x' = x - alpha grad[O_l O_s phi(delta)] (DM_PGD = "alpha,...", band DM_PGD_KL / DM_PGD_KS;
    # diagnostic FFT form of hyppm.gravity.pgd), per shell: P_fwd / P_aba, 1 - r, and the residual power a PERFECT fixed transfer function
    # T(k) = P_x / P_fwd would leave, P_aba (1 - r^2), as a fraction of the actual residual P_err. Abacus field from the prep file.
    from hyppm.paint_gather import gather_multi
    Z = onp.load(R / f"data_ph{PH}{SET}.npz"); s = jnp.asarray(Z["s"]); th0 = jnp.asarray(Z["th0"]); FA = onp.fft.rfftn(Z["abacus"] - 1.0)
    KL, KS = float(os.environ.get("DM_PGD_KL", 0.35)), float(os.environ.get("DM_PGD_KS", 1.6))
    k1 = jnp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = jnp.fft.rfftfreq(RES, 1.0 / RES) * kf; k2 = jnp.asarray(km ** 2); k2s = jnp.where(k2 > 0, k2, 1.0)
    filt = jnp.where(k2 > 0, -jnp.exp(-KL ** 2 / k2s - k2s ** 2 / KS ** 4) / k2s, 0.0)

    @jax.jit
    def fields(alpha):
        Sv, _vf, tb = T3.pack(th0)
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3)
        x, _pi = nbody(*lpt2(dL), tb); x = jnp.mod(x, BOX)
        dens = M.deposit_plain(x, jnp.ones((RES ** 3, 1)), RES, BOX, worder=2)
        phik = jnp.fft.rfftn(dens - 1.0) * filt
        G = jnp.stack([jnp.fft.irfftn(1j * kj * phik, s=(RES,) * 3) for kj in (k1[:, None, None], k1[None, :, None], k3[None, None, :])])
        x2 = jnp.mod(x - alpha * gather_multi(G, x, RES, BOX, order=2), BOX)
        return M.deposit_plain(x2, jnp.ones((RES ** 3, 1)), RES, BOX, worder=2)

    KB = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    log(f"[diag] NP {M.SPLIT_NP} a_ini {M.SPLIT_AINI} PGD band ({KL}, {KS}); shells at k = " + " ".join(f"{v:.2f}" for v in KB))
    out = {}
    for al in [float(v) for v in os.environ.get("DM_PGD", "0").split(",")]:
        FM = onp.fft.rfftn(onp.asarray(fields(al)) - 1.0)
        bA, bM, bX, bE = (shells(q, 0.6, 1) for q in (abs(FA) ** 2, abs(FM) ** 2, (FA * FM.conj()).real, abs(FA - FM) ** 2))
        k = bA[:, 0]; ix = [int(onp.argmin(abs(k - v))) for v in KB]
        ratio = bM[:, 1] / bA[:, 1]; r = bX[:, 1] / onp.sqrt(bA[:, 1] * bM[:, 1]); fT = bA[:, 1] * (1 - r ** 2) / bE[:, 1]
        log(f"[diag] alpha {al:<5g} P_fwd/P_aba " + " ".join(f"{ratio[i]:.4f}" for i in ix))
        log(f"[diag]            1 - r      " + " ".join(f"{1 - r[i]:.1e}" for i in ix))
        log(f"[diag]            T(k) leaves" + " ".join(f" {fT[i]:.3f} " for i in ix) + " of P_err")
        out[f"{al:g}"] = dict(k=k.tolist(), ratio=ratio.tolist(), one_minus_r=(1 - r).tolist(), Tk_leaves=fT.tolist())
    (RESD / f"cosmo3_dm_diag{SET}_np{M.SPLIT_NP}_a{M.SPLIT_AINI:g}_kl{KL:g}.json").write_text(json.dumps(out, indent=1)); sys.exit(0)

GAL = os.environ.get("OM_TRACER_GAL", "")              # 9.81: galaxy mode (heft | s3): the bias channels of omega_hmc_open's own forward
if GAL:
    M.make_model(M.pack(M.OM_TRUE)); GCH = M.GALAXY_CH; SPF = M.SPLIT_FIXED
    BMU, BSD = onp.asarray(M.BM_MU)[M.BM_FREE], onp.asarray(M.BM_SD)[M.BM_FREE]; KF = len(M.BM_FREE)
    def GDATA(P_):
        f_ = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph{P_}_sat_camb.npz")
        return onp.load(f_ if f_.exists() else R / f"galdata_sat_ph{P_}.npz")["data"]       # 9.81: abacus_hod_sat_only.py for the new phases

    def gal_parts(s_, th, data_):
        """(free channels, data minus the held part) at theta, rfft'd: the model is fixed(theta) + sum x_c Gf_c(theta)."""
        Sv, vf, tb = T3.pack(jnp.asarray(th)); G = GCH(s_, Sv, vf, tb); Gf, dd = SPF(G, jnp.asarray(data_))
        return onp.fft.rfftn(onp.asarray(Gf), axes=(1, 2, 3)), onp.fft.rfftn(onp.asarray(dd))

    def gal_fit(Gk, dk, wN_):
        """posterior mean of the free coefficients under the prior, Fourier-weighted."""
        A = onp.array([[float((wN_ * (Gk[i].conj() * Gk[j]).real).sum()) for j in range(KF)] for i in range(KF)]); b = onp.array([float((wN_ * (Gk[i].conj() * dk).real).sum()) for i in range(KF)])
        return onp.linalg.solve(A + onp.diag(1 / BSD ** 2), b + BMU / BSD ** 2)


def shell_lab(kmax):
    e = kf * onp.arange(0.5, kmax / kf + 0.5 + 1e-9, 2); e = e[e <= kmax + 1e-12]; lab_ = onp.full(km.shape, -1)
    for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
        lab_[(km >= a) & (km < b)] = i
    return e, lab_


if MODE == "galprep":
    # 9.81 pass 1, per box: coefficients fitted at the truth (white weights to k 0.4, then the box's own shell noise), the post-fit residual's
    # shell power (-> the noise N(k) of the train boxes) -> $R/cosmo3_dm/galprep_{GAL}{SET}_ph{PH}.npz
    s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); e, lab = shell_lab(0.6)
    Gk, dk = gal_parts(s, th0, GDATA(PH)); wN = onp.where((lab >= 0) & (km <= 0.4), W, 0.0)
    for it in range(2):
        x = gal_fit(Gk, dk, wN); rk = dk - onp.tensordot(x, Gk, 1)
        Ns = onp.array([float((W * abs(rk) ** 2)[lab == i].sum() / W[lab == i].sum()) * NORM for i in range(len(e) - 1)])
        wN = onp.where((lab >= 0) & (km <= 0.4), W * NORM / Ns[onp.maximum(lab, 0)], 0.0)
    Pd = onp.array([float((W * abs(dk) ** 2)[lab == i].sum() / W[lab == i].sum()) * NORM for i in range(len(e) - 1)])
    log(f"[galprep] {GAL} ph{PH}: coefficients {onp.round(x, 4)}; residual / data power at k 0.05 / 0.1 / 0.2 / 0.3: " + " ".join(f"{Ns[i] / Pd[i]:.3f}" for i in [onp.argmin(abs(0.5 * (e[:-1] + e[1:]) - v)) for v in (0.05, 0.1, 0.2, 0.3)]) + f"  ({time.time() - t0:.0f}s)")
    onp.savez(R / f"galprep_{GAL}{SET}_ph{PH}.npz", k=0.5 * (e[:-1] + e[1:]), N=Ns, P_data=Pd, x=x); sys.exit(0)


def gal_templates(s_, th0_, data_, x_):
    """band-limited-ready d g / d theta_i at theta0 with the coefficients held at x_ (central FD), rfft."""
    out = []
    for i in range(3):
        e_ = onp.eye(3)[i] * FD_H[i]; gp = gal_parts(s_, th0_ + e_, data_); gm = gal_parts(s_, th0_ - e_, data_)
        fp = (gp[1] * 0 - (gp[1] - onp.fft.rfftn(data_ - 1.0) * 0)) if False else None
        # g(theta) = data - dd(theta) + x . Gf(theta)  ->  dg = -d dd + x . d Gf
        out.append((-(gp[1] - gm[1]) + onp.tensordot(x_, gp[0] - gm[0], 1)) / (2 * FD_H[i]))
    return out


if MODE == "galcal":
    # 9.81 pass 2, per box: the JOINT band-shift estimator with the bias coefficients marginalised under their prior, exactly as the likelihood:
    # v = [x, beta], v_hat = (A + diag(S_x^-1, 0))^-1 (b + [S_x^-1 mu_x, 0]); beta's noise covariance from M A M. Per K in DM_BANDCAL_K.
    Zn = onp.load(os.environ["DM_GNOISE"]); s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); data_ = GDATA(PH)
    Gk, dk = gal_parts(s, th0, data_)
    for K in [float(v) for v in os.environ.get("DM_BANDCAL_K", "0.3").split(",")]:
        e, lab = shell_lab(K); nbk = len(e) - 1; Ns = onp.asarray(Zn["N"])[:nbk]; wN = onp.where(lab >= 0, W * NORM / Ns[onp.maximum(lab, 0)], 0.0)
        x = gal_fit(Gk, dk, wN); t = gal_templates(s, th0, data_, x)
        bk = [(a, b) for a, b in zip(BANDS[:-1], BANDS[1:]) if b <= K + 1e-9]
        cols = [Gk[c] for c in range(KF)] + [onp.where((km >= a) & (km < b) & (lab >= 0), t[i], 0.0) for a, b in bk for i in range(3)]
        nc = len(cols); A = onp.zeros((nc, nc)); g = onp.zeros(nc)
        for p_ in range(nc):
            g[p_] = float((wN * (cols[p_].conj() * dk).real).sum())
            for q_ in range(p_, nc):
                A[p_, q_] = A[q_, p_] = float((wN * (cols[p_].conj() * cols[q_]).real).sum())
        L = onp.zeros((nc, nc)); L[:KF, :KF] = onp.diag(1 / BSD ** 2); pm = onp.zeros(nc); pm[:KF] = BMU / BSD ** 2
        Mi = onp.linalg.inv(A + L); est = Mi @ (g + pm); bj = est[KF:].reshape(-1, 3); Nf = (Mi @ A @ Mi)[KF:, KF:]
        log(f"[galcal] {GAL} ph{PH} k<={K}: beta / sd(noise) " + " | ".join(" ".join(f"{v:+.2f}" for v in bj[i] / onp.sqrt(onp.diag(Nf)[3 * i:3 * i + 3])) for i in range(len(bk))))
        onp.savez(R / f"bandcalj_{GAL}{SET}_k{K:g}_ph{PH}.npz", bands=onp.array([bk[0][0]] + [b for a, b in bk]), beta=bj, Nfull=Nf, K=K)
    log(f"[galcal] done ({time.time() - t0:.0f}s)"); sys.exit(0)

if MODE == "galshell":
    # 9.81 diagnostic: where in k does the likelihood prefer theta_alt (DM_THETA_ALT "omega_m,lnA,h") over the truth? At each theta the
    # nuisances [x, beta] at their conditional posterior mean (the same priors and debiasing as `run`), then per shell the residual chi^2
    # sum w |r|^2 / N, and the prior / log-det terms. Delta = alt - truth (negative = alt preferred).
    KMAX = float(os.environ.get("DM_KMAX", 0.3)); s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); data_ = GDATA(PH)
    e, lab = shell_lab(KMAX); nbk = len(e) - 1; Ns = onp.asarray(onp.load(os.environ["DM_GNOISE"])["N"])[:nbk]
    wN = onp.where(lab >= 0, W * NORM / Ns[onp.maximum(lab, 0)], 0.0)
    Gk0, dk0 = gal_parts(s, th0, data_); x0 = gal_fit(Gk0, dk0, wN); Zb = onp.load(os.environ["DM_BANDCOV"]); bands = onp.asarray(Zb["bands"]); use = bands[1:] <= KMAX + 1e-9
    tt = gal_templates(s, th0, data_, x0); TB = [onp.where((km >= a) & (km < b_) & (lab >= 0), tt[i], 0.0) for a, b_ in zip(bands[:-1][use], bands[1:][use]) for i in range(3)]
    nT = len(TB); deb = os.environ.get("DM_BAND_DEBIAS", "1") == "1"; mu_b = onp.asarray(Zb["mu"])[:nT] if deb else onp.zeros(nT); Sb = onp.asarray(Zb["Sdeb"] if deb else Zb["Sfull"])[:nT, :nT]
    P_ = onp.zeros((KF + nT,) * 2); P_[:KF, :KF] = onp.diag(BSD ** 2); P_[KF:, KF:] = Sb; m_ = onp.r_[BMU, mu_b]
    out = {}
    for name, th in (("truth", th0), ("alt", onp.array([float(v) for v in os.environ["DM_THETA_ALT"].split(",")]))):
        Gk, dk = gal_parts(s, th, data_); X = [Gk[c] for c in range(KF)] + TB; n_ = len(X)
        A = onp.array([[float((wN * (X[p].conj() * X[q]).real).sum()) for q in range(n_)] for p in range(n_)]); r0 = dk - sum(m_[p] * X[p] for p in range(n_))
        b = onp.array([float((wN * (X[p].conj() * r0).real).sum()) for p in range(n_)]); dv = P_ @ onp.linalg.solve(onp.eye(n_) + A @ P_, b); r = r0 - sum(dv[p] * X[p] for p in range(n_))
        chi = onp.array([float((wN * abs(r) ** 2)[lab == i].sum()) for i in range(nbk)]); pri = float(dv @ onp.linalg.solve(P_, dv)); ld = float(onp.linalg.slogdet(onp.eye(n_) + A @ P_)[1])
        Ufull = 0.5 * float((wN * abs(r0) ** 2).sum()) - 0.5 * float(b @ dv) + 0.5 * ld
        out[name] = dict(chi=chi, pri=pri, ld=ld, U=Ufull, x=dv[:KF] + m_[:KF], beta=dv[KF:] + m_[KF:])
    k = 0.5 * (e[:-1] + e[1:]); d = 0.5 * (out["alt"]["chi"] - out["truth"]["chi"])
    log(f"[galshell] {GAL} ph{PH} k<={KMAX}: U(alt) - U(truth) = {out['alt']['U'] - out['truth']['U']:+.2f}; = 1/2 Delta chi^2 {d.sum():+.2f} + 1/2 Delta prior {0.5 * (out['alt']['pri'] - out['truth']['pri']):+.2f} + 1/2 Delta logdet {0.5 * (out['alt']['ld'] - out['truth']['ld']):+.2f}")
    log("[galshell] per shell 1/2 Delta chi^2 (k: value): " + "  ".join(f"{k[i]:.3f}:{d[i]:+.2f}" for i in range(nbk)))
    for bb, (a, b_) in enumerate(zip(bands[:-1][use], bands[1:][use])):
        mm = (k >= a) & (k < b_); log(f"[galshell]   band {a:.1f}-{b_:.1f}: {d[mm].sum():+.2f}")
    log(f"[galshell] coefficients truth {onp.round(out['truth']['x'], 3)} alt {onp.round(out['alt']['x'], 3)}; beta(omega_m) truth {onp.round(out['truth']['beta'][0::3], 5)} alt {onp.round(out['alt']['beta'][0::3], 5)}")
    sys.exit(0)

if GAL:
    def pk_multipoles(Fk, kmax):
        """(K, K, 2, nb) cross multipoles P^l_ij of channel Fourier fields (rfft) on shells width 2 k_f <= kmax, l = 0, 2 (LOS = z)."""
        e, lab = shell_lab(kmax); nb = len(e) - 1; k1 = 2 * onp.pi * onp.fft.rfftfreq(RES, BOX / RES); mu2 = onp.where(km > 0, (k1[None, None, :] / onp.where(km > 0, km, 1.0)) ** 2, 0.0)
        L2 = 0.5 * (3 * mu2 - 1); Wl = [W, 5 * W * L2]; segj = onp.where(lab >= 0, lab, nb).ravel(); Wsum = onp.bincount(segj, W.ravel(), nb + 1)[:nb]
        K = len(Fk); out = onp.zeros((K, K, 2, nb))
        for i in range(K):
            for j in range(i, K):
                c = (Fk[i].conj() * Fk[j]).real
                for l_ in range(2):
                    out[i, j, l_] = out[j, i, l_] = onp.bincount(segj, (Wl[l_] * c).ravel(), nb + 1)[:nb] / Wsum * NORM
        return out, 0.5 * (e[:-1] + e[1:])

    def pk_parts(s_, th, data_, kmax):
        """channel cross multipoles incl. the held part (index 0 = fixed part with coefficient 1, then the free channels) and the data's."""
        Gk, dk = gal_parts(s_, th, data_); Fd = onp.fft.rfftn(data_ - 1.0); fix = Fd - dk          # g = fix + x . Gf
        P, kc = pk_multipoles([fix] + [Gk[c] for c in range(KF)], kmax); Pd, _ = pk_multipoles([Fd], kmax)
        return P, Pd[0, 0], kc

    def pk_model(P, x):
        v = onp.r_[1.0, x]; return onp.einsum("i,j,ijlb->lb", v, v, P)

    def pk_fit(P, d, Ci, iters=8):
        """Gauss-Newton for the coefficients under their Gaussian prior; returns x, chi2 + prior, logdet of the Laplace Hessian."""
        x = BMU.copy()
        for _ in range(iters):
            v = onp.r_[1.0, x]; m = pk_model(P, x).ravel(); J = 2 * onp.einsum("j,ijlb->lbi", v, P).reshape(-1, len(v))[:, 1:]
            r = d.ravel() - m; Hh = J.T @ Ci @ J + onp.diag(1 / BSD ** 2); g = J.T @ Ci @ r - (x - BMU) / BSD ** 2; x = x + onp.linalg.solve(Hh, g)
        r = d.ravel() - pk_model(P, x).ravel()
        return x, float(r @ Ci @ r + ((x - BMU) ** 2 / BSD ** 2).sum()), float(onp.linalg.slogdet(Hh)[1]), r


if MODE == "galpk_prep":
    # 9.83: per box, the fixed-phase galaxy P0 / P2 at the truth: the channel cross multipoles, the data's, the coefficients fitted with a
    # Gaussian-diagonal provisional covariance, and the post-fit residual (-> mean = systematic + shot noise, scatter = covariance).
    KM = float(os.environ.get("DM_KMAX", 0.3)); s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE)
    P, Pd, kc = pk_parts(s, th0, GDATA(PH), KM); e, lab = shell_lab(KM); nmod = onp.array([W[lab == i].sum() / 2 for i in range(len(kc))])
    var = onp.r_[2 * (Pd[0] + 2100) ** 2 / nmod, 10 * (Pd[0] + 2100) ** 2 / nmod]; x, c2, ld, r = pk_fit(P, Pd, onp.diag(1 / var))
    log(f"[galpk_prep] {GAL} ph{PH}: x {onp.round(x, 3)}; residual / data P0 at k 0.05/0.15/0.25: " + " ".join(f"{r[i] / Pd[0][i]:+.3f}" for i in [onp.argmin(abs(kc - v)) for v in (0.05, 0.15, 0.25)]))
    onp.savez(R / f"galpk_{GAL}_k{KM:g}_ph{PH}.npz", P=P, Pd=Pd, k=kc, x=x, r=r); sys.exit(0)

if MODE == "pkdesign":
    # 9.90: the HEFT component cross multipoles P^l_ij(k; theta) (index 0 = held channel, coefficient 1) at the theta points of DM_DESIGN
    # (npz: th (n, 3)), fixed phases; the per-component theta emulator and the joint (theta, c) sampler are cosmo3_gal_pkcomp.py.
    KM = float(os.environ.get("DM_KMAX", 0.3)); s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); data_ = GDATA(PH)
    _Zd = onp.load(os.environ["DM_DESIGN"]); _c0 = onp.array([float(v) for v in os.environ["DM_CENTER"].split(",")]) if os.environ.get("DM_CENTER") else T3.theta_of(M.OM_TRUE)
    TH = _Zd["th"] if "th" in _Zd else _c0 + _Zd["u"] * _Zd["hw"]   # unit design about the truth, or about DM_CENTER (a re-centred second design)
    TH = TH[int(os.environ.get("DM_DESIGN_FROM", 0)):int(os.environ.get("DM_DESIGN_TO", len(TH)))]; outf = R / (f"pkcomp_{GAL}{SET}_k{KM:g}_ph{PH}" + os.environ.get("DM_TAG", "") + ".npz"); PP = []
    for i, th in enumerate(TH):
        P, Pd, kc = pk_parts(s, th, data_, KM); PP.append(P)
        if i < 2 or i % 10 == 0:
            log(f"[pkdesign] {GAL} ph{PH} point {i}/{len(TH)} theta {onp.round(th, 4)}  ({time.time() - t0:.0f}s)")
    onp.savez(outf, th=TH, P=onp.array(PP), Pd=Pd, k=kc, th0=T3.theta_of(M.OM_TRUE), c0=_c0, hw=_Zd['hw'], ntrain=_Zd['ntrain']); log(f"[pkdesign] -> {outf}  ({time.time() - t0:.0f}s)"); sys.exit(0)

if MODE == "run" and GAL and os.environ.get("DM_LIKG", "field") == "pk":
    # 9.83: the P(k)-only galaxy likelihood at fixed phases: d = P0 / P2 bandpowers (k <= DM_KMAX) minus the train boxes' mean residual
    # (DM_PKCOV npz: mu, C), Gaussian with the train scatter covariance C (shrunk, x (1 + 1/n)), coefficients Laplace-marginalised per theta.
    KMAX = float(os.environ.get("DM_KMAX", 0.3)); DATA = "abacus"; LIK = "galpk"; TAG = f"{GAL}_pk_k{KMAX:g}_ph{PH}" + os.environ.get("DM_TAG", "")
    s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); data_ = GDATA(PH); Zc = onp.load(os.environ["DM_PKCOV"])
    _P0, Pd, kc = pk_parts(s, th0, data_, KMAX); dvec = Pd.ravel() - (Zc["mu"] if os.environ.get("DM_PK_DEBIAS", "1") == "1" else 0.0); Ci = onp.linalg.inv(Zc["C"])
    log(f"[run] {TAG}: {Pd.size} bandpowers; covariance from {int(Zc['n'])} train boxes; sd / P0 at k 0.05/0.25: {onp.sqrt(onp.diag(Zc['C']))[1] / Pd[0][1]:.4f} {onp.sqrt(onp.diag(Zc['C']))[9] / Pd[0][9]:.4f}")

    def U_of(th):
        P, _pd, _k = pk_parts(s, onp.asarray(th), data_, KMAX); x, c2, ld, _r = pk_fit(P, dvec.reshape(Pd.shape), Ci)
        return 0.5 * c2 + 0.5 * ld
    Uj = U_of; Z = {"th0": th0}

if MODE == "run" and GAL and os.environ.get("DM_LIKG", "field") != "pk":
    # 9.81: the galaxy field likelihood at fixed phases: d - fixed(theta) = sum x_c Gf_c(theta) [+ sum beta_p t_p] + n, x ~ N(mu_x, S_x),
    # beta ~ N(mu_beta, S_beta) (DM_BANDCOV + DM_BAND_DEBIAS=1; templates fixed at theta0), n per shell N(k) (DM_GNOISE), |k| <= DM_KMAX,
    # all linear nuisances integrated out: U = 1/2 r0' N^-1 r0 - 1/2 b' P (I + A P)^-1 b + 1/2 logdet(I + A P).
    KMAX = float(os.environ.get("DM_KMAX", 0.3)); DATA = os.environ.get("DM_DATA", "abacus"); TAG = f"{GAL}_{DATA}_k{KMAX:g}{SET}" + os.environ.get("DM_TAG", "")
    s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); data_ = GDATA(PH)
    e, lab = shell_lab(KMAX); nbk = len(e) - 1; Ns = onp.asarray(onp.load(os.environ["DM_GNOISE"])["N"])[:nbk]
    wN_h = onp.where(lab >= 0, W * NORM / Ns[onp.maximum(lab, 0)], 0.0); wN = jnp.asarray(wN_h)
    Gk0, dk0 = gal_parts(s, th0, data_); x0 = gal_fit(Gk0, dk0, wN_h)
    BC = os.environ.get("DM_BANDCOV", ""); nT = 0; TBj = None
    if BC:
        Zb = onp.load(BC); bands = onp.asarray(Zb["bands"]); use = bands[1:] <= KMAX + 1e-9; nbd = int(use.sum())
        tt = gal_templates(s, th0, data_, x0); TB = onp.stack([onp.where((km >= a) & (km < b_) & (lab >= 0), tt[i], 0.0) for a, b_ in zip(bands[:-1][use], bands[1:][use]) for i in range(3)])
        nT = len(TB); idx = onp.arange(nT); TBj = jnp.asarray(TB)
        if os.environ.get("DM_BAND_DEBIAS", "0") == "1":
            mu_b = onp.asarray(Zb["mu"])[idx]; Sb = onp.asarray(Zb["Sdeb"])[onp.ix_(idx, idx)]
        else:
            mu_b = onp.zeros(nT); Sb = onp.asarray(Zb["Sfull"])[onp.ix_(idx, idx)]
        log(f"[run] {GAL} band terms {BC}: {nbd} bands, debias {os.environ.get('DM_BAND_DEBIAS', '0')}; mu_beta(omega_m) " + " ".join(f"{v:+.2e}" for v in mu_b[0::3]))
    Pc = onp.zeros((KF + nT, KF + nT)); Pc[:KF, :KF] = onp.diag(BSD ** 2); mprior = onp.zeros(KF + nT); mprior[:KF] = BMU
    if nT:
        Pc[KF:, KF:] = Sb; mprior[KF:] = mu_b
    Pj, mj, I_ = jnp.asarray(Pc), jnp.asarray(mprior), jnp.eye(KF + nT)

    def U_of(th):
        Sv, vf, tb = T3.pack(th); G = GCH(s, Sv, vf, tb); Gf, dd = SPF(G, jnp.asarray(data_))
        X = jnp.fft.rfftn(Gf, axes=(1, 2, 3))
        if nT:
            X = jnp.concatenate([X, TBj])
        r0 = jnp.fft.rfftn(dd) - jnp.tensordot(mj, X, 1)
        b = jnp.stack([jnp.sum(wN * jnp.real(jnp.conj(X[p]) * r0)) for p in range(KF + nT)])
        A = jnp.stack([jnp.stack([jnp.sum(wN * jnp.real(jnp.conj(X[p]) * X[q])) for q in range(KF + nT)]) for p in range(KF + nT)])
        return 0.5 * jnp.sum(wN * jnp.abs(r0) ** 2) - 0.5 * b @ (Pj @ jnp.linalg.solve(I_ + A @ Pj, b)) + 0.5 * jnp.linalg.slogdet(I_ + A @ Pj)[1]
    Z = {"th0": th0}; LIK = "gal"

if MODE == "run":
    if not GAL:
        DATA, LIK, KMAX = os.environ.get("DM_DATA", "abacus"), os.environ.get("DM_LIK", "field"), float(os.environ.get("DM_KMAX", 0.4))
        TAG = f"{DATA}_{LIK}_k{KMAX:g}{SET}" + os.environ.get("DM_TAG", "")
        Z = onp.load(R / f"data_ph{PH}{SET}.npz"); s = jnp.asarray(Z["s"]); th0 = onp.asarray(Z["th0"]); d = Z[DATA] if DATA in Z.files else None
        Nk = onp.interp(km, Z["k"], Z["P_err"]); mask = km <= KMAX
        if os.environ.get("DM_NOISE"):                     # 9.74: an out-of-sample noise power (k, N), e.g. the train boxes' decorrelation part P_aba (1 - r^2)
            Zn = onp.load(os.environ["DM_NOISE"]); Nk = onp.interp(km, Zn["k"], Zn["N"]); log(f"[run] DM_NOISE {os.environ['DM_NOISE']}")
        if LIK == "fieldT":
            # 9.76: the field likelihood with the transfer function ON THE MODEL FIELD and its error MARGINALISED. Per shell j (width 2 k_f,
            # <= KMAX): model T_j m_k(theta); per-mode noise N_j (the post-T residual of the train boxes); a shell-wise transfer error
            # dT ~ N(0, C) with C = [S_T - diag(1 / A0)] + S_T / n_train (S_T: box-to-box covariance of the least-squares transfer, shrunk; its
            # noise part 1 / A0 -- the Fisher of a shell's T at this box -- removed; plus T's estimation error), integrated out analytically:
            #   U = 1/2 sum w |d - T m|^2 / N  -  1/2 b' (C^-1 + A)^-1 b  +  1/2 log det(I + C A),
            #   b_j = sum_{k in j} w Re(m* (d - T m)) / N,  A_j = sum_{k in j} w |m|^2 / N.     DM_TFIELD (npz), DM_TCOV_FIELD=0: T only.
            Zt = onp.load(os.environ["DM_TFIELD"]); edges = kf * onp.arange(0.5, KMAX / kf + 0.5 + 1e-9, 2); edges = edges[edges <= KMAX + 1e-12]; nb = len(edges) - 1
            assert onp.allclose(Zt["k"][:nb], 0.5 * (edges[:-1] + edges[1:]), rtol=1e-6)
            lab = onp.full(km.shape, -1)
            for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                lab[(km >= a) & (km < b)] = i
            Tsh, Nsh = onp.asarray(Zt["T"])[:nb], onp.asarray(Zt["N"])[:nb]
            wN_h = onp.where(lab >= 0, W * NORM / Nsh[onp.maximum(lab, 0)], 0.0); Tm_h = onp.where(lab >= 0, Tsh[onp.maximum(lab, 0)], 1.0)
            segj = jnp.asarray(onp.where(lab >= 0, lab, nb).ravel()); seg = lambda x: jax.ops.segment_sum(x.ravel(), segj, nb + 1)[:nb]
            F0 = onp.fft.rfftn(Z["model0"] - 1.0); A0 = onp.array([(wN_h * abs(F0) ** 2)[lab == i].sum() for i in range(nb)])
            lam = float(os.environ.get("DM_TCOV_SHRINK", 0.2)); S_ = onp.asarray(Zt["S"])[:nb, :nb]; S_ = (1 - lam) * S_ + lam * onp.diag(onp.diag(S_)); nt = int(Zt["n_train"])
            ev, V = onp.linalg.eigh(S_ - onp.diag(1.0 / A0)); Ctrue = (V * onp.maximum(ev, 0.0)) @ V.T; Cf = Ctrue + S_ / nt
            log(f"[run] DM_TFIELD {os.environ['DM_TFIELD']}: {nb} shells; T " + " ".join(f"{v:.4f}" for v in Tsh))
            log(f"[run]   sd of T per shell: box-to-box {' '.join(f'{v:.5f}' for v in onp.sqrt(onp.diag(S_)))}; its noise part {' '.join(f'{v:.5f}' for v in onp.sqrt(1 / A0))}; "
                f"marginalised C {' '.join(f'{v:.5f}' for v in onp.sqrt(onp.diag(Cf)))}; clipped eigenvalues {int((ev < 0).sum())}/{nb}")
            if DATA == "mockT":                          # control: d = T m0 + dT m0 + n, dT ~ N(0, C_true) per shell, n ~ N per shell; seed DM_MOCK_SEED
                rg = onp.random.default_rng(int(os.environ.get("DM_MOCK_SEED", 11))); dT = rg.multivariate_normal(onp.zeros(nb), Ctrue + 1e-30 * onp.eye(nb))
                nz = onp.fft.rfftn(rg.standard_normal((RES,) * 3)) * onp.sqrt(onp.where(lab >= 0, Nsh[onp.maximum(lab, 0)], Nk) * RES ** 3 / BOX ** 3)
                Fd_h = onp.where(lab >= 0, Tm_h + dT[onp.maximum(lab, 0)], 1.0) * F0 + nz; log(f"[run] mockT: dT/sd " + " ".join(f"{v:+.2f}" for v in dT / onp.sqrt(onp.diag(Ctrue) + 1e-30)))
            else:
                Fd_h = onp.fft.rfftn(d - 1.0)
            Fd = jnp.asarray(Fd_h); wN, Tm = jnp.asarray(wN_h), jnp.asarray(Tm_h); Cj = jnp.asarray(Cf); Ci = jnp.asarray(onp.linalg.pinv(Cf))
            MARG = os.environ.get("DM_TCOV_FIELD", "1") == "1"
            BC = os.environ.get("DM_BANDCOV", "")          # 9.79: per-band parameter-direction model-error terms, sized per band
            if BC:
                Zb = onp.load(BC); bands = onp.asarray(Zb["bands"]); Sb = onp.asarray(Zb["Sigma"]); use = bands[1:] <= KMAX + 1e-9; Sb = Sb[use]; nbd = len(Sb)
                tt = band_templates(s, th0, Tsh, lab)
                TB = onp.stack([onp.where((km >= a) & (km < b_) & (lab >= 0), tt[i], 0.0) for a, b_ in zip(bands[:-1][use], bands[1:][use]) for i in range(3)])   # (3 nbd, ...)
                TBj = jnp.asarray(TB); nT = len(TB)
                GB = onp.array([[float((wN_h * (TB[p].conj() * TB[q]).real).sum()) for q in range(nT)] for p in range(nT)])   # fixed Gram of the band templates
                CB = onp.zeros((nT, nT))
                for i_ in range(nbd):
                    CB[3 * i_:3 * i_ + 3, 3 * i_:3 * i_ + 3] = Sb[i_]
                if "Sfull" in Zb.files and os.environ.get("DM_BAND_FULL", "1") == "1":     # the cross-band covariance: the systematic is shared by the bands
                    idx = onp.concatenate([onp.arange(3 * i_, 3 * i_ + 3) for i_ in onp.where(use)[0]]); CB = onp.asarray(Zb["Sfull"])[onp.ix_(idx, idx)]
                    log(f"[run]   full cross-band covariance ({nT} x {nT})")
                if os.environ.get("DM_BAND_DEBIAS", "0") == "1":  # 9.80: subtract the train-box mean band shifts, marginalise only their scatter (+ the mean's error)
                    assert "mu" in Zb.files, "rebuild the bandcov file (cosmo3_dm_bandcov_build.py) for mu / Sdeb"
                    idx = onp.concatenate([onp.arange(3 * i_, 3 * i_ + 3) for i_ in onp.where(use)[0]]); mu_ = onp.asarray(Zb["mu"])[idx]; CB = onp.asarray(Zb["Sdeb"])[onp.ix_(idx, idx)]
                    if DATA == "mockT":                       # control: inject the systematic the debiasing must remove (mean + a draw of the scatter)
                        rgb = onp.random.default_rng(int(os.environ.get("DM_MOCK_SEED", 11)) + 1000); Ssc_ = CB - onp.asarray(Zb["Sdeb"])[onp.ix_(idx, idx)] * 0
                        inj = mu_ + rgb.multivariate_normal(onp.zeros(nT), CB + 1e-30 * onp.eye(nT)); Fd = Fd + jnp.asarray(onp.tensordot(inj, TB, 1))
                        log(f"[run]   mockT: injected band shifts (omega_m, units of the per-band template) " + " ".join(f"{v:+.2e}" for v in inj[0::3]))
                    Fd = Fd - jnp.asarray(onp.tensordot(mu_, TB, 1))
                    log(f"[run]   DEBIASED: subtracted the train-box mean band shifts (omega_m per band {' '.join(f'{v:+.2e}' for v in mu_[0::3])}); marginalising the scatter only")
                Call = onp.block([[Cf, onp.zeros((nb, nT))], [onp.zeros((nT, nb)), CB]]); Callj, GBj = jnp.asarray(Call), jnp.asarray(GB)
                log(f"[run] DM_BANDCOV {BC}: {nbd} bands to {KMAX}; per-band model-error sd (stat units of that band) " + "; ".join(
                    f"{a:.2f}-{b_:.2f}: " + " ".join(f"{v:.2f}" for v in onp.sqrt(onp.maximum(onp.diag(Sb[i_]), 0) * onp.diag(GB[3 * i_:3 * i_ + 3, 3 * i_:3 * i_ + 3])))
                    for i_, (a, b_) in enumerate(zip(bands[:-1][use], bands[1:][use]))))

            def U_of(th):
                Fm = jnp.fft.rfftn(matter(s, th) - 1.0); r_ = Fd - Tm * Fm
                U0 = 0.5 * jnp.sum(wN * jnp.abs(r_) ** 2)
                if not MARG:
                    return U0
                b = seg(wN * jnp.real(jnp.conj(Fm) * r_)); A = seg(wN * jnp.abs(Fm) ** 2)
                if not BC:
                    return U0 - 0.5 * b @ (Cj @ jnp.linalg.solve(jnp.eye(nb) + A[:, None] * Cj, b)) + 0.5 * jnp.linalg.slogdet(jnp.eye(nb) + Cj * A[None, :])[1]
                # columns: the nb shell amplitudes (B_j Fm(theta)) and the 3 nbd fixed band templates; Gram with the shell-template cross terms
                bT = jnp.stack([jnp.sum(wN * jnp.real(jnp.conj(TBj[p]) * r_)) for p in range(nT)])
                X = jnp.stack([seg(wN * jnp.real(jnp.conj(Fm) * TBj[p])) for p in range(nT)], 1)     # (nb, nT)
                Gall = jnp.block([[jnp.diag(A), X], [X.T, GBj]]); ball = jnp.concatenate([b, bT]); I = jnp.eye(nb + nT)
                return U0 - 0.5 * ball @ (Callj @ jnp.linalg.solve(I + Gall @ Callj, ball)) + 0.5 * jnp.linalg.slogdet(I + Gall @ Callj)[1]
        else:
            Fd = jnp.asarray(onp.fft.rfftn(d - 1.0))
        if LIK == "fieldT":
            pass
        elif LIK == "field":
            wgt = jnp.asarray(onp.where(mask, W / (Nk / NORM), 0.0))       # 1 / (N(k) N^6 / V) on the cut, rfft weights

            def U_of(th):
                Fm = jnp.fft.rfftn(matter(s, th) - 1.0)
                return 0.5 * jnp.sum(wgt * jnp.abs(Fd - Fm) ** 2)
        else:
            edges = kf * onp.arange(0.5, KMAX / kf + 0.5 + 1e-9, 2); edges = edges[edges <= KMAX + 1e-12]
            lab = onp.full(km.shape, -1); [lab.__setitem__((km >= a) & (km < b), i) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
            nb = len(edges) - 1; Wb = onp.array([W[lab == i].sum() for i in range(nb)]); Nb = onp.array([(W * Nk)[lab == i].sum() for i in range(nb)]) / Wb
            labj, Wj = jnp.asarray(lab), jnp.asarray(W)
            bp = lambda F: jax.ops.segment_sum(jnp.where(labj >= 0, Wj * jnp.abs(F) ** 2, 0.0).ravel(), jnp.where(labj >= 0, labj, nb).ravel(), nb + 1)[:nb] / jnp.asarray(Wb) * NORM
            Pd = onp.asarray(bp(Fd)); Pm0 = onp.asarray(bp(jnp.fft.rfftn(jnp.asarray(Z["model0"]) - 1.0)))
            var = (2 * Pm0 * Nb + Nb ** 2) / (Wb / 2)
            log(f"[run] {TAG}: {nb} bandpowers to k {KMAX}; data / (model(theta0) + N): " + " ".join(f"{v:.3f}" for v in Pd / (Pm0 + Nb)))
            log(f"[run]   (data - model0 - N) / sqrt(Var): " + " ".join(f"{v:+.2f}" for v in (Pd - Pm0 - Nb) / onp.sqrt(var)))

            TK = os.environ.get("DM_TK", "")              # 9.74: transfer function on the model bandpowers (P(k) likelihood only)
            if TK:
                Tz = onp.load(TK); lnT0 = jnp.asarray(onp.interp(0.5 * (edges[:-1] + edges[1:]), Tz["k"], Tz["lnT2_0"]))
                G1 = jnp.asarray(onp.stack([onp.interp(0.5 * (edges[:-1] + edges[1:]), Tz["k"], Tz["g"][:, i]) for i in range(3)], -1)) if "g" in Tz.files and os.environ.get("DM_TK_THETA", "1") == "1" else None
                H2 = jnp.asarray(onp.stack([onp.interp(0.5 * (edges[:-1] + edges[1:]), Tz["k"], Tz["h2"][:, i]) for i in range(3)], -1)) if G1 is not None else None
                th0j = jnp.asarray(th0)
                lnT2 = (lambda th: lnT0 + (G1 @ (th - th0j)) + 0.5 * (H2 @ (th - th0j) ** 2)) if G1 is not None else (lambda th: lnT0)
                log(f"[run] DM_TK {TK}: T^2(theta0) at the bands " + " ".join(f"{v:.4f}" for v in onp.exp(onp.asarray(lnT0))) + f"; theta-dependent {G1 is not None}")
            else:
                lnT2 = lambda th: 0.0

            TC = os.environ.get("DM_TCOV", "")            # 9.75: the model-error covariance of ln T over held-out boxes (replaces the diagonal noise)
            if TC:
                Zc = onp.load(TC); S_ = onp.asarray(Zc["S"])[:nb, :nb]; nt = int(Zc["n_train"]); assert onp.allclose(Zc["k"][:nb], 0.5 * (edges[:-1] + edges[1:]), rtol=1e-6)
                lam = float(os.environ.get("DM_TCOV_SHRINK", 0.2)); S_ = (1 - lam) * S_ + lam * onp.diag(onp.diag(S_))
                PT = Pm0 * onp.exp(onp.asarray(lnT2(jnp.asarray(th0)))); Cm = onp.outer(PT, PT) * S_ * (1 + 1.0 / nt); Ci = jnp.asarray(onp.linalg.inv(Cm))
                log(f"[run] DM_TCOV {TC}: {nt} train boxes, shrink {lam}; sigma(ln P_b) " + " ".join(f"{v:.5f}" for v in onp.sqrt(onp.diag(S_) * (1 + 1.0 / nt)))
                    + "; diagonal-noise model's: " + " ".join(f"{v:.5f}" for v in onp.sqrt(var) / Pm0))
                log(f"[run]   (data - T0^2 model0) / sigma: " + " ".join(f"{v:+.2f}" for v in (Pd - PT) / onp.sqrt(onp.diag(Cm))) + f"; chi^2 at truth {float((Pd - PT) @ onp.linalg.inv(Cm) @ (Pd - PT)):.1f} / {nb}")

                def U_of(th):
                    r_ = jnp.asarray(Pd) - bp(jnp.fft.rfftn(matter(s, th) - 1.0)) * jnp.exp(lnT2(th))
                    return 0.5 * r_ @ Ci @ r_
            else:
                def U_of(th):
                    Pm = bp(jnp.fft.rfftn(matter(s, th) - 1.0)) * jnp.exp(lnT2(th))
                    return 0.5 * jnp.sum((jnp.asarray(Pd) - Pm - jnp.asarray(Nb)) ** 2 / jnp.asarray(var))
    Uj = U_of if (GAL and os.environ.get('DM_LIKG', 'field') == 'pk') else jax.jit(U_of)
    if os.environ.get("DM_TEMPER") or os.environ.get("DM_THETA_SHIFT"):
        # 9.85: the field likelihood's calibration from held-out boxes: U -> U(theta + delta) / s^2. s = the measured over-confidence (the
        # scatter of held-out debiased shifts in posterior-sigma units), delta = their mean in theta units (the minimum then moves by -delta).
        _s2 = float(os.environ.get("DM_TEMPER", 1.0)) ** 2; _dl = jnp.asarray([float(v) for v in os.environ.get("DM_THETA_SHIFT", "0,0,0").split(",")]); _U0 = Uj
        Uj = lambda th: _U0(jnp.asarray(th) + _dl) / _s2
        log(f"[run] 9.85 calibration: likelihood tempered by 1/{_s2:.3f}, theta shift {onp.asarray(_dl)}")
    derived = lambda t_: (float(t_[0] / t_[2] ** 2), float(T3.jit_s8(jnp.asarray(t_))), float(t_[2]))
    LOb = onp.array([0.0851, 1.5, 0.5401]); HIb = onp.array([0.2349, 4.5, 0.8599])
    inside = lambda t_: bool(onp.all(t_ > LOb) and onp.all(t_ < HIb) and 0.1 < t_[0] / t_[2] ** 2 < 0.7)
    u0 = float(Uj(jnp.asarray(th0)))
    log(f"[run] {TAG}: U(true theta) {u0:.3f}; truth Omega_m {derived(th0)[0]:.4f} sigma_8 {derived(th0)[1]:.4f} h {th0[2]:.4f} omega_m {th0[0]:.5f} lnA {th0[1]:.4f}  ({time.time() - t0:.0f}s)")
    # finite-difference Hessian of U at the truth (theta scaled), the Laplace widths and the first proposal
    SC = onp.array([float(v) for v in os.environ.get("DM_FD", "0.0005,0.005,0.002").split(",")]); H = onp.zeros((3, 3))
    f = lambda t_: float(Uj(jnp.asarray(t_)))
    if os.environ.get("DM_H_FROM"):                    # 9.87: the Hessian from another Laplace file (same box, a neighbouring nuisance value); only U and its gradient here
        H = onp.asarray(onp.load(os.environ["DM_H_FROM"])["H"]); log(f"[run] Hessian taken from {os.environ['DM_H_FROM']}")
    else:
        for i in range(3):
            for j in range(i, 3):
                ei, ej = onp.eye(3)[i] * SC[i], onp.eye(3)[j] * SC[j]
                H[i, j] = H[j, i] = (f(th0 + ei + ej) - f(th0 + ei - ej) - f(th0 - ei + ej) + f(th0 - ei - ej)) / (4 * SC[i] * SC[j])
    w, V = onp.linalg.eigh(H); Cl = (V / onp.maximum(w, 1e-12 * w.max())) @ V.T
    if os.environ.get("DM_PROP") or not onp.all(w > 0):    # 9.81: a non-PD finite-difference Hessian (galaxies) -> a given diagonal proposal
        Cl = onp.diag(onp.array([float(v) for v in os.environ.get("DM_PROP", "0.002,0.02,0.008").split(",")]) ** 2); log(f"[run] proposal: diagonal {onp.sqrt(onp.diag(Cl))} (Hessian eigenvalues {w})")
    gU = onp.array([(f(th0 + onp.eye(3)[i] * SC[i]) - f(th0 - onp.eye(3)[i] * SC[i])) / (2 * SC[i]) for i in range(3)])
    shift = -onp.linalg.solve(H, gU) if onp.all(w > 0) else onp.zeros(3)
    log(f"[run] Laplace at the truth: Hessian eigenvalues {onp.array2string(w, precision=3)}; sigma omega_m {onp.sqrt(Cl[0, 0]):.5f} lnA {onp.sqrt(Cl[1, 1]):.4f} "
        f"h {onp.sqrt(Cl[2, 2]):.4f}; Newton step to the U minimum {onp.round(shift, 5)} = {onp.round(shift / onp.sqrt(onp.diag(Cl)), 2)} sigma  ({time.time() - t0:.0f}s)")
    onp.savez(R / f"laplace_ph{PH}_{TAG}.npz", th0=th0, H=H, g=gU, shift=shift, U0=u0, SC=SC)   # 9.78: the per-box parameter shift its model error induces
    if os.environ.get("DM_LAPLACE_ONLY"):
        log(f"[run] laplace only -> laplace_ph{PH}_{TAG}.npz"); sys.exit(0)
    rng = onp.random.default_rng(int(os.environ.get("DM_SEED", 7)))
    st = os.environ.get("DM_START", "offset")
    th = th0.copy() if st == "truth" else th0 + float(os.environ.get("DM_OFFSET", 5.0)) * onp.sqrt(onp.diag(Cl)) * onp.array([-1.0, 1.0, -1.0])   # offset start (5 Laplace sigma): the chain must find its way
    if not inside(th):
        th = th0.copy()
    u = f(th); Cp = (2.38 ** 2 / 3) * Cl
    N = int(os.environ.get("DM_N", 3000)); end_t = float(os.environ.get("OM_END_TIME", 1e18)); TH, UU, acc = [th.copy()], [u], 0
    log(f"[run] start ({st}) theta {onp.round(th, 4)}, U {u:.3f}; {N} Metropolis steps")
    for it in range(1, N + 1):
        if time.time() > end_t:
            log(f"[run] time limit at step {it}"); break
        prop = th + rng.multivariate_normal(onp.zeros(3), Cp)
        if inside(prop):
            up = f(prop)
            if onp.log(rng.random()) < u - up:
                th, u, acc = prop, up, acc + 1
        TH.append(th.copy()); UU.append(u)
        if it % 100 == 0:
            A_ = onp.array(TH); h2 = A_[len(A_) // 2:]; D = onp.array([derived(t_) for t_ in h2[::5]])
            log(f"[run] step {it}: acc {acc / it:.2f}; second half omega_m {h2[:, 0].mean():.5f} +- {h2[:, 0].std():.5f}, lnA {h2[:, 1].mean():.4f} +- {h2[:, 1].std():.4f}, "
                f"h {h2[:, 2].mean():.4f} +- {h2[:, 2].std():.4f} | Omega_m {D[:, 0].mean():.4f} sigma_8 {D[:, 1].mean():.4f}; U {u:.3f} (U_true {u0:.3f})  ({time.time() - t0:.0f}s)")
            if it >= 300:
                Cp = (2.38 ** 2 / 3) * onp.cov(A_[it // 2:].T) + 1e-14 * onp.eye(3)
            onp.savez(R / f"chain_{TAG}.npz", th=A_, U=onp.array(UU), th0=th0, U0=u0, H=H, acc=acc / it)
    A_ = onp.array(TH); h2 = A_[len(A_) // 2:]; D = onp.array([derived(t_) for t_ in h2[::2]])
    tru = dict(omega_m=th0[0], lnA=th0[1], h=th0[2], Omega_m=derived(th0)[0], sigma_8=derived(th0)[1])
    post = {k_: [float(h2[:, i].mean()), float(h2[:, i].std())] for i, k_ in enumerate(("omega_m", "lnA", "h"))}
    post.update({k_: [float(D[:, i].mean()), float(D[:, i].std())] for i, k_ in ((0, "Omega_m"), (1, "sigma_8"))})
    pull = {k_: (post[k_][0] - tru[k_]) / post[k_][1] for k_ in post}
    res = dict(tag=TAG, data=DATA, lik=LIK, kmax=KMAX, n=len(A_), acc=acc / max(len(A_) - 1, 1), U_true=u0, U_min=float(min(UU)), truth=tru, posterior_second_half=post,
               pull_sigma=pull, laplace_sigma=dict(omega_m=float(onp.sqrt(Cl[0, 0])), lnA=float(onp.sqrt(Cl[1, 1])), h=float(onp.sqrt(Cl[2, 2]))), newton_shift=shift.tolist())
    (RESD / f"cosmo3_dm_{TAG}.json").write_text(json.dumps(res, indent=1))
    log(f"[run] DONE {TAG}: " + "; ".join(f"{k_} {post[k_][0]:.5f} +- {post[k_][1]:.5f} (truth {tru[k_]:.5f}, pull {pull[k_]:+.2f})" for k_ in post) + f"  ({time.time() - t0:.0f}s)")
    sys.exit(0)
