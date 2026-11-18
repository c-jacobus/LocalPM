"""In-loop multi-band PGD as the replacement for T(k) in the fixed-phase matter likelihood (2026-11-05, user: "use one GPU to continue
testing this and calibrating the likelihood and sampler so we can use in the loop PGD instead of T(k), allow for the same spectral
flexibility without actually passing the field through T(k), use no FFTs in prep for future lightcone versions. use time available to
experimentally establish best practice"). Record: documentation/P3M_VS_PGD_2026-11-02.md sec 7.

Forward = the 9.72-9.80 periodic split forward (omega_hmc_open OM_FORWARD=split, 1x cb set, 256^3 in 500 Mpc/h, z = 0.2), its BullFrog
kick extended by a k-SHAPED extra gravity on steps >= PB_K (default 6):
    pi' = c2 pi + c3 [ A(x_mid) + S_g(x_mid) ],   S_g = grad[ (sum_j g_j K_j) (*) delta ],   K_j = b_j(k) O_s(k) / k^2
(hyppm.gravity.pgd.fit_band_bank: one shared Gaussian-width set, so any gain vector costs ONE FFT-free synthesis per step). The gains g
(n_band) take T(k)'s role: calibrated on the train boxes at the truth (mean g_bar, box-to-box covariance), and their error marginalised
analytically in the field likelihood along templates dm/dg_j (jax.jvp through the dynamics). The model field is never multiplied by T.

FFTs here: the periodic test harness's own FFT 2LPT / whitening (as cosmo3_dm_fixed) and the likelihood's Fourier modes; the CORRECTION
itself (the bank) is FFT-free, which is what ports to the lightcone.

    python pgdband_fixed.py check                  # gains = 0 reproduces the production forward; timing; one-gain response
    python pgdband_fixed.py calib 3000 3002 ...    # per box: Gauss-Newton fit of g at the truth -> $OUT/calib_ph{P}{TAG}.npz
    python pgdband_fixed.py build                  # g_bar, covariance, post-fit noise -> $OUT/bank_cal{TAG}.npz
    python pgdband_fixed.py run                    # likelihood at a box (PB_PH): Laplace at the truth [+ Metropolis chain]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1] if len(sys.argv) > 1 else "check"
ARGS = sys.argv[2:]
sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import cosmo3 as C3                                    # noqa: E402
from hyppm.gravity import pgd as PGDM                  # noqa: E402
from hyppm.paint_gather import scatter_multi_scan, gather_multi   # noqa: E402
from hyppm.gravity.split import long_range as lr, short_range_gsum as sg   # noqa: E402

M = C3.M; log = M.log
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm")
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pgdband"); OUT.mkdir(exist_ok=True)
RESD = Path(__file__).resolve().parents[1] / "results"
RES, BOX, DX = M.RES, M.BOX, M.DX
SET = os.environ.get("DM_SET", "_cb")
assert M.FWD == "split" and int(os.environ.get("OM_MF", 1)) == 1 and not os.environ.get("OM_PGDL"), "1x split forward, no OM_PGDL"
GAL = os.environ.get("PB_GAL", "0") == "1"             # galaxy mode (cosmo3_gal_env.sh heft = potential-width HEFT): modes gcalib / grun
t0 = time.time()

EDGES = tuple(float(v) for v in os.environ.get("PB_EDGES", "0.08,0.15,0.25,0.4,0.65").split(","))
KLO = float(os.environ.get("PB_KLO", 0.03))
PK = int(os.environ.get("PB_K", 6))
TAG = os.environ.get("PB_TAG", "")
ALLB = ["3000", "3001", "3002", "3003", "3004", "3005", "3007", "3009", "3011", "3012", "3013", "3014", "3015", "3016", "3017", "3019", "3020", "3021", "3022"]
BANK = PGDM.fit_band_bank(DX, edges=EDGES, k_lo=KLO, sigma_max=float(os.environ.get("PB_SMAX", 40.0)))
NB = len(BANK["C"])
# 2026-11-05 (user: "try these both here on both DM directly and potential-boosted HEFT"): two more FFT-free physical nuisances, appended
# to the parameter vector p = [bank gains (NB) | displacement gains (NH) | growth-history gains (NA)]:
#   PB_DISP=1: Lagrangian displacement counterterm bank, applied after the dynamics on the lattice: Psi -> Psi + sum_j h_j B_j (*) Psi and the
#              same filter on the momenta (so RSD sees a consistent velocity), B_j plain band filters (pgd.fit_filter_bank, edges PB_DEDGES);
#   PB_GROW=n: growth-history gains on every kick, c3 -> c3 (1 + sum_m a_m P_m(t)), P_m Legendre in the step index t in [-1, 1], m = 1..n
#              (no P_0: a constant kick multiplier is exactly the bank's common mode -- the first joint fit diverged on it).
DISP = os.environ.get("PB_DISP", "0") == "1"
DBANK = PGDM.fit_filter_bank(DX, edges=tuple(float(v) for v in os.environ.get("PB_DEDGES", "0.08,0.15,0.25,0.4").split(",")), k_lo=KLO) if DISP else None
NH = len(DBANK["C"]) if DISP else 0
NA = int(os.environ.get("PB_GROW", 0))
NPAR = NB + NH + NA

T3 = C3.Theta3()
_nbody0, lpt2 = M.make_split_nbody()
spec = sg.fit_kernel_potential(1.8, DX)[0]
n = RES ** 3; ch = min(n, 2 ** 21); SHAPE = (RES,) * 3; WO = M.WO_NB
km = M.kgrid(); kf = 2 * onp.pi / BOX
W = onp.full(km.shape[-1], 2.0); W[0] = 1.0; W[-1] = 1.0; W = onp.broadcast_to(W, km.shape)
NORM = BOX ** 3 / RES ** 6


def dens(x):
    return scatter_multi_scan(x, jnp.ones((n, 1), x.dtype), RES, BOX, ch, WO)[0].reshape(SHAPE) - 1.0


def lattice(p1):
    i = jnp.arange(RES, dtype=p1.dtype) * DX + 0.0 * p1[0, 0]
    return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)


def nbody(p1, p2, tab, pv):
    """-> (x, pi). pv = [bank gains | displacement gains | growth gains] (NPAR)."""
    gains = pv[:NB]; consts = tab["consts"]; nst = consts.shape[0]; on = (jnp.arange(nst) >= PK).astype(consts.dtype)
    tt = jnp.linspace(-1.0, 1.0, nst).astype(consts.dtype); leg = [jnp.ones_like(tt), tt, 0.5 * (3 * tt ** 2 - 1), 0.5 * (5 * tt ** 3 - 3 * tt)]
    gro = 1.0 + sum(pv[NB + NH + m] * leg[m + 1] for m in range(NA)) if NA else jnp.ones_like(tt)   # P_1, P_2, ...: time SHAPE only (P_0 = the bank's overall strength: degenerate)

    @jax.checkpoint
    def step(carry, xs):
        x, pi = carry; c, o, gr = xs
        x_mid = x + c[0] * pi
        d = dens(x_mid)
        F = lr.long_range_force_periodic(d, DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2) + sg.force_periodic_potential(d, spec)
        F = F + jax.lax.cond(o > 0, lambda: PGDM.bank_displacement_periodic(d, BANK, gains * o).astype(F.dtype), lambda: jnp.zeros_like(F))
        pi1 = c[2] * pi + c[3] * gr * gather_multi(F, x_mid, RES, BOX, ch, WO)
        return (x_mid + c[1] * pi1, pi1), None
    ini = tab["ini"]; q = lattice(p1)
    (x, pi), _ = jax.lax.scan(step, (q + ini[0] * p1 + ini[1] * p2, p1 + ini[2] * p2), (consts, on, gro))
    if NH:
        hv = pv[NB:NB + NH]
        filt = lambda v: jnp.stack([PGDM.bank_filter_periodic(v.reshape(SHAPE + (3,))[..., a], DBANK, hv) for a in range(3)], -1).reshape(-1, 3)
        x, pi = x + filt(x - q), pi + filt(pi)
    return x, pi


def matter(s, th, gains):
    Sv, _vf, tb = T3.pack(th)
    dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=SHAPE)
    x, _pi = nbody(*lpt2(dL), tb, gains)
    return M.deposit_plain(jnp.mod(x, BOX), jnp.ones((n, 1)), RES, BOX, worder=2)


def Fk(s, th, gains):
    return jnp.fft.rfftn(matter(s, th, gains) - 1.0)


Fk_j = jax.jit(Fk)


HG = float(os.environ.get("PB_FD", 0.05))
FDH = onp.r_[[HG] * NB, [float(os.environ.get("PB_FD_DISP", 0.02))] * NH, [float(os.environ.get("PB_FD_GROW", 0.01))] * NA]


def jvp_j(s, th, gains, j, h=None):
    """(F(gains), dF/dg_j) by a central difference in g_j (the scatter / gather / force pieces are custom_vjp: no forward mode)."""
    h = h or FDH[j]; e = jnp.zeros(NPAR).at[j].set(h)
    Fp, Fm = Fk_j(s, th, gains + e), Fk_j(s, th, gains - e)
    return 0.5 * (Fp + Fm), (Fp - Fm) / (2 * h)


def shell_lab(kmax, width=2):
    e = kf * onp.arange(0.5, kmax / kf + 0.5 + 1e-9, width); e = e[e <= kmax + 1e-12]; lab = onp.full(km.shape, -1)
    for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
        lab[(km >= a) & (km < b)] = i
    return e, lab


def shells(F2, lab, nb):
    return onp.array([float((W * F2)[lab == i].sum() / W[lab == i].sum()) * NORM for i in range(nb)])


def stats(f):
    d = f - 1.0
    return dict(sigma=float(d.std()), skew=float(((d - d.mean()) ** 3).mean() / d.std() ** 3), max=float(d.max()), frac10=float((d > 10).mean()))


def load_box(ph):
    Z = onp.load(R / f"data_ph{ph}{SET}.npz")
    return Z, jnp.asarray(Z["s"]), onp.asarray(Z["th0"])


log(f"[pb] bank: edges {EDGES}, k_lo {KLO}, {NB} bands, {len(BANK['sigmas'])} Gaussians (sigma {BANK['sigmas'][0]:.2f}-{BANK['sigmas'][-1]:.1f} Mpc/h, "
    f"halo {BANK['halo']}), max fit error per band {onp.round(BANK['max_err'], 3)}; gains on steps >= {PK}")

if MODE == "check":
    Z, s, th0 = load_box(os.environ.get("PB_PH", "3001"))
    thj = jnp.asarray(th0); g0 = jnp.zeros(NB)
    m_ref = onp.asarray(jax.jit(lambda s_, t_: M.deposit_plain(jnp.mod(_nbody0(*lpt2(jnp.fft.irfftn(jnp.fft.rfftn(s_) * T3.pack(t_)[0], s=SHAPE)), T3.pack(t_)[2])[0], BOX),
                                                               jnp.ones((n, 1)), RES, BOX, worder=2))(s, thj))
    mz = onp.asarray(jax.jit(matter)(s, thj, g0))
    log(f"[check] gains = 0 vs the production forward: max |diff| {onp.abs(mz - m_ref).max():.2e} (field rms {m_ref.std():.2f}); vs the stored model0 {onp.abs(mz - Z['model0']).max():.2e}")
    sa, sm = stats(Z["abacus"]), stats(mz)
    log(f"[check] ABSOLUTE: Abacus sigma {sa['sigma']:.3f} skew {sa['skew']:+.2f} max {sa['max']:.0f} frac10 {sa['frac10']:.4f}; forward sigma {sm['sigma']:.3f} skew {sm['skew']:+.2f} "
        f"max {sm['max']:.0f} frac10 {sm['frac10']:.4f}")
    f0 = jax.jit(lambda s_, t_: jnp.fft.rfftn(M.deposit_plain(jnp.mod(_nbody0(*lpt2(jnp.fft.irfftn(jnp.fft.rfftn(s_) * T3.pack(t_)[0], s=SHAPE)), T3.pack(t_)[2])[0], BOX), jnp.ones((n, 1)), RES, BOX, worder=2) - 1.0))
    for it in range(2):
        t1 = time.time(); F = f0(s, thj).block_until_ready(); log(f"[check] production forward (no bank) {time.time() - t1:.2f} s")
    for it in range(2):
        t1 = time.time(); F = Fk_j(s, thj, g0).block_until_ready(); log(f"[check] forward with bank {time.time() - t1:.2f} s")
    for it in range(2):
        t1 = time.time(); F, dF = jvp_j(s, thj, g0, 2); dF.block_until_ready(); log(f"[check] jvp (one band) {time.time() - t1:.2f} s")
    e, lab = shell_lab(0.6); nb = len(e) - 1; kc = 0.5 * (e[:-1] + e[1:]); FA = onp.fft.rfftn(Z["abacus"] - 1.0)
    for gv in (0.0, 0.6):
        F = onp.asarray(Fk_j(s, thj, jnp.full(NB, gv)))
        PA, PM, PX = shells(abs(FA) ** 2, lab, nb), shells(abs(F) ** 2, lab, nb), shells((FA * F.conj()).real, lab, nb)
        ix = [int(onp.argmin(abs(kc - v))) for v in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)]
        log(f"[check] all gains {gv}: P_fwd/P_aba at k 0.05..0.5 " + " ".join(f"{PM[i] / PA[i]:.4f}" for i in ix) + "; 1-r " + " ".join(f"{1 - PX[i] / onp.sqrt(PA[i] * PM[i]):.1e}" for i in ix))
        if gv:
            ms = stats(onp.asarray(jnp.fft.irfftn(jnp.asarray(F), s=SHAPE)) + 1.0)
            log(f"[check]   evolved: sigma {ms['sigma']:.3f} skew {ms['skew']:+.2f} max {ms['max']:.0f}")
    for j in range(NB):
        _F, dF = jvp_j(s, thj, jnp.full(NB, 0.6), j); dF = onp.asarray(dF); F = onp.asarray(_F)
        resp = shells((F.conj() * dF).real, lab, nb) / shells(abs(F) ** 2, lab, nb)          # d ln sqrt(P) / d g_j per shell
        log(f"[check] band {j}: d ln A / d g_j at k 0.05..0.5 " + " ".join(f"{resp[i]:+.4f}" for i in ix))
    sys.exit(0)

# ---------------------------------------------------------------------------- calibration on train boxes
KFIT = float(os.environ.get("PB_KFIT", 0.5))
GINIT = os.environ.get("PB_GINIT", "0.6")


def ginit():
    """starting / reference parameter vector: bank gains = PB_GINIT (a number, or 'mean' = the train-mean of the bank-only calibration),
    displacement / growth gains 0."""
    v = onp.zeros(NPAR)
    if GINIT == "mean":
        src = TAG if (OUT / f"calib_ph3000{TAG}.npz").exists() and len(onp.load(OUT / f"calib_ph3000{TAG}.npz")["g"]) >= NB else ""
        v[:NB] = onp.mean([onp.load(OUT / f"calib_ph{p}{src}.npz")["g"][:NB] for p in ALLB if p != "3001"], 0)   # the bank-only calibration of THIS bank
    else:
        v[:NB] = float(GINIT)
    return jnp.asarray(v)

if MODE == "calib":
    Zt = onp.load(R / "tfield_c000_mf1_n18.npz")                               # per-shell weights: the post-T noise of the 9.77 build (shape only)
    e, lab = shell_lab(KFIT); nb = len(e) - 1; kc = 0.5 * (e[:-1] + e[1:])
    Nsh = onp.interp(kc, Zt["k"], Zt["N"]); wN = onp.where(lab >= 0, W * NORM / Nsh[onp.maximum(lab, 0)], 0.0)
    e6, lab6 = shell_lab(0.6); nb6 = len(e6) - 1
    for ph in ARGS:
        Z, s, th0 = load_box(ph); thj = jnp.asarray(th0); Fd = onp.fft.rfftn(Z["abacus"] - 1.0); g = ginit()
        hist = []
        for it in range(int(os.environ.get("PB_ITERS", 3))):
            cols = []; F = None
            for j in range(NPAR):
                F_, dF = jvp_j(s, thj, g, j); cols.append(onp.asarray(dF)); F = onp.asarray(F_)
            r_ = Fd - F
            G = onp.array([[float((wN * (cols[a].conj() * cols[b]).real).sum()) for b in range(NPAR)] for a in range(NPAR)])
            b_ = onp.array([float((wN * (cols[a].conj() * r_).real).sum()) for a in range(NPAR)])
            chi = float((wN * abs(r_) ** 2).sum())
            lam = 1e-3                                       # Levenberg-Marquardt: accept a step only if chi^2 falls
            for _try in range(6):
                dg = onp.linalg.solve(G + lam * onp.diag(onp.diag(G)), b_)
                F1 = onp.asarray(Fk_j(s, thj, g + jnp.asarray(dg))); chi1 = float((wN * abs(Fd - F1) ** 2).sum())
                if chi1 < chi:
                    break
                lam *= 10.0
            hist.append(dict(g=onp.asarray(g).tolist(), chi2=chi, dg=dg.tolist(), lam=lam, chi_new=chi1))
            log(f"[calib] ph{ph} it {it}: chi2 {chi:.1f} -> {chi1:.1f} (lambda {lam:.0e})  g {onp.round(onp.asarray(g), 4)} -> step {onp.round(dg, 4)}  ({time.time() - t0:.0f}s)")
            if chi1 < chi:
                g = g + jnp.asarray(dg)
        F = onp.asarray(Fk_j(s, thj, g)); r_ = Fd - F; chi = float((wN * abs(r_) ** 2).sum())
        PA, PM, PX, PE = (shells(q, lab6, nb6) for q in (abs(Fd) ** 2, abs(F) ** 2, (Fd * F.conj()).real, abs(r_) ** 2))
        F0 = onp.asarray(Fk_j(s, thj, jnp.zeros(NPAR))); P0 = shells(abs(F0) ** 2, lab6, nb6); PX0 = shells((Fd * F0.conj()).real, lab6, nb6); PE0 = shells(abs(Fd - F0) ** 2, lab6, nb6)
        k6 = 0.5 * (e6[:-1] + e6[1:]); ix = [int(onp.argmin(abs(k6 - v))) for v in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)]
        log(f"[calib] ph{ph} FINAL g {onp.round(onp.asarray(g), 4)}, chi2 {chi:.1f} (Fisher sd {onp.round(onp.sqrt(onp.diag(onp.linalg.inv(G))), 4)})")
        log(f"[calib]   P_fwd/P_aba at k 0.05..0.5: no PGD " + " ".join(f"{P0[i] / PA[i]:.4f}" for i in ix) + " | bank " + " ".join(f"{PM[i] / PA[i]:.4f}" for i in ix))
        log(f"[calib]   1-r: no PGD " + " ".join(f"{1 - PX0[i] / onp.sqrt(PA[i] * P0[i]):.2e}" for i in ix) + " | bank " + " ".join(f"{1 - PX[i] / onp.sqrt(PA[i] * PM[i]):.2e}" for i in ix))
        log(f"[calib]   residual power / no-PGD residual: " + " ".join(f"{PE[i] / PE0[i]:.3f}" for i in ix))
        ms = stats(onp.asarray(jnp.fft.irfftn(jnp.asarray(F), s=SHAPE)) + 1.0); sa = stats(Z["abacus"])
        log(f"[calib]   ABSOLUTE evolved: forward+bank sigma {ms['sigma']:.3f} skew {ms['skew']:+.2f} max {ms['max']:.0f} | Abacus sigma {sa['sigma']:.3f} skew {sa['skew']:+.2f} max {sa['max']:.0f}")
        onp.savez(OUT / f"calib_ph{ph}{TAG}.npz", g=onp.asarray(g), G=G, k=k6, P_aba=PA, P_fwd=PM, P_x=PX, P_err=PE, P_fwd0=P0, P_x0=PX0, P_err0=PE0, kfit=KFIT,
                  edges=onp.array(EDGES), k_lo=KLO, pk=PK, hist=json.dumps(hist))
    sys.exit(0)

# ---------------------------------------------------------------------------- likelihood
# Field likelihood on |k| <= PB_KMAX (shells of width 2 k_f), model F(theta, g_l), per-mode noise N_shell (the train boxes' post-fit
# residual), linear nuisances integrated out analytically:
#   columns = bank templates t_j = dF/dg_j (prior N(0, C_g): the gains' box-to-box scatter, noise part removed, + the mean's error)
#           [+ per-band theta-direction model-error templates (PB_BAND=1; 9.79-9.80's construction without T: dF/dtheta_i restricted to
#              k band b, prior N(mu_b, S_b) DEBIASED and jointly calibrated with the bank columns on the train boxes, mode `bandcal`)]
#   U = 1/2 sum w |r|^2 / N - 1/2 b' P (I + A P)^-1 b  (+ const),   r = d - F(theta, g_l) - sum mu_p t_p,  b = X^H W r,  A = X^H W X.
# Templates fixed at (theta0, g_l) on the box's own phases (as 9.79's band templates). PB_LIK: none (g = 0, no columns), gbar (g_l =
# train mean, no columns), gmarg (g_l = mean + columns), gfree (columns with a flat prior: what the data alone can do).
KMAX = float(os.environ.get("PB_KMAX", 0.3))
LIKV = os.environ.get("PB_LIK", "gmarg")
BANDS = onp.array([float(v) for v in os.environ.get("PB_BANDS", "0,0.1,0.15,0.2,0.25,0.3,0.35,0.4").split(",")])
FD_H = onp.array([float(v) for v in os.environ.get("DM_FD", "0.0005,0.005,0.002").split(",")])


def calset(ph):
    tr = [p for p in ALLB if p not in (ph, "3001") and (OUT / f"calib_ph{p}{TAG}.npz").exists()]
    cs = [onp.load(OUT / f"calib_ph{p}{TAG}.npz") for p in tr]
    gs = onp.array([c["g"] for c in cs]); gbar = gs.mean(0); S = onp.cov(gs.T); nt = len(gs)
    Gi = onp.mean([onp.linalg.inv(c["G"]) for c in cs], 0)
    ev, V = onp.linalg.eigh(S - Gi); Ct = (V * onp.maximum(ev, 0)) @ V.T; Cm = Ct + S / nt
    return dict(train=tr, gbar=gbar, S=S, Gi=Gi, Ctrue=Ct, Cm=Cm, n=nt, k=cs[0]["k"], N=onp.mean([c["P_err"] for c in cs], 0),
                N0=onp.mean([c["P_err0"] for c in cs], 0), clipped=int((ev < 0).sum()))


def theta_cols(s, th0, gl):
    """dF/dtheta_i at (theta0, g_l), central differences."""
    out = []
    for i in range(3):
        e = jnp.asarray(onp.eye(3)[i] * FD_H[i])
        out.append((onp.asarray(Fk_j(s, jnp.asarray(th0) + e, gl)) - onp.asarray(Fk_j(s, jnp.asarray(th0) - e, gl))) / (2 * FD_H[i]))
    return out


def setup(ph, kmax, likv, band):
    Z, s, th0 = load_box(ph); cs = calset(ph); e, lab = shell_lab(kmax); nb = len(e) - 1
    assert onp.allclose(cs["k"][:nb], 0.5 * (e[:-1] + e[1:]), rtol=1e-6)
    gl = jnp.asarray(cs["gbar"] if likv != "none" else onp.zeros(NPAR))
    Nsh = (cs["N0"] if likv == "none" else cs["N"])[:nb]
    wN = onp.where(lab >= 0, W * NORM / Nsh[onp.maximum(lab, 0)], 0.0); msk = lab >= 0
    cols, P_, mu = [], [], []
    if likv in ("gmarg", "gfree"):
        for j in range(NPAR):
            cols.append(onp.where(msk, onp.asarray(jvp_j(s, jnp.asarray(th0), gl, j)[1]), 0.0))
        P_.append(cs["Cm"] * float(os.environ.get("PB_CG_SCALE", 1.0)) if likv == "gmarg" else onp.eye(NPAR) * 1e6); mu += [0.0] * NPAR   # PB_CG_SCALE: prior-width scan
    nbd = 0
    if band:
        use = BANDS[1:] <= kmax + 1e-9; tc = theta_cols(s, th0, gl)
        for a, b_ in zip(BANDS[:-1][use], BANDS[1:][use]):
            for i in range(3):
                cols.append(onp.where(msk & (km >= a) & (km < b_), tc[i], 0.0))
        nbd = int(use.sum())
    return dict(Z=Z, s=s, th0=th0, cs=cs, lab=lab, nb=nb, gl=gl, wN=wN, cols=cols, P=P_, nbd=nbd, Nsh=Nsh)


def gram(cols, wN):
    X = onp.stack(cols); n_ = len(cols)
    A = onp.array([[float((wN * (X[p].conj() * X[q]).real).sum()) for q in range(n_)] for p in range(n_)])
    return X, A


def band_prior(ph, kmax):
    """debiased band prior from the train boxes' joint band shifts (mode bandcal), leave-one-out of ph (and 3001)."""
    tr = [p for p in ALLB if p not in (ph, "3001") and (OUT / f"bandcal_ph{p}_k{kmax:g}{TAG}.npz").exists()]
    cs = [onp.load(OUT / f"bandcal_ph{p}_k{kmax:g}{TAG}.npz") for p in tr]
    B = onp.array([c["beta"] for c in cs]); Nn = onp.mean([c["Nbeta"] for c in cs], 0); mu = B.mean(0); Cv = onp.cov(B.T); nt = len(B)
    lam = float(os.environ.get("PB_BSHRINK", 0.3)); Cv = (1 - lam) * Cv + lam * onp.diag(onp.diag(Cv))
    ev, V = onp.linalg.eigh(Cv - Nn); Ct = (V * onp.maximum(ev, 0)) @ V.T
    return mu, Ct + Cv / nt, tr


if MODE == "bandcal":
    # per train box at the truth: beta = the band block of (A + blockdiag(C_g^-1, 0))^-1 b over [bank columns, band theta columns] --
    # the likelihood's own estimator (9.80's joint calibration), with its noise covariance M A M (M = that inverse).
    for ph in ARGS:
        st = setup(ph, KMAX, "gmarg", True); Fd = onp.fft.rfftn(st["Z"]["abacus"] - 1.0)
        F = onp.asarray(Fk_j(st["s"], jnp.asarray(st["th0"]), st["gl"])); r_ = onp.where(st["lab"] >= 0, Fd - F, 0.0)
        X, A = gram(st["cols"], st["wN"]); b_ = onp.array([float((st["wN"] * (X[p].conj() * r_).real).sum()) for p in range(len(X))])
        Pi = onp.zeros_like(A); Pi[:NPAR, :NPAR] = onp.linalg.inv(st["cs"]["Cm"]); Mi = onp.linalg.inv(A + Pi); est = Mi @ b_; Nc = Mi @ A @ Mi
        beta, Nbeta = est[NPAR:], Nc[NPAR:, NPAR:]
        log(f"[bandcal] ph{ph} k {KMAX}: beta(omega_m) per band / noise sd " + " ".join(f"{beta[3 * i] / onp.sqrt(Nbeta[3 * i, 3 * i]):+.2f}" for i in range(st["nbd"])) + f"  ({time.time() - t0:.0f}s)")
        onp.savez(OUT / f"bandcal_ph{ph}_k{KMAX:g}{TAG}.npz", beta=beta, Nbeta=Nbeta, gains_est=est[:NPAR])
    sys.exit(0)

if MODE == "run":
    PH = os.environ.get("PB_PH", "3001"); DATA = os.environ.get("PB_DATA", "abacus"); BAND = os.environ.get("PB_BAND", "0") == "1"
    RTAG = f"ph{PH}_{DATA}_{LIKV}{'_band' if BAND else ''}_k{KMAX:g}{TAG}" + (f"_cg{os.environ['PB_CG_SCALE']}" if os.environ.get("PB_CG_SCALE") else "") + (f"_inj{os.environ['PB_DG_INJ']}" if os.environ.get("PB_DG_INJ") else "") + os.environ.get("PB_RTAG", "")
    st = setup(PH, KMAX, LIKV, BAND); cs = st["cs"]; th0 = st["th0"]; s = st["s"]; lab = st["lab"]
    log(f"[run] {RTAG}: train {len(cs['train'])} boxes; g_l {onp.round(onp.asarray(st['gl']), 4)}; gains sd box-to-box {onp.round(onp.sqrt(onp.diag(cs['S'])), 4)}, "
        f"noise part {onp.round(onp.sqrt(onp.diag(cs['Gi'])), 4)}, marginalised {onp.round(onp.sqrt(onp.diag(cs['Cm'])), 4)} ({cs['clipped']} clipped)")
    if DATA == "abacus":
        Fd = onp.fft.rfftn(st["Z"]["abacus"] - 1.0)
    else:                                                  # self-mock: F(theta0, g_bar + dg), dg ~ N(0, C_true), + noise N per shell, seed PB_SEED
        rg = onp.random.default_rng(int(os.environ.get("PB_SEED", 11))); dg = rg.multivariate_normal(onp.zeros(NPAR), cs["Ctrue"] + 1e-30 * onp.eye(NPAR)) if LIKV != "none" else onp.zeros(NPAR)
        if os.environ.get("PB_DG_INJ"):                     # a GAIN-SHAPED model error: g_bar + PB_DG_INJ x (box-to-box sd) x a fixed random sign pattern
            dg = float(os.environ["PB_DG_INJ"]) * onp.sqrt(onp.diag(cs["S"])) * onp.random.default_rng(99).choice([-1.0, 1.0], NPAR)
        Nfull = onp.interp(km, cs["k"], cs["N"])
        nz = onp.fft.rfftn(rg.standard_normal(SHAPE)) * onp.sqrt(Nfull * RES ** 3 / BOX ** 3)
        Fd = onp.asarray(Fk_j(s, jnp.asarray(th0), st["gl"] + jnp.asarray(dg))) + nz; log(f"[run] mock: dg {onp.round(dg, 4)}")
    Fd = onp.where(lab >= 0, Fd, 0.0)
    cols, P_ = st["cols"], list(st["P"])
    mu = onp.zeros(len(cols))
    if BAND:
        mub, Sb, trb = band_prior(PH, KMAX); P_.append(Sb); mu[len(cols) - len(mub):] = mub
        log(f"[run] band terms ({st['nbd']} bands, {len(trb)} train boxes, debiased): mu(omega_m) " + " ".join(f"{v:+.2e}" for v in mub[0::3]))
    nc = len(cols)
    if nc:
        X, A = gram(cols, st["wN"]); Pm = onp.zeros((nc, nc)); o = 0
        for blk in P_:
            Pm[o:o + len(blk), o:o + len(blk)] = blk; o += len(blk)
        if DATA == "mock" and BAND:                         # control: inject the systematic the debiasing must remove (band mean + a scatter draw)
            rgb = onp.random.default_rng(int(os.environ.get("PB_SEED", 11)) + 1000); nbt = len(mub)
            inj = mub + rgb.multivariate_normal(onp.zeros(nbt), Sb + 1e-30 * onp.eye(nbt)); Fd = Fd + onp.tensordot(inj, X[nc - nbt:], 1)
            log(f"[run] mock: injected band shifts (omega_m) " + " ".join(f"{v:+.2e}" for v in inj[0::3]))
        Fd = Fd - onp.tensordot(mu, X, 1)
        K_ = jnp.asarray(Pm @ onp.linalg.inv(onp.eye(nc) + A @ Pm))
    idx = onp.flatnonzero(lab.ravel() >= 0); idxj = jnp.asarray(idx)          # only the modes inside k_max enter the likelihood
    Fdm = jnp.asarray(Fd.ravel()[idx]); wNm = jnp.asarray(st["wN"].ravel()[idx]); gl = st["gl"]
    if nc:
        Xm = X.reshape(nc, -1)[:, idx]; Xr, Xi = jnp.asarray(Xm.real * st["wN"].ravel()[idx]), jnp.asarray(Xm.imag * st["wN"].ravel()[idx])
    else:
        Xr = Xi = K_ = jnp.zeros((1,))
    log(f"[run] {len(idx)} modes inside k_max; {nc} marginalised columns")

    def U_core(th, Fdm, wNm, Xr, Xi, K_):
        r_ = Fdm - Fk(s, th, gl).ravel()[idxj]
        U0 = 0.5 * jnp.sum(wNm * jnp.abs(r_) ** 2)
        if not nc:
            return U0
        b_ = Xr @ jnp.real(r_) + Xi @ jnp.imag(r_)
        return U0 - 0.5 * b_ @ (K_ @ b_)
    Ucj = jax.jit(U_core)
    U_of = lambda th: Ucj(th, Fdm, wNm, Xr, Xi, K_)
    Uj = U_of
    derived = lambda t_: (float(t_[0] / t_[2] ** 2), float(T3.jit_s8(jnp.asarray(t_))), float(t_[2]))
    LOb = onp.array([0.0851, 1.5, 0.5401]); HIb = onp.array([0.2349, 4.5, 0.8599])
    inside = lambda t_: bool(onp.all(t_ > LOb) and onp.all(t_ < HIb) and 0.1 < t_[0] / t_[2] ** 2 < 0.7)
    f = lambda t_: float(Uj(jnp.asarray(t_)))
    u0 = f(th0); SC = FD_H; H = onp.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            ei, ej = onp.eye(3)[i] * SC[i], onp.eye(3)[j] * SC[j]
            H[i, j] = H[j, i] = (f(th0 + ei + ej) - f(th0 + ei - ej) - f(th0 - ei + ej) + f(th0 - ei - ej)) / (4 * SC[i] * SC[j])
    gU = onp.array([(f(th0 + onp.eye(3)[i] * SC[i]) - f(th0 - onp.eye(3)[i] * SC[i])) / (2 * SC[i]) for i in range(3)])
    w, V = onp.linalg.eigh(H); Cl = (V / onp.maximum(w, 1e-12 * w.max())) @ V.T; sd = onp.sqrt(onp.diag(Cl))
    shift = -onp.linalg.solve(H, gU) if onp.all(w > 0) else onp.zeros(3)
    log(f"[run] Laplace at the truth: sd omega_m {sd[0]:.5f} lnA {sd[1]:.4f} h {sd[2]:.4f}; Newton step = {onp.round(shift / sd, 2)} sigma  ({time.time() - t0:.0f}s)")
    lap = dict(tag=RTAG, U0=u0, H=H.tolist(), g=gU.tolist(), sd=sd.tolist(), pull_newton=(shift / sd).tolist(), gl=onp.asarray(gl).tolist())
    (RESD / f"pgdband_laplace_{RTAG}.json").write_text(json.dumps(lap, indent=1))
    N = int(os.environ.get("PB_N", 0))
    if N:
        rng = onp.random.default_rng(int(os.environ.get("PB_CSEED", 7)))
        th = th0 + float(os.environ.get("PB_OFFSET", 5.0)) * sd * onp.array([-1.0, 1.0, -1.0])
        th = th if inside(th) else th0.copy()
        u = f(th); Cp = (2.38 ** 2 / 3) * Cl; THs, UU, acc = [th.copy()], [u], 0; end_t = float(os.environ.get("PB_END_TIME", 1e18))
        for it in range(1, N + 1):
            if time.time() > end_t:
                log(f"[run] time limit at step {it}"); break
            prop = th + rng.multivariate_normal(onp.zeros(3), Cp)
            if inside(prop):
                up = f(prop)
                if onp.log(rng.random()) < u - up:
                    th, u, acc = prop, up, acc + 1
            THs.append(th.copy()); UU.append(u)
            if it % 200 == 0:
                A_ = onp.array(THs); h2 = A_[len(A_) // 2:]
                log(f"[run] step {it}: acc {acc / it:.2f}; second-half pulls " + " ".join(f"{(h2[:, i].mean() - th0[i]) / h2[:, i].std():+.2f}" for i in range(3)) + f"  ({time.time() - t0:.0f}s)")
                if it >= 400:
                    Cp = (2.38 ** 2 / 3) * onp.cov(A_[it // 2:].T) + 1e-14 * onp.eye(3)
                onp.savez(OUT / f"chain_{RTAG}.npz", th=A_, U=onp.array(UU), th0=th0)
        A_ = onp.array(THs); h2 = A_[len(A_) // 2:]; D = onp.array([derived(t_) for t_ in h2[::4]])
        tru = dict(omega_m=th0[0], lnA=th0[1], h=th0[2], Omega_m=derived(th0)[0], sigma_8=derived(th0)[1])
        post = {k_: [float(h2[:, i].mean()), float(h2[:, i].std())] for i, k_ in enumerate(("omega_m", "lnA", "h"))}
        post.update({k_: [float(D[:, i].mean()), float(D[:, i].std())] for i, k_ in ((0, "Omega_m"), (1, "sigma_8"))})
        pull = {k_: (post[k_][0] - tru[k_]) / post[k_][1] for k_ in post}
        onp.savez(OUT / f"chain_{RTAG}.npz", th=A_, U=onp.array(UU), th0=th0)
        (RESD / f"pgdband_chain_{RTAG}.json").write_text(json.dumps(dict(tag=RTAG, n=len(A_), acc=acc / max(len(A_) - 1, 1), truth=tru, post=post, pull=pull), indent=1))
        log(f"[run] DONE {RTAG}: " + "; ".join(f"{k_} {post[k_][0]:.5f} +- {post[k_][1]:.5f} (pull {pull[k_]:+.2f})" for k_ in post))
    sys.exit(0)

# ============================================================================== galaxies: potential-width HEFT (9.84-9.85 instrument)
# omega_hmc_open's own HEFT channel forward (source cosmo3_gal_env.sh heft: 5 operators, c_1 held, potential-width LOS dispersion D_4 / D0 60
# / alpha 0.6), with ITS dynamics replaced by this file's nbody (bank + displacement + growth nuisances; parameters passed as tab["pb"],
# traced) by patching omega_hmc_open.make_split_nbody before make_model -- no edit of omega_hmc_open. Bias coefficients marginalised
# analytically under the tracer's calibrated prior (BMU, BSD), as cosmo3_dm_fixed's galaxy likelihood; the nuisance parameters J
# (PB_GFREE: dg = displacement + growth, all = also the bank) marginalised along fixed templates with prior N(0, C_p) from either the DM
# calibration (PB_GPRIOR=dm: the SAME physical nuisance, calibrated on matter -- the transfer test) or the galaxy train boxes (gal).
if GAL:
    _lpt2 = lpt2
    _P0 = jnp.zeros(NPAR)
    M.make_split_nbody = lambda: ((lambda p1, p2, tab: nbody(p1, p2, tab, tab.get("pb", _P0))), _lpt2)
    M.make_model(M.pack(M.OM_TRUE)); GCH = M.GALAXY_CH; SPF = M.SPLIT_FIXED
    BMU, BSD = onp.asarray(M.BM_MU)[M.BM_FREE], onp.asarray(M.BM_SD)[M.BM_FREE]; KF = len(M.BM_FREE)
    GTAG = os.environ.get("PB_GTAG", "")
    KG = float(os.environ.get("PB_KMAX", 0.3))
    GN = onp.load(R / os.environ.get("PB_GNOISE", "galnoise_heftthr_n30.npz"))
    GB = sorted({f.name[14:18] for f in R.glob("galdata_sat_ph*.npz")} | {p for p in ALLB if Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph{p}_sat_camb.npz").exists()})
    GFREE = os.environ.get("PB_GFREE", "dg")
    J = list(range(NB, NPAR)) if GFREE == "dg" else list(range(NPAR))

    def GDATA(P_):
        f_ = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph{P_}_sat_camb.npz")
        return onp.load(f_ if f_.exists() else R / f"galdata_sat_ph{P_}.npz")["data"]

    def gparts(s_, th, pv, data_):
        Sv, vf, tb = T3.pack(jnp.asarray(th)); tb = dict(tb, pb=jnp.asarray(pv))
        Gf, dd = SPF(GCH(s_, Sv, vf, tb), jnp.asarray(data_))
        return jnp.fft.rfftn(Gf, axes=(1, 2, 3)), jnp.fft.rfftn(dd)

    def gwts(kmax):
        e, lab = shell_lab(kmax); nb = len(e) - 1; Ns = onp.asarray(GN["N"])[:nb]
        return lab, onp.where(lab >= 0, W * NORM / Ns[onp.maximum(lab, 0)], 0.0)

    def gfit(Gk, dk, wN):
        A = onp.array([[float((wN * (Gk[i].conj() * Gk[j]).real).sum()) for j in range(KF)] for i in range(KF)]); b = onp.array([float((wN * (Gk[i].conj() * dk).real).sum()) for i in range(KF)])
        return onp.linalg.solve(A + onp.diag(1 / BSD ** 2), b + BMU / BSD ** 2)

    def gtemplates(s_, th, pv, data_, x_, idx):
        """d model / d p_i (i in idx) at coefficients x_, central FD: model = data - dd + x . Gf."""
        out = []
        for i in idx:
            e_ = jnp.zeros(NPAR).at[i].set(FDH[i]); gp = gparts(s_, th, pv + e_, data_); gm = gparts(s_, th, pv - e_, data_)
            out.append(onp.asarray((-(gp[1] - gm[1]) + jnp.tensordot(jnp.asarray(x_), gp[0] - gm[0], 1)) / (2 * FDH[i])))
        return out

    def p_ref():
        """reference nuisance vector: bank = DM bank-only train mean; displacement / growth = the DM calibration mean of this set (PB_TAG)
        if PB_GPINIT=dm, else 0."""
        v = onp.asarray(ginit()).copy()
        if os.environ.get("PB_GPINIT", "dm") == "dm" and NPAR > NB:
            v[NB:] = calset("3001")["gbar"][NB:]
        return v

if GAL:
    GBANDS = onp.array([float(v) for v in os.environ.get("PB_GBANDS", "0,0.1,0.2,0.3").split(",")])

    def gprior(ph):
        """galaxy-calibrated nuisance mean and marginalisation covariance over J, leave-one-out of ph and 3001 (files gcalib_*{TAG}{GTAG})."""
        tr = [p for p in GB if p not in (ph, "3001") and (OUT / f"gcalib_ph{p}{TAG}{GTAG}.npz").exists()]
        cs = [onp.load(OUT / f"gcalib_ph{p}{TAG}{GTAG}.npz") for p in tr]; gs = onp.array([c["g"][J] for c in cs])
        pv = onp.asarray(p_ref()).copy(); pv[J] = gs.mean(0); S = onp.cov(gs.T); Gi = onp.mean([c["Ginv"] for c in cs], 0)
        ev, V = onp.linalg.eigh(S - Gi); Cp = (V * onp.maximum(ev, 0)) @ V.T + S / len(gs)
        return pv, Cp * float(os.environ.get("PB_CG_SCALE", 1.0)), dict(n=len(gs), sd=onp.sqrt(onp.diag(S)), noise=onp.sqrt(onp.diag(Gi)))

    def gband_templates(s_, th, pv, data_, x_, lab, kmax):
        """per-band d model / d theta_i at (theta0, pv, x_), central FD, restricted to the bands of GBANDS below kmax."""
        tt = []
        for i in range(3):
            e_ = onp.eye(3)[i] * FD_H[i]; gp = gparts(s_, th + e_, pv, data_); gm = gparts(s_, th - e_, pv, data_)
            tt.append(onp.asarray((-(gp[1] - gm[1]) + jnp.tensordot(jnp.asarray(x_), gp[0] - gm[0], 1)) / (2 * FD_H[i])))
        use = GBANDS[1:] <= kmax + 1e-9
        return [onp.where((km >= a) & (km < b_) & (lab >= 0), tt[i], 0.0) for a, b_ in zip(GBANDS[:-1][use], GBANDS[1:][use]) for i in range(3)]

    def gband_prior(ph):
        tr = [p for p in GB if p not in (ph, "3001") and (OUT / f"gbandcal_ph{p}_k{KG:g}{TAG}{GTAG}.npz").exists()]
        cs = [onp.load(OUT / f"gbandcal_ph{p}_k{KG:g}{TAG}{GTAG}.npz") for p in tr]
        B = onp.array([c["beta"] for c in cs]); Nn = onp.mean([c["Nbeta"] for c in cs], 0); mu = B.mean(0); Cv = onp.cov(B.T)
        lam = float(os.environ.get("PB_BSHRINK", 0.3)); Cv = (1 - lam) * Cv + lam * onp.diag(onp.diag(Cv))
        ev, V = onp.linalg.eigh(Cv - Nn); return mu, (V * onp.maximum(ev, 0)) @ V.T + Cv / len(B), len(B)

if MODE == "gbandcal":
    # per galaxy train box at the truth: the joint estimator over [bias channels (prior), gain templates (galaxy prior, LOO), per-band theta
    # templates (flat)] -> the band block beta and its noise covariance (the likelihood's own estimator, 9.80 / 9.81 construction)
    lab, wN = gwts(KG); th0 = T3.theta_of(M.OM_TRUE); msk = lab >= 0
    for ph in ARGS:
        s = jnp.asarray(onp.load(R / f"s_ph{ph}_cb.npz")["s"]); data_ = GDATA(ph); pv, Cp, _i = gprior(ph)
        Gk, dk = (onp.asarray(a) for a in gparts(s, th0, pv, data_)); x_ = gfit(Gk, dk, wN)
        Tg = gtemplates(s, th0, jnp.asarray(pv), data_, x_, J); Tb = gband_templates(s, th0, jnp.asarray(pv), data_, x_, lab, KG)
        cols = [onp.where(msk, Gk[c], 0.0) for c in range(KF)] + [onp.where(msk, t, 0.0) for t in Tg] + Tb; nc = len(cols); nJ = len(Tg)
        A = onp.array([[float((wN * (cols[a].conj() * cols[b]).real).sum()) for b in range(nc)] for a in range(nc)])
        r0 = dk - onp.tensordot(BMU, Gk, 1); bb = onp.array([float((wN * (cols[a].conj() * r0).real).sum()) for a in range(nc)])
        Pi = onp.zeros((nc, nc)); Pi[:KF, :KF] = onp.diag(1 / BSD ** 2); Pi[KF:KF + nJ, KF:KF + nJ] = onp.linalg.pinv(Cp)
        Mi = onp.linalg.inv(A + Pi); v = Mi @ bb; Nc = Mi @ A @ Mi; o = KF + nJ
        beta, Nbeta = v[o:], Nc[o:, o:]
        log(f"[gbandcal] ph{ph}: beta(omega_m) per band / noise sd " + " ".join(f"{beta[3 * i] / onp.sqrt(Nbeta[3 * i, 3 * i]):+.2f}" for i in range(len(beta) // 3)) + f"  ({time.time() - t0:.0f}s)")
        onp.savez(OUT / f"gbandcal_ph{ph}_k{KG:g}{TAG}{GTAG}.npz", beta=beta, Nbeta=Nbeta)
    sys.exit(0)

if MODE == "gcalib":
    lab, wN = gwts(KG); th0 = T3.theta_of(M.OM_TRUE); msk = lab >= 0
    for ph in ARGS:
        s = jnp.asarray(onp.load(R / f"s_ph{ph}_cb.npz")["s"]); data_ = GDATA(ph); pv = onp.asarray(p_ref()).copy()
        for it in range(int(os.environ.get("PB_ITERS", 3))):
            Gk, dk = (onp.asarray(a) for a in gparts(s, th0, pv, data_)); x_ = gfit(Gk, dk, wN)
            T = gtemplates(s, th0, jnp.asarray(pv), data_, x_, J)
            cols = [onp.where(msk, Gk[c], 0.0) for c in range(KF)] + [onp.where(msk, t, 0.0) for t in T]; nc = len(cols)
            A = onp.array([[float((wN * (cols[a].conj() * cols[b]).real).sum()) for b in range(nc)] for a in range(nc)])
            r_ = dk - onp.tensordot(x_, Gk, 1); bb = onp.array([float((wN * (cols[a].conj() * r_).real).sum()) for a in range(nc)])
            Pi = onp.zeros((nc, nc)); Pi[:KF, :KF] = onp.diag(1 / BSD ** 2); rhs = bb.copy()
            # increments: dx (prior pulls x toward BMU), dp (flat)
            rhs[:KF] += (BMU - x_) / BSD ** 2
            Minv = onp.linalg.inv(A + Pi); chi = float((wN * abs(r_) ** 2).sum()); lam = 1e-3
            for _try in range(6):
                Dm = onp.zeros(nc); Dm[KF:] = lam * onp.diag(A)[KF:]
                v = onp.linalg.solve(A + Pi + onp.diag(Dm), rhs); pv1 = pv.copy(); pv1[J] = pv[J] + v[KF:]
                Gk1, dk1 = (onp.asarray(a) for a in gparts(s, th0, pv1, data_)); x1 = gfit(Gk1, dk1, wN); chi1 = float((wN * abs(dk1 - onp.tensordot(x1, Gk1, 1)) ** 2).sum())
                if chi1 < chi:
                    break
                lam *= 10.0
            log(f"[gcalib] ph{ph} it {it}: chi2 {chi:.1f} -> {chi1:.1f} (lambda {lam:.0e}); p[J] {onp.round(pv[J], 4)} -> step {onp.round(v[KF:], 4)} (Fisher sd {onp.round(onp.sqrt(onp.diag(Minv)[KF:]), 4)})  ({time.time() - t0:.0f}s)")
            if chi1 < chi:
                pv = pv1
        onp.savez(OUT / f"gcalib_ph{ph}{TAG}{GTAG}.npz", g=pv, Ginv=Minv[KF:, KF:], J=onp.array(J), x=x_, chi2=chi)
    sys.exit(0)

if MODE == "grun":
    PH = os.environ.get("PB_PH", "3001"); GLIK = os.environ.get("PB_GLIK", "marg"); GPRIOR = os.environ.get("PB_GPRIOR", "dm")
    RTAG = f"gal_ph{PH}_{GLIK}_{GPRIOR}{'_band' if os.environ.get('PB_BAND', '0') == '1' else ''}_k{KG:g}{TAG}{GTAG}" + os.environ.get("PB_RTAG", "")
    th0 = onp.asarray(T3.theta_of(M.OM_TRUE)); s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); data_ = GDATA(PH)
    lab, wN = gwts(KG); msk = lab >= 0
    if GLIK == "nobank":                                   # the 9.84 forward itself (no bank, no nuisance)
        pv = onp.zeros(NPAR); Jm = []
    elif GPRIOR == "gal":                                  # galaxy-train calibration of J (leave-one-out)
        pv, Cp, inf_ = gprior(PH); Jm = J if GLIK == "marg" else []
        log(f"[grun] galaxy-calibrated J from {inf_['n']} boxes: mean {onp.round(pv[J], 4)}, box-to-box sd {onp.round(inf_['sd'], 4)}, noise {onp.round(inf_['noise'], 4)}")
    else:                                                  # DM calibration of the same nuisance set (PB_TAG), leave-one-out of PH
        cs_ = calset(PH); pv = onp.asarray(cs_["gbar"]).copy(); Cp = cs_["Cm"][onp.ix_(J, J)] * float(os.environ.get("PB_CG_SCALE", 1.0)); Jm = J if GLIK == "marg" else []
    log(f"[grun] {RTAG}: p {onp.round(pv, 4)}; marginalised {len(Jm)} nuisance columns" + (f", prior sd {onp.round(onp.sqrt(onp.diag(Cp)), 4)}" if Jm else ""))
    Gk0, dk0 = (onp.asarray(a) for a in gparts(s, th0, pv, data_)); x0 = gfit(Gk0, dk0, wN)
    T = gtemplates(s, th0, jnp.asarray(pv), data_, x0, Jm) if Jm else []
    GBAND = os.environ.get("PB_BAND", "0") == "1"; nJm = len(T)
    if GBAND:                                              # debiased, jointly calibrated per-band theta-direction terms (gbandcal), LOO
        mub, Sb, nbt = gband_prior(PH); T = T + gband_templates(s, th0, jnp.asarray(pv), data_, x0, lab, KG)
        log(f"[grun] band terms from {nbt} galaxy train boxes (debiased): mu(omega_m) " + " ".join(f"{v:+.2e}" for v in mub[0::3]))
    idx = onp.flatnonzero(msk.ravel()); idxj = jnp.asarray(idx); wNm = jnp.asarray(wN.ravel()[idx]); nT = len(T); nc = KF + nT
    Tm = jnp.asarray(onp.stack([t.ravel()[idx] for t in T])) if nT else None
    Pc = onp.zeros((nc, nc)); Pc[:KF, :KF] = onp.diag(BSD ** 2); mpr = onp.zeros(nc); mpr[:KF] = BMU
    if nJm:
        Pc[KF:KF + nJm, KF:KF + nJm] = Cp
    if GBAND:
        Pc[KF + nJm:, KF + nJm:] = Sb; mpr[KF + nJm:] = mub
    Pj, mj, I_ = jnp.asarray(Pc), jnp.asarray(mpr), jnp.eye(nc)
    pvj = jnp.asarray(pv)

    def U_of(th):
        Gk, dk = gparts(s, th, pvj, data_)
        X = Gk.reshape(KF, -1)[:, idxj]
        if nT:
            X = jnp.concatenate([X, Tm])
        r0 = dk.ravel()[idxj] - mj @ X
        b = (jnp.real(X) * wNm) @ jnp.real(r0) + (jnp.imag(X) * wNm) @ jnp.imag(r0)
        A = (jnp.real(X) * wNm) @ jnp.real(X).T + (jnp.imag(X) * wNm) @ jnp.imag(X).T
        return float(0.5 * jnp.sum(wNm * jnp.abs(r0) ** 2) - 0.5 * b @ (Pj @ jnp.linalg.solve(I_ + A @ Pj, b)) + 0.5 * jnp.linalg.slogdet(I_ + A @ Pj)[1])
    f = U_of; SC = FD_H; H = onp.zeros((3, 3)); u0 = f(th0)
    for i in range(3):
        for j in range(i, 3):
            ei, ej = onp.eye(3)[i] * SC[i], onp.eye(3)[j] * SC[j]
            H[i, j] = H[j, i] = (f(th0 + ei + ej) - f(th0 + ei - ej) - f(th0 - ei + ej) + f(th0 - ei - ej)) / (4 * SC[i] * SC[j])
    gU = onp.array([(f(th0 + onp.eye(3)[i] * SC[i]) - f(th0 - onp.eye(3)[i] * SC[i])) / (2 * SC[i]) for i in range(3)])
    w, V = onp.linalg.eigh(H); ok = bool(onp.all(w > 0)); Cl = (V / onp.maximum(w, 1e-12 * abs(w).max())) @ V.T; sd = onp.sqrt(onp.abs(onp.diag(Cl)))
    shift = -onp.linalg.solve(H, gU) if ok else onp.zeros(3)
    log(f"[grun] Laplace at the truth: Hessian PD {ok}, inverse condition {w.min() / w.max():.1e}; sd omega_m {sd[0]:.5f} lnA {sd[1]:.4f} h {sd[2]:.4f}; "
        f"Newton step = {onp.round(shift / sd, 2)} sigma  ({time.time() - t0:.0f}s)")
    (RESD / f"pgdband_laplace_{RTAG}.json").write_text(json.dumps(dict(tag=RTAG, U0=u0, H=H.tolist(), g=gU.tolist(), sd=sd.tolist(), pull_newton=(shift / sd).tolist(),
                                                                        pv=pv.tolist(), cond=float(w.min() / w.max())), indent=1))
    sys.exit(0)
