"""SAMPLING_RESULTS 9.32: Omega_m from the galaxy POWER SPECTRUM with the phases MARGINALISED BY SIMULATION (9.15's SBI "A")
and the HEFT coefficients FREE (c_1 = 1 held), on a LARGER box (default 500 Mpc/h, 256^3, dx 1.95; split forward, forwards only).

Each simulation stores the cross-multipoles of its 5 HEFT channels + its noise field (a 6th channel with coefficient 1) and their
means, so the summary of ANY coefficient vector c is exact:  P_l(c) = c~^T X_l c~ / (c~ . m)^2,  c~ = (c, 1)  (the field normalised
by its own mean, as 9.15). Summary y = (log P0, P2) in bins of OM_SBI_DK k_f (default 2) to OM_PK_KMAX (0.4). Likelihood A of 9.15
v2 at every Omega_m node for the given c: per-node sample mean and OAS-shrunk, Hartlap-corrected covariance, log det included,
log L cubic-splined between nodes; (Omega_m, c) sampled by adaptive Metropolis.

    python omega_pk_sbi_bias.py sims W NW        (GPU worker W of NW: the nodes x seeds grid -> $PSCRATCH/hyppm_runs/omega_pksbib_<tag>/)
    python omega_pk_sbi_bias.py mocks            (GPU: OM_SBI_NMOCK truth realisations at Omega_m = OM_TRUE, c = OM_C)
    python omega_pk_sbi_bias.py infer MOCK PRIOR  (numpy: held-c grid + free-c chains for mock index MOCK, prior wide|phys)
    python omega_pk_sbi_bias.py abacal           (GPU, 9.43: the Abacus data test. Abacus's own ICs through THIS forward, train + test boxes:
                                                  S3 coefficients refit on the train boxes, residual power P_e(k, mu), the boxes' data summaries)
Env: OM_RES (256), OM_BOX (500), OM_SBI_NODES (0.15:0.7001:0.025), OM_SBI_NSEED (128), OM_SBI_NMOCK (5), OM_SBI_TAG.
OM_SBI_ABS=1 (9.43): the absolute field, no own-mean normalisation -- a coefficient fit to delta_T has c . m != 1 (1.12 for S3), which the own-mean
form turns into a power error; the noise channel is coloured by abacal's P_e(k, mu) and its coefficient a is a nuisance (a = 1 held; N(1, 0.15) free).
OM_SBI_REL=1 (with ABS, infer only): the field's OWN-MEAN dependence on Omega_m restored, c . G x (c . m_fid) / (c . m(Omega_m)): half of the self-mocks' constraining power
(forecast sigma 0.0069 vs 0.0134), an assumption about the tracer's number density rather than clustering. OM_SBI_KCUT: drop the bins above this k. OM_SBI_HELDONLY=1: no chains.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
RES = int(os.environ.setdefault("OM_RES", "256")); BOX = float(os.environ.setdefault("OM_BOX", "500.0"))
os.environ.setdefault("OM_NC", str(RES))
KMAX = float(os.environ.get("OM_PK_KMAX", 0.4)); DKF = int(os.environ.get("OM_SBI_DK", 2))
NODES = onp.arange(*[float(v) for v in os.environ.get("OM_SBI_NODES", "0.15:0.7001:0.025").split(":")])
NSEED = int(os.environ.get("OM_SBI_NSEED", 128)); NMOCK = int(os.environ.get("OM_SBI_NMOCK", 5))
TAG = os.environ.get("OM_SBI_TAG", f"{os.environ.get('OM_TRACER', 'heft')}_r{RES}_b{BOX:g}")   # 9.37: S3 too (7 channels + noise)
OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/omega_pksbib_{TAG}")
OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(*a, flush=True)
ABS = os.environ.get("OM_SBI_ABS", "0") == "1"
TRAIN, TEST = ["3000", "3002", "3004", "3007", "3011"], ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]


def gpu_setup():
    os.environ.setdefault("OM_BIAS_MARG", "1"); os.environ.setdefault("OM_LIK_GPYR", "2"); os.environ["OM_PARAM"] = "whitened"
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
    import jax
    import jax.numpy as jnp
    import omega_hmc_open as M
    PO = M.Posterior()                                 # builds the model (and runs the absolute startup check on its mock)
    kf = 2 * onp.pi / BOX
    k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij")
    km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = onp.where(km > 0, kz / onp.where(km > 0, km, 1.0), 0.0)   # LOS axis 2
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    ed = kf * (0.5 + DKF * onp.arange(int((KMAX / kf - 0.5) / DKF) + 1))
    ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1); nb = len(ed) - 1
    cnt = onp.bincount(ib[ok], w[ok], nb)
    ibj, wj, L2j = jnp.asarray(onp.where(ok, ib, nb)), jnp.asarray(onp.where(ok, w, 0.0)), jnp.asarray(0.5 * (3 * mu ** 2 - 1))
    norm = BOX ** 3 / RES ** 6
    sig_n = 1.0 / onp.sqrt(M.N_BAR * M.DX ** 3)

    @jax.jit
    def cross(G):
        F = jax.vmap(jnp.fft.rfftn)(G); K = G.shape[0]
        def one(i, j):
            P = (F[i] * jnp.conj(F[j])).real * norm * wj
            return jnp.stack([jax.ops.segment_sum(P.ravel(), ibj.ravel(), nb + 1)[:-1],
                              5 * jax.ops.segment_sum((P * L2j).ravel(), ibj.ravel(), nb + 1)[:-1]])
        X = jnp.stack([jnp.stack([one(i, j) for j in range(K)], -1) for i in range(K)], -1)
        return X / jnp.asarray(cnt)[None, :, None, None], jnp.mean(G, axis=(1, 2, 3))

    filt = None
    if ABS and MODE != "abacal":                       # the noise colour: sqrt(P_e(k, mu) n_bar), bilinear in (k, |mu|) on abacal's table
        from scipy.interpolate import RegularGridInterpolator
        z_ = onp.load(OUT / "abacal.npz")
        ip = RegularGridInterpolator((z_["kc"], z_["muc"]), z_["Pe"], bounds_error=False, fill_value=None, method="linear")
        Pe_ = ip(onp.stack([onp.clip(km, z_["kc"][0], z_["kc"][-1]), onp.clip(onp.abs(mu), z_["muc"][0], z_["muc"][-1])], -1))
        filt = jnp.asarray(onp.where(km > 0, onp.sqrt(onp.maximum(Pe_, 0.0) * M.N_BAR), 0.0))

    def channels(om, s, nseed):
        p = M.pack(float(om))
        G = M.GALAXY_CH(jnp.asarray(s), p["sqrt_var"], p["vfac"], p["tab"])
        n = jnp.asarray(onp.random.default_rng(nseed).standard_normal(M.SHAPE) * sig_n)
        if filt is not None:
            n = jnp.fft.irfftn(jnp.fft.rfftn(n) * filt, s=M.SHAPE)
        return cross(jnp.concatenate([G, n[None]]))
    meta = dict(kc=0.5 * (ed[1:] + ed[:-1]), cnt=cnt, n_bar=M.N_BAR, c_true=onp.asarray(M.BM_C_ALL), om_true=M.OM_TRUE, res=RES, box=BOX)
    if MODE == "abacal":
        return M, channels, meta, cross, (km, mu, w, ed, cnt)
    return M, channels, meta


if MODE == "abacal":
    import abacus_tracer_validation as AV
    from hyppm import calibration
    import jax.numpy as jnp
    M, channels, meta, cross, (km, mu, w, ed, cnt) = gpu_setup()
    t0 = time.time()
    KFIT = float(os.environ.get("OM_ABA_KFIT", 0.4)); hod = os.environ.get("OM_ABA_HOD", "sat")
    p = M.pack(M.OM_TRUE); sv = onp.asarray(p["sqrt_var"]); c_ = M.build_cosmo(M.OM_TRUE).cosmo
    # Abacus's ICs at z = 99 assume radiation in the growth, our D has none: through our D they read sigma_8 = 1.0191 +- 0.0019 x the cosmology's (9 boxes;
    # the ODE's no-radiation / radiation ratio is 1.0165). The true z = 0 amplitude is the cosmology's, which the inference holds fixed: divide it out.
    fac = float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / float(os.environ.get("OM_ABA_AMP", 1.0191))
    sel = (km > 0) & (km <= KFIT); wsel = w[sel]
    F = {}; yd = {}; ng = {}
    for ph in TRAIN + TEST:
        dL = AV.load_ic(ph) * fac
        s8, s8e = float(calibration.sigma_R(dL, BOX, 8.0)), float(calibration.expected_sigma_R(p["P"], BOX, 8.0))
        s = onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=M.SHAPE)
        G = onp.asarray(M.GALAXY_CH(jnp.asarray(s), p["sqrt_var"], p["vfac"], p["tab"]))
        T = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")[f"T_{hod}"].astype(onp.float64)
        ng[ph] = float(T.sum()); d = T / T.mean() - 1.0
        X, _ = cross(jnp.asarray(d[None]))
        yd[ph] = onp.asarray(X)[:, :, 0, 0]
        F[ph] = dict(T=onp.fft.rfftn(d)[sel], O=onp.stack([onp.fft.rfftn(g)[sel] for g in G]), m=G.mean((1, 2, 3)))
        # ---- the CLAUDE.md absolute checks, on this box and this forward
        log(f"[abacal] ph{ph}: ABSOLUTE sigma_8(delta_L) {s8:.4f} vs band-limited {s8e:.4f}; n_gal {ng[ph] / BOX ** 3:.3e}; "
            f"data sigma(delta) {d.std():.3f} skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f}; field mean of the channels {onp.round(F[ph]['m'], 3)}  ({time.time() - t0:.0f}s)")
    K = F[TRAIN[0]]["O"].shape[0]
    A = sum(((F[ph]["O"] * wsel) @ F[ph]["O"].conj().T).real for ph in TRAIN)
    b = sum(((F[ph]["O"] * wsel) @ F[ph]["T"].conj()).real for ph in TRAIN)
    c_fit = onp.linalg.solve(A, b); mbar = onp.mean([F[ph]["m"] for ph in TRAIN], 0)
    log(f"[abacal] S3 coefficients refit on {TRAIN} at k <= {KFIT} on this forward: {onp.round(c_fit, 4)}; c . m = {c_fit @ mbar:.4f}; "
        f"the CIC / Zel'dovich harness's: {onp.round(meta['c_true'], 4)}")
    # ---- residual power in (k, |mu|): the data's noise for the sims, the summary bins' k and five mu bins
    kk, mm = km[sel], onp.abs(mu[sel]); ib = onp.digitize(kk, ed) - 1; nmu = 5
    imu = onp.minimum((mm * nmu).astype(int), nmu - 1); nb = len(ed) - 1; norm = BOX ** 3 / RES ** 6
    def pe_of(ph):
        e = F[ph]["T"] - c_fit @ F[ph]["O"]
        n_ = onp.zeros((nb, nmu)); P_ = onp.zeros((nb, nmu)); ok = (ib >= 0) & (ib < nb)
        onp.add.at(n_, (ib[ok], imu[ok]), wsel[ok]); onp.add.at(P_, (ib[ok], imu[ok]), (wsel * onp.abs(e) ** 2 * norm)[ok])
        return P_, n_
    Pt = sum(pe_of(ph)[0] for ph in TRAIN); Nt = sum(pe_of(ph)[1] for ph in TRAIN); Pe = Pt / onp.maximum(Nt, 1.0); Pe = onp.where(Nt > 0, Pe, (Pt.sum(1, keepdims=True) / onp.maximum(Nt.sum(1, keepdims=True), 1.0)))
    kc = 0.5 * (ed[1:] + ed[:-1]); muc = (onp.arange(nmu) + 0.5) / nmu
    shot = BOX ** 3 / onp.mean([ng[ph] for ph in TRAIN])
    log("[abacal] P_e / P_shot (1/n), k rows, |mu| columns:")
    for i in range(0, nb, 3):
        log(f"   k {kc[i]:.3f}: {onp.round(Pe[i] / shot, 2)}")
    # ---- gate: on every box, the data summary vs this forward at the TRUE ICs with c_fit, plus the mean residual power
    Pe_iso = (Pt / onp.maximum(Nt, 1.0) * Nt / onp.maximum(Nt.sum(1, keepdims=True), 1.0)).sum(1)
    for ph in TRAIN + TEST:
        f_ = c_fit @ F[ph]["O"]
        n_, x0, x2, tx = [onp.zeros(nb) for _ in range(4)]
        ok = (ib >= 0) & (ib < nb); L2 = 0.5 * (3 * mm ** 2 - 1)
        onp.add.at(n_, ib[ok], wsel[ok]); onp.add.at(x0, ib[ok], (wsel * onp.abs(f_) ** 2 * norm)[ok])
        onp.add.at(tx, ib[ok], (wsel * (f_ * F[ph]["T"].conj()).real * norm)[ok])
        P_m = x0 / n_; P_x = tx / n_; P_d = yd[ph][0][:nb]
        r_ = P_x / onp.sqrt(onp.maximum(P_m * onp.maximum(P_d, 1e-30), 1e-30))
        g = [(0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
        s_ = "; ".join(f"k {a:.2f}-{b_:.2f}: P_data / (P_model + P_e) {onp.mean(P_d[(kc >= a) & (kc < b_)] / (P_m + Pe_iso)[(kc >= a) & (kc < b_)]):.3f}, r {onp.mean(r_[(kc >= a) & (kc < b_)]):.3f}" for a, b_ in g)
        log(f"[abacal] {'TRAIN' if ph in TRAIN else 'TEST '} ph{ph}: {s_}")
    onp.savez(OUT / "abacal.npz", c_fit=c_fit, mbar=mbar, Pe=Pe, Nmodes=Nt, kc=kc, muc=muc, shot=shot, ng=onp.array([ng[ph] for ph in TRAIN + TEST]), boxes=onp.array(TRAIN + TEST),
              **{f"y_{ph}": yd[ph] for ph in TRAIN + TEST})
    log(f"[abacal] done ({time.time() - t0:.0f}s)")
    sys.exit(0)

if MODE in ("sims", "mocks"):
    ARGS = sys.argv[2:]                                # read before gpu_setup trims sys.argv for the harness import
    M, channels, meta = gpu_setup()
    if not (OUT / "meta.npz").exists():
        onp.savez(OUT / "meta.npz", nodes=NODES, **meta)
    t0 = time.time()
    if MODE == "sims":
        W, NW = int(ARGS[0]), int(ARGS[1])
        jobs = [(g, r) for g in range(len(NODES)) for r in range(NSEED)][W::NW]
        for n_, (g, r) in enumerate(jobs):
            f = OUT / f"sim_g{g:02d}_r{r:03d}.npz"
            if f.exists():
                continue
            s = onp.random.default_rng(1_000_000 + 1000 * g + r).standard_normal(M.SHAPE)
            X, m = channels(NODES[g], s, 2_000_000 + 1000 * g + r)
            onp.savez(str(f) + ".tmp.npz", X=onp.asarray(X, onp.float64), m=onp.asarray(m, onp.float64)); os.replace(str(f) + ".tmp.npz", f)
            if n_ % 50 == 0:
                log(f"[sbi] worker {W}: {n_ + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    else:
        for k in range(NMOCK):
            s = onp.random.default_rng(k).standard_normal(M.SHAPE)       # the field-level mocks' convention: phases seed k
            X, m = channels(M.OM_TRUE, s, 12345 + k)
            onp.savez(OUT / f"mock_{k}.npz", X=onp.asarray(X, onp.float64), m=onp.asarray(m, onp.float64))
        log(f"[sbi] {NMOCK} mocks at Omega_m {M.OM_TRUE} ({time.time() - t0:.0f}s)")
    log(f"[sbi] {MODE} done ({time.time() - t0:.0f}s)")
    sys.exit(0)

# ============================================================================== infer (numpy)
from scipy.interpolate import CubicSpline  # noqa: E402

REL = os.environ.get("OM_SBI_REL", "0") == "1"; KCUT = float(os.environ.get("OM_SBI_KCUT", 0.0)); HELDONLY = os.environ.get("OM_SBI_HELDONLY", "0") == "1"
VAR = ("_rel" if REL else "") + (f"_k{KCUT:g}" if KCUT else "")
meta = onp.load(OUT / "meta.npz"); nodes = meta["nodes"]; c_true = meta["c_true"]; OMT = float(meta["om_true"])
G = len(nodes)
XS = onp.array([[onp.load(OUT / f"sim_g{g:02d}_r{r:03d}.npz")["X"] for r in range(NSEED)] for g in range(G)])   # (G, R, 2, nb, 6, 6)
MS = onp.array([[onp.load(OUT / f"sim_g{g:02d}_r{r:03d}.npz")["m"] for r in range(NSEED)] for g in range(G)])   # (G, R, 6)
mk = sys.argv[2] if ABS else int(sys.argv[2]); prior = sys.argv[3] if len(sys.argv) > 3 else "wide"
if ABS:                                                 # sys.argv[2] is the Abacus box (a phase); c_true = abacal's train-box refit
    zc = onp.load(OUT / "abacal.npz"); c_true = zc["c_fit"]; Xo, mo = None, None
    if sys.argv[2].startswith("m"):                    # a self-mock from `mocks` (same forward, c_fit, a = 1): the method's control on the same likelihood
        z_ = onp.load(OUT / f"mock_{sys.argv[2][1:]}.npz"); ct_ = onp.r_[c_true, 1.0]; y_abs = onp.einsum("lbij,i,j->lb", z_["X"], ct_, ct_)
    else:
        y_abs = zc[f"y_{sys.argv[2]}"]
else:
    zm = onp.load(OUT / f"mock_{mk}.npz"); Xo, mo = zm["X"], zm["m"]
nb = XS.shape[3]; R = XS.shape[1]
KEEP = onp.r_[meta["kc"] <= KCUT, meta["kc"] <= KCUT] if KCUT else onp.ones(2 * nb, bool)
p_dim = int(KEEP.sum()); MFID = MS[onp.argmin(onp.abs(nodes - OMT)), :, :-1].mean(0)
hart = (R - p_dim - 2) / (R - 1)
# HEFT: c_1 = 1 held (project default); S3 (9.37): all 7 coefficients free
S3 = len(c_true) == 7
FREE = list(range(7)) if S3 else [1, 2, 3, 4]
NF = len(FREE) + (1 if ABS else 0); ND = NF + 1        # ABS: the noise coefficient a is the last sampled parameter
MU = dict(wide=(c_true.copy() if S3 else onp.array([1, 0, 0, 0.])), phys=c_true[FREE])[prior]
if ABS:
    MU = onp.r_[MU, 1.0]
# physical widths = the field-level runs' (HEFT 9.30; S3 9.36: ~5x the data's posterior sd at the true phases)
SD = dict(wide=(onp.ones(7) if S3 else onp.array([5, 1, 1, 5.])),
          phys=(onp.array([0.25, 0.25, 0.4, 0.3, 0.35, 0.6, 0.1]) if S3 else onp.array([0.2, 0.1, 0.1, 0.5])))[prior]
if ABS:
    SD = onp.r_[SD, 0.15]


def feat(X, m, ct):
    """(..., 2, nb, 6, 6), (..., 6) -> (..., 2 nb): (log P0, P2) of the field c~ . channels, normalised by its own mean."""
    if ABS and REL:
        kap = (ct[:-1] @ MFID) / (m[..., :-1] @ ct[:-1])
        cc = onp.concatenate([kap[..., None] * ct[:-1], onp.full(kap.shape + (1,), ct[-1])], -1)
        q = onp.einsum("...lbij,...i,...j->...lb", X, cc, cc)
    else:
        q = onp.einsum("...lbij,i,j->...lb", X, ct, ct)
    if not ABS:
        q = q / (m @ ct)[..., None, None] ** 2
    return onp.concatenate([onp.log(q[..., 0, :]), q[..., 1, :]], -1)[..., KEEP]


def oas(Z):
    n, p = Z.shape
    S = onp.cov(Z, rowvar=False)
    mu_ = onp.trace(S) / p; tr2 = onp.trace(S @ S); trs2 = onp.trace(S) ** 2
    rho = min(1.0, ((1 - 2 / p) * tr2 + trs2) / ((n + 1 - 2 / p) * (tr2 - trs2 / p)))
    return (1 - rho) * S + rho * onp.diag(onp.diag(S))


def loglik_nodes(c, a=1.0):
    ct = onp.r_[c, a]
    if ABS:
        Y = feat(XS, MS, ct)
        if not onp.isfinite(Y).all():
            return None
        y = onp.concatenate([onp.log(y_abs[0]), y_abs[1]])[KEEP]
    else:
        if (MS @ ct).min() <= 0 or (mo @ ct) <= 0:
            return None
        Y = feat(XS, MS, ct); y = feat(Xo, mo, ct)
    ll = onp.empty(G)
    for g in range(G):
        C = oas(Y[g]); r = y - Y[g].mean(0)
        L = onp.linalg.cholesky(C)
        v = onp.linalg.solve(L, r)
        ll[g] = -0.5 * hart * (v @ v) - onp.sum(onp.log(onp.diag(L)))
    return ll


def nlp(th, held=False):
    om = th[0]
    if not (nodes[0] <= om <= nodes[-1]):
        return onp.inf
    c = onp.array(c_true, float)
    a = 1.0
    if not held:
        c[FREE] = th[1:len(FREE) + 1]
        if ABS:
            a = th[-1]
    ll = loglik_nodes(c, a)
    if ll is None:
        return onp.inf
    v = -float(CubicSpline(nodes, ll)(om))
    return v if held else v + 0.5 * onp.sum(((th[1:] - MU) / SD) ** 2)


t0 = time.time()
res = dict(mock=mk, prior=prior, nodes=nodes.tolist(), nseed=R, nb=nb, hartlap=hart, om_true=OMT, res=int(meta["res"]), box=float(meta["box"]))
llh = loglik_nodes(c_true)                             # held c: one evaluation gives the whole curve
fine = onp.linspace(nodes[0], nodes[-1], 2001); lf = CubicSpline(nodes, llh)(fine)
ph = onp.exp(lf - lf.max()); ph /= onp.trapezoid(ph, fine)
mh = onp.trapezoid(fine * ph, fine); sh = onp.sqrt(onp.trapezoid((fine - mh) ** 2 * ph, fine))
res["held"] = dict(mean=mh, sd=sh)
if ABS:                                                # goodness of fit against the data, absolute: chi^2 of the data at the best node (dof 2 nb)
    ct_ = onp.r_[c_true, 1.0]; Yh = feat(XS, MS, ct_); y_ = onp.concatenate([onp.log(y_abs[0]), y_abs[1]])[KEEP]; gb = int(onp.argmax(llh))
    C_ = onp.cov(Yh[gb], rowvar=False); r_ = y_ - Yh[gb].mean(0); chi2 = float(hart * r_ @ onp.linalg.solve(oas(Yh[gb]), r_))
    res["held"].update(chi2=chi2, dof=p_dim, node=float(nodes[gb]))
    gf = onp.argmin(onp.abs(nodes - OMT)); r0 = y_ - Yh[gf].mean(0); res["held"]["chi2_fid"] = float(hart * r0 @ onp.linalg.solve(oas(Yh[gf]), r0))
    log(f"[sbi] {mk}: chi^2 of the data at node {nodes[gb]:.4f} = {chi2:.1f} / {p_dim}, at the fiducial node {res['held']['chi2_fid']:.1f}; first half of the summary, data - sims "
        f"{onp.round(r_[:p_dim // 2], 3)}; in sim sd {onp.round(r_[:p_dim // 2] / Yh[gb].std(0)[:p_dim // 2], 1)}")
log(f"[sbi] mock {mk}: HELD c posterior Omega_m {mh:.4f} +- {sh:.4f}  ({time.time() - t0:.0f}s)")
if HELDONLY:
    Path(f"/global/u1/c/cjacobus/LocalPM/results/omega_pksbib_{TAG}_m{mk}_held{VAR}.json").write_text(json.dumps(res, indent=1, default=float))
    sys.exit(0)
rng0 = onp.random.default_rng(100 + int(str(mk).lstrip("m")))
chains = []; chains_full = []
NS = int(os.environ.get("OM_SBI_NSTEP", 12000)); NB = NS // 3
for k, om0 in enumerate(onp.clip((0.22, 0.30, 0.41, 0.55), nodes[0] + 0.005, nodes[-1] - 0.005)):     # a start off the node grid has f = inf and never moves
    rng = onp.random.default_rng(1000 * int(str(mk).lstrip("m")) + k)
    x = onp.r_[om0, MU]; f = nlp(x)
    C = onp.diag(onp.r_[0.01, 0.02 * onp.ones(NF)] ** 2); out = onp.empty((NS, ND)); acc = 0
    for t in range(NS):
        if t > 1500 and t % 300 == 0:
            C = onp.cov(out[t // 2:t].T) * 2.38 ** 2 / ND + 1e-12 * onp.eye(ND)
        y = x + rng.multivariate_normal(onp.zeros(ND), C); fy = nlp(y)
        if onp.log(rng.uniform()) < f - fy:
            x, f = y, fy; acc += 1
        out[t] = x
    chains.append(out[NB:]); chains_full.append(out.copy())
    log(f"[sbi]   chain {k} from {om0}: acc {acc / NS:.2f} Omega_m {out[NB:, 0].mean():.4f} +- {out[NB:, 0].std():.4f}  ({time.time() - t0:.0f}s)")
allc = onp.concatenate(chains)
w = onp.array([c[:, 0].mean() for c in chains]); n_ = len(chains[0])
Bv = n_ * w.var(ddof=1); Wv = onp.mean([c[:, 0].var(ddof=1) for c in chains])
rhat = float(onp.sqrt(((n_ - 1) / n_ * Wv + Bv / n_) / Wv))
q = onp.quantile(allc[:, 0], [0.16, 0.5, 0.84])
res["free"] = dict(mean=float(allc[:, 0].mean()), sd=float(allc[:, 0].std()), q16_50_84=q.tolist(), rhat=rhat,
                   chain_means=w.tolist(), c_mean=allc[:, 1:].mean(0).tolist(), c_sd=allc[:, 1:].std(0).tolist(),
                   c_cov=onp.cov(allc[:, 1:].T).tolist(), c_free=FREE)   # 9.40: the P(k)-derived coefficient prior (mean, covariance)
log(f"[sbi] mock {mk} FREE c ({prior}): Omega_m {res['free']['mean']:.4f} +- {res['free']['sd']:.4f} (68% {q[0]:.4f}-{q[2]:.4f}), "
    f"R-hat {rhat:.3f}, chain means {onp.round(w, 3)}; c {onp.round(allc[:, 1:].mean(0), 3)} +- {onp.round(allc[:, 1:].std(0), 3)}  ({time.time() - t0:.0f}s)")
Path(f"/global/u1/c/cjacobus/LocalPM/results/omega_pksbib_{TAG}_m{mk}_{prior}{VAR}.json").write_text(json.dumps(res, indent=1, default=float))
# the full chains (burn-in included) and the held-c posterior curve, for plots (bulk: on scratch)
onp.savez(OUT / f"infer_chains_m{mk}_{prior}{VAR}.npz", chains=onp.array(chains_full), nburn=NB, free=FREE, mu=MU, sd=SD, c_true=c_true, om_true=OMT, held_om=fine, held_p=ph)
