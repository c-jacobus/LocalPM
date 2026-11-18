"""To what k can the density-conditioned FoG width (REALISTIC_HALO_MODEL.md 7.53) be trusted against Abacus?

Out-of-sample, k-resolved: the hyperparameters (which proxy and beta, sigma_1, f_s) are chosen by the pooled residual on the
TRAIN boxes, the 5 HEFT coefficients are fit on the train boxes, everything is scored per shell on the TEST boxes to k = 0.8 --
the 7.5 / 7.51 protocol (`abacus_tracer_validation.fit`), plus the multipoles of the residual (P2_err: an anisotropic model
error is the FoG signature) and of the data and model.

    python abacus_fog_oos.py box PH            per-box channels on the k <= 0.8 modes (GPU): C_n, the ladder, the targets, and
                                               S_n(sigma_1) for each width model x the sigma_1 grid   -> $OUT3/ph{PH}_oos.npz
    python abacus_fog_oos.py fit TRAIN TEST    -> results/abacus_fog_oos.json (+ a printed table)
    python abacus_fog_oos.py figs              -> figures/abacus_fog_oos.png

Width models: sigma(q) = sigma_1 e^(beta p), p = delta_L^R(q) (R = 3 Mpc/h, Lagrangian; the LPT-level proxy) or ln(1 + delta)
of the evolved density at the particle (R = 2); plus the production mixture (one width), per-operator damping, HEFT without
FoG, the S3 ladder and the SC tracer. Env: FM_BETAS_L (default "1,1.5,2"), FM_BETAS_E ("1,1.5"), FM_NB (40).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_fog_mass as FM                   # noqa: E402
import abacus_tracer_validation as AV          # noqa: E402
import abacus_evolved_ops as AEO               # noqa: E402

RES, BOX, DX = AV.RES, AV.BOX, AV.DX
ROOT, OUT3, FIG = FM.ROOT, FM.OUT3, FM.FIG
R_L, R_E, NB = FM.R_L, FM.R_E, FM.NB
SIG = (0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0)
NSH = int(onp.searchsorted(AV.EDGES, AV.K_FIT))              # shells inside the fit range (9: up to k = 0.4)
# hyperparameter criterion on the train boxes: "band" = pooled residual over k 0.1-0.4 (the 7.5 band statistic);
# "shells" = the MEAN over the 9 shells to k = 0.4 of the per-shell residual ratio (equal weight per shell: the large scales count)
CRIT = os.environ.get("FO_CRIT", "band")
SRC = os.environ.get("FO_SRC", "oos")                      # "oracle": the channels built on Abacus's own particles
TAG = ("" if SRC == "oos" else "_" + SRC) + ("" if CRIT == "band" else "_" + CRIT)
FS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BETAS = {"L": [float(v) for v in os.environ.get("FM_BETAS_L", "1,1.5,2").split(",") if v],
         "E": [float(v) for v in os.environ.get("FM_BETAS_E", "1,1.5").split(",") if v]}
# capped widths "beta:p_cap" per proxy, e.g. FM_CAPS_L="1.5:3,2:2.5" (sigma saturates at sigma_1 e^(beta p_cap))
CAPS = {k: [tuple(float(x) for x in v.split(":")) for v in os.environ.get(f"FM_CAPS_{k}", "").split(",") if v] for k in "LE"}
R_P = float(os.environ.get("FM_RP", 0))                   # > 0: the potential-well-depth proxy at this smoothing (7.56 proposal 1)
BETAS["P"], CAPS["P"] = [], []
TARGETS = FM.TARGETS
log = AV.log


# ============================================================================== stage 1: per-box channels (GPU)
PAD = 1 << 21          # subset deposits are padded to a multiple of this (few distinct shapes -> few compiles)
RTAG = AV.RTAG


def heft_ops_gpu(psi_za, W, kv, k2, jnp):
    """The 5 HEFT operators of abacus_evolved_ops.ops_from_psi (arm L, filter W) on the device: (N, 5) float64."""
    pk = [jnp.fft.rfftn(psi_za[..., i]) * W for i in range(3)]
    F = lambda i, j: jnp.fft.irfftn(1j * kv[j] * pk[i], s=(RES,) * 3)          # F_ij = d_j psi_i
    D = {}
    for i in range(3):
        for j in range(i, 3):
            D[(i, j)] = -0.5 * (F(i, j) + F(j, i))
    del pk
    I1 = D[(0, 0)] + D[(1, 1)] + D[(2, 2)]
    I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2 + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
          + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
    del D
    s2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2
    del I2
    lap = jnp.fft.irfftn(-k2 * jnp.fft.rfftn(I1), s=(RES,) * 3)
    O = jnp.stack([jnp.ones_like(I1), I1, I1 ** 2 - jnp.mean(I1 ** 2), s2 - jnp.mean(s2), lap], -1)
    return O.reshape(-1, 5)


def gather_gpu(grid, pos, jnp):
    """Trilinear periodic gather of a RES^3 device grid at pos (n, 3) Mpc/h, cell i at i dx (the CIC convention)."""
    u = pos / DX
    i0 = jnp.floor(u).astype(jnp.int32)
    f = u - i0
    i0 = i0 % RES
    i1 = (i0 + 1) % RES
    out = 0.0
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                w = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2])
                out = out + w * grid[(i1 if cx else i0)[:, 0], (i1 if cy else i0)[:, 1], (i1 if cz else i0)[:, 2]]
    return out


def targets(ph):
    """The HOD target fields: the 7.5 cache at 256^3, built in-process (same haloes, same seeds) at another resolution."""
    cache = AV.OUT / f"ph{ph}.npz"
    if RTAG == "" and cache.exists():
        return dict(onp.load(cache)), True
    from hyppm.paint import deposit_plain
    import jax.numpy as jnp
    M, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    z = {}
    for kind in AV.HODS:
        sg, info = AV.hod_galaxies(kind, M, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len(kind))
        z["T_" + kind] = onp.asarray(deposit_plain(jnp.asarray(sg), jnp.ones((len(sg), 1)), RES, BOX, worder=AV.WORDER))
    return z, False


def box(ph):
    import jax
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    OUT3.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    z, cached = targets(ph)
    md = FM.Modes(z)
    log(f"[ph{ph}] RES {RES} (dx {DX:.3f}): targets {'cached' if cached else 'built'}, {md.sel.sum()} modes to k = {AV.K_SC}  "
        f"({time.time() - t0:.0f}s)")
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    W = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    psi_za = jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,))
    Od = heft_ops_gpu(psi_za, W, kv, k2, jnp)
    del psi_za
    sd = jnp.asarray(st["s"], jnp.float64)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xd = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX
    del q
    N = int(sd.shape[0])
    log(f"[ph{ph}] operators on {jax.devices()[0].platform}, {N} particles  ({time.time() - t0:.0f}s)")
    gs = lambda f, R: jnp.fft.irfftn(jnp.fft.rfftn(f) * jnp.exp(-0.5 * k2 * R ** 2), s=(RES,) * 3)
    prox = {f"L{R_L:g}": onp.asarray(gs(jnp.asarray(st["dL"], jnp.float64) * meta["D_z"], R_L)).reshape(-1)}
    m = deposit_plain(xd, jnp.ones((N, 1)), RES, BOX, worder=AV.WORDER)
    dE = gs(m / m.mean() - 1.0, R_E)
    prox[f"E{R_E:g}"] = onp.asarray(jnp.log1p(jnp.maximum(gather_gpu(dE, xd, jnp), -0.999)))
    del dE
    if R_P > 0:                                       # depth of our own potential well: Phi_R - Phi at the particle
        dk = jnp.fft.rfftn(m / m.mean() - 1.0)
        phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0)
        phi = jnp.fft.irfftn(phi_k, s=(RES,) * 3)
        phi_R = jnp.fft.irfftn(phi_k * jnp.exp(-0.5 * k2 * R_P ** 2), s=(RES,) * 3)
        prox[f"P{R_P:g}"] = onp.asarray(gather_gpu(phi_R - phi, xd, jnp))
        del dk, phi_k, phi, phi_R
    del m, xd
    log(f"[ph{ph}] proxies ready  ({time.time() - t0:.0f}s)")
    sel_idx = jnp.asarray(onp.nonzero(md.sel.reshape(-1))[0])
    kzs = jnp.asarray(md.kz)
    sig = jnp.asarray(onp.array(SIG))
    to_sel = lambda D: jnp.stack([jnp.fft.rfftn(D[n]).reshape(-1)[sel_idx] for n in range(5)]) / RES ** 3

    def dep5(idx):
        n = len(idx)
        m_ = -(-n // PAD) * PAD
        idd = jnp.asarray(onp.pad(idx, (0, m_ - n)))
        wm = jnp.asarray(onp.pad(onp.ones(n), (0, m_ - n)))
        pos, w = sd[idd], Od[idd] * wm[:, None]
        return jnp.stack([deposit_plain(pos, w[:, n_][:, None], RES, BOX, worder=AV.WORDER) for n_ in range(5)])

    C = onp.asarray(to_sel(dep5(onp.arange(N))))
    if cached:
        for n, nm in enumerate(("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")):
            ref = md.fk(z["H_" + nm].astype(onp.float64))
            log(f"  C_{nm}: max |device - cached| / max = {onp.abs(C[n] - ref).max() / onp.abs(ref).max():.2e}")
    fo = OUT3 / f"ph{ph}_oos{RTAG}.npz"
    out = {k: v for k, v in onp.load(fo).items() if k.startswith("S_")} if fo.exists() else {}     # additive
    out.update(k=md.k, kz=md.kz, w=md.w, ctsc=md.ctsc, C=C, edges=AV.EDGES, sig=onp.array(SIG))
    for t in TARGETS:
        out[t] = md.T[t]
        out["N_" + t] = md.N[t]
    if cached:                                           # the ladder is calibrated at dx 1.95 only
        B = AV.hats(3)
        zf = lambda n: z[n].astype(onp.float64)
        lad = ([sum(B[j, i] * zf(f"C{l}_cen") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)]
               + [sum(B[j, i] * zf(f"C{l}_sat") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)] + [zf("O_1_rsd")])
        out["lad"] = onp.stack([md.fk(f) for f in lad])
        out["sc"] = md.fk(sum(zf(f"C{l}_old") for l in AV.LEV))[None]
    log(f"[ph{ph}] references ready  ({time.time() - t0:.0f}s)")
    for pk, p in prox.items():
        forms = [("exp", bt) for bt in BETAS[pk[0]]] + [("cap", cv) for cv in CAPS[pk[0]]] + ([("vir", 1.0)] if pk[0] == "P" else [])
        for form, v in forms:
            name = FM.model_name(pk, form, v)
            if "S_" + name in out:
                continue
            g = FM.g_of(p, v, form)
            lo, hi = max(float(g.min()), 0.02), float(g.max())
            edges = onp.geomspace(lo, hi * 1.0001, NB + 1)
            b = onp.clip(onp.searchsorted(edges, g, side="right") - 1, 0, NB - 1)
            gb = onp.sqrt(onp.bincount(b, g ** 2, NB) / onp.maximum(onp.bincount(b, minlength=NB), 1))
            order = onp.argsort(b, kind="stable")
            starts = onp.concatenate([[0], onp.cumsum(onp.bincount(b, minlength=NB))])
            S = jnp.zeros((len(SIG), 5, int(md.sel.sum())), jnp.complex128)
            for i in range(NB):
                idx = order[starts[i]:starts[i + 1]]
                if len(idx) == 0:
                    continue
                Zs = to_sel(dep5(idx))                                       # (5, n_sel)
                K = jnp.exp(-0.5 * (kzs[None, :] * sig[:, None] * float(gb[i])) ** 2)        # (n_sig, n_sel)
                S = S + K[:, None, :] * Zs[None]
            out["S_" + name] = onp.asarray(S).astype(onp.complex64)
            del S
            log(f"[ph{ph}] {name}: g range {lo:.3f}..{hi:.2f}, {NB} bins  ({time.time() - t0:.0f}s)")
    onp.savez(fo, meta=json.dumps(dict(ph=ph, res=RES, R_L=R_L, R_E=R_E, betas=BETAS, caps=CAPS, nb=NB)), **out)
    log(f"[ph{ph}] saved {fo} ({sum(k.startswith('S_') for k in out)} width models)  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 2: train / test
class Box:
    def __init__(self, ph):
        self.z = onp.load(OUT3 / f"ph{ph}_{SRC}{RTAG}.npz")
        self.k, self.kz, self.w, self.ctsc = (self.z[n] for n in ("k", "kz", "w", "ctsc"))
        self.mu2 = (self.kz / self.k) ** 2
        self.L2 = 0.5 * (3 * self.mu2 - 1)
        self.fw = self.w * (self.k <= AV.K_FIT)
        self.ib = onp.digitize(self.k, AV.EDGES) - 1
        self.ok = (self.ib >= 0) & (self.ib < len(AV.EDGES) - 1)
        self.band = (self.k > 0.1) & (self.k <= 0.4)
        self.C = self.z["C"]
        self.kzf = onp.exp(-0.5 * self.kz ** 2)                       # exp(-kz^2 sigma^2 / 2) = kzf ** sigma^2

    def T(self, t):
        return self.z[t]

    def N(self, t):
        return float(self.z["N_" + t])

    def channels(self, model, j=None, fs=None):
        if model == "HEFT (no FoG)":
            return self.C
        if model == "HEFT + mixture":
            Sm = self.C * (self.kzf ** (SIG[j] ** 2))[None]
            return (1 - fs) * self.C + fs * Sm
        if model == "HEFT + split damping":
            return onp.concatenate([self.C, self.C * (self.kzf ** (SIG[j] ** 2))[None]])
        if model == "S3 ladder":
            return self.z["lad"]
        if model == "SC fixed (production)":
            return self.z["sc"]
        return (1 - fs) * self.C + fs * self.S(model)[j]

    def S(self, model):
        """The (n_sig, 5, n_modes) smeared channels of a width model, cached (np.load re-reads the file per access)."""
        if getattr(self, "_S_name", None) != model:
            self._S_name, self._S = model, self.z["S_" + model].astype(onp.complex128)
        return self._S

    def grams(self, G10, t):
        """Gram and target vector of the channels under the fit weights, plus PER-SHELL Grams for the shells inside the fit
        range (the hyperparameter criterion is then algebra over the (sigma_1, f_s) grid, not a Gram pass per point)."""
        T = self.T(t)
        n = len(G10)
        nsh = NSH
        ok = self.ok & (self.ib < nsh)
        A1 = onp.zeros((n, n))
        b1 = onp.zeros(n)
        Ash, bsh = onp.zeros((nsh, n, n)), onp.zeros((nsh, n))
        bc = lambda v: onp.bincount(self.ib[ok], (self.w * v)[ok], nsh)
        for i in range(n):
            x = (G10[i] * T.conj()).real
            b1[i] = (self.fw * x).sum()
            bsh[:, i] = bc(x)
            for j in range(i, n):
                x = (G10[i] * G10[j].conj()).real
                A1[i, j] = A1[j, i] = (self.fw * x).sum()
                Ash[:, i, j] = Ash[:, j, i] = bc(x)
        return A1, b1, Ash, bsh, bc(abs(T) ** 2), bc(self.ctsc / self.N(t))

    def gram(self, G, t):
        n = len(G)
        A_ = onp.zeros((n, n))
        b_ = onp.zeros(n)
        T = self.T(t)
        for i in range(n):
            b_[i] = (self.fw * (G[i] * T.conj()).real).sum()
            for j in range(i, n):
                A_[i, j] = A_[j, i] = (self.fw * (G[i] * G[j].conj()).real).sum()
        return A_, b_

    def band_resid(self, G, c, t):
        r_ = self.T(t) - sum(ci * g for ci, g in zip(c, G))
        return float((self.w * abs(r_) ** 2)[self.band].sum()), float((self.w * self.ctsc / self.N(t))[self.band].sum())

    def shells(self, G, c, t):
        """Per-shell sums: err, err*L2, data, data*L2, model, model*L2, cross, shot, weight."""
        T = self.T(t)
        mdl = sum(ci * g for ci, g in zip(c, G))
        r_ = T - mdl
        nb = len(AV.EDGES) - 1
        bc = lambda v: onp.bincount(self.ib[self.ok], (self.w * v)[self.ok], nb)
        return dict(err=bc(abs(r_) ** 2), err2=bc(abs(r_) ** 2 * self.L2), dat=bc(abs(T) ** 2), dat2=bc(abs(T) ** 2 * self.L2),
                    mdl=bc(abs(mdl) ** 2), mdl2=bc(abs(mdl) ** 2 * self.L2), x=bc((mdl * T.conj()).real),
                    shot=bc(self.ctsc / self.N(t)), wsum=bc(onp.ones_like(self.k)))


def reduce(sh_list):
    """Pooled shells over boxes -> the statistics; per box too."""
    keys = sh_list[0].keys()
    pooled = {k: sum(s[k] for s in sh_list) for k in keys}
    stat = lambda s: dict(Perr_over_Pshot=(s["err"] / s["shot"]).tolist(), r=(s["x"] / onp.sqrt(s["dat"] * s["mdl"])).tolist(),
                          T=(s["x"] / s["mdl"]).tolist(), P2err_over_Pshot=(5 * s["err2"] / s["shot"]).tolist(),
                          P2dat_over_P0dat=(5 * s["dat2"] / (s["dat"] - s["shot"])).tolist(), P2mdl_over_P0mdl=(5 * s["mdl2"] / s["mdl"]).tolist(),
                          P0mdl_over_P0dat_noshot=(s["mdl"] / (s["dat"] - s["shot"])).tolist())
    out = stat(pooled)
    per = [stat(s) for s in sh_list]
    for key in ("Perr_over_Pshot", "r", "P2err_over_Pshot"):
        arr = onp.array([p[key] for p in per])
        out[key + "_boxes"] = arr.tolist()
        out[key + "_scatter"] = (arr.std(0) / 2).tolist()
    return out


def fit(train, test):
    boxes = {ph: Box(ph) for ph in train + test}
    first = boxes[train[0]].z
    wm = sorted([k[2:] for k in first.files if k.startswith("S_")])
    res = dict(train=train, test=test, K_FIT=AV.K_FIT, edges=AV.EDGES.tolist(), sig=list(SIG), fs=list(FS), crit=CRIT, res=RES, src=SRC, targets={})
    log(f"[fit] train {train} test {test}; hyperparameter criterion '{CRIT}'; width models {wm}")
    solve = lambda A, b: onp.linalg.solve(A + 1e-10 * onp.trace(A) / len(b) * onp.eye(len(b)), b)

    def pooled(model, t, j):
        """Train-pooled Grams of the 10 channels [C, S_j] (S_j = the smeared channel of the model at sigma_1 = SIG[j])."""
        acc = None
        for ph in train:
            bx = boxes[ph]
            if model in ("HEFT + mixture", "HEFT + split damping"):
                Sj = bx.C * (bx.kzf ** (SIG[j] ** 2))[None]
            else:
                Sj = bx.S(model)[j]
            g = bx.grams(onp.concatenate([bx.C, Sj]), t)
            acc = g if acc is None else tuple(x + y for x, y in zip(acc, g))
        return acc

    def mix(A, b, fs):
        """The 5-channel Gram(s) of (1 - f_s) C + f_s S from the 10-channel one(s) (a single Gram or a per-shell stack)."""
        P = onp.concatenate([(1 - fs) * onp.eye(5), fs * onp.eye(5)], 1)
        return onp.einsum("ij,...jk,lk->...il", P, A, P), onp.einsum("ij,...j->...i", P, b)

    def crit(c, Ash, bsh, TT, SS):
        """Train criterion from the per-shell Grams: residual power per shell = TT - 2 c.b + c A c."""
        rs = TT - 2 * bsh @ c + onp.einsum("i,sij,j->s", c, Ash, c)
        if CRIT == "shells":
            return float(onp.mean(rs / SS))
        return float(rs[4:NSH].sum() / SS[4:NSH].sum())

    for t in TARGETS:
        res["targets"][t] = {}
        refs = ["HEFT (no FoG)", "HEFT + mixture", "HEFT + split damping"] + (["S3 ladder", "SC fixed (production)"] if "lad" in first.files else [])
        for model in refs + wm:
            t1 = time.time()
            best = None                                      # (train band resid, j, fs, c)
            if model in ("HEFT (no FoG)", "S3 ladder", "SC fixed (production)"):
                acc = None
                for ph in train:
                    bx = boxes[ph]
                    G = bx.channels(model)
                    g = bx.grams(G, t)
                    acc = g if acc is None else tuple(x + y for x, y in zip(acc, g))
                A1, b1, Ash, bsh, TT, SS = acc
                c = solve(A1, b1)
                best = (crit(c, Ash, bsh, TT, SS), None, None, c)
            else:
                for j in range(len(SIG)):
                    A1, b1, Ash, bsh, TT, SS = pooled(model, t, j)
                    if model == "HEFT + split damping":
                        c = solve(A1, b1)
                        tb = crit(c, Ash, bsh, TT, SS)
                        if best is None or tb < best[0]:
                            best = (tb, j, None, c)
                        continue
                    for fs in FS:
                        a5, b5 = mix(A1, b1, fs)
                        a5s, b5s = mix(Ash, bsh, fs)
                        c = solve(a5, b5)
                        tb = crit(c, a5s, b5s, TT, SS)
                        if best is None or tb < best[0]:
                            best = (tb, j, fs, c)
            tb, j, fs, c = best
            sh = [boxes[ph].shells(boxes[ph].channels(model, j, fs), c, t) for ph in test]
            r = reduce(sh)
            r.update(train_band=float(tb), coef=c.tolist(), n_par=len(c), sigma_1=(None if j is None else SIG[j]), f_s=fs,
                     band=float(sum(s["err"][4:9].sum() for s in sh) / sum(s["shot"][4:9].sum() for s in sh)))
            res["targets"][t][model] = r
            hp = "" if j is None else f" (sigma_1 {SIG[j]:g}" + ("" if fs is None else f", f_s {fs:.2f}") + ")"
            log(f"  {t} {model:30s}{hp:26s} train {tb:.3f} | TEST band {r['band']:.3f} | P_err/P_shot "
                + " ".join(f"{v:.2f}" for v in r["Perr_over_Pshot"]) + " | r " + " ".join(f"{v:.3f}" for v in r["r"])
                + f"  ({time.time() - t1:.0f}s)")
        (ROOT / "results" / f"abacus_fog_oos{RTAG}{TAG}.json").write_text(json.dumps(res, indent=1))
    # the trust table
    e = AV.EDGES
    log("\n[trust] P2 of the residual / P_shot per shell (pooled test boxes; +- box scatter) -- zero within scatter = the FoG "
        "error is isotropic there")
    for t in TARGETS:
        for model in [m for m in ["HEFT (no FoG)", "HEFT + mixture", "S3 ladder"] + wm if m in res["targets"][t]]:
            r = res["targets"][t][model]
            log(f"  {t} {model:30s} " + " ".join(f"{v:+.3f}" for v in r["P2err_over_Pshot"]) + "   scatter "
                + " ".join(f"{v:.3f}" for v in r["P2err_over_Pshot_scatter"]))
    log("[trust] shells: " + " ".join(f"{a:g}-{b:g}" for a, b in zip(e[:-1], e[1:])))
    # the limit: the first shell at k >= 0.1 whose residual quadrupole exceeds max(2 x box scatter, 0.01 P_shot)
    log("[trust] residual isotropic (|P2_err| < max(2 scatter, 0.01 P_shot)) from k = 0.1 up to:")
    for t in TARGETS:
        for model in [m for m in ["HEFT (no FoG)", "HEFT + mixture", "S3 ladder"] + wm if m in res["targets"][t]]:
            r = res["targets"][t][model]
            kmax = e[-1]
            for i in range(4, len(e) - 1):
                if abs(r["P2err_over_Pshot"][i]) > max(2 * r["P2err_over_Pshot_scatter"][i], 0.01):
                    kmax = e[i]
                    break
            r["k_isotropic"] = float(kmax)
            log(f"  {t} {model:34s} k = {kmax:g}   (P_err/P_shot at 0.1-0.15 / 0.3-0.4 / 0.6-0.8: {r['Perr_over_Pshot'][4]:.2f} / "
                f"{r['Perr_over_Pshot'][8]:.2f} / {r['Perr_over_Pshot'][11]:.2f}; r {r['r'][4]:.3f} / {r['r'][8]:.3f} / {r['r'][11]:.3f})")
    (ROOT / "results" / f"abacus_fog_oos{RTAG}{TAG}.json").write_text(json.dumps(res, indent=1))
    log(f"-> results/abacus_fog_oos{RTAG}{TAG}.json")


# ============================================================================== stage 3: figure
def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FM._style(plt)
    res = json.loads((ROOT / "results" / f"abacus_fog_oos{RTAG}{TAG}.json").read_text())
    e = onp.array(res["edges"])
    kc = onp.sqrt(e[:-1] * e[1:])
    d0 = res["targets"]["T_sat"]
    pick = lambda pre: min([m for m in d0 if m.startswith(pre)], key=lambda m: d0[m]["train_band"], default="none")
    bestL, bestE = pick("HEFT + sigma(L"), pick("HEFT + sigma(E")
    bestP = pick("HEFT + sigma(P")
    SEL = [("HEFT (no FoG)", "HEFT, no FoG", FM.C_HEFT, ":"), ("HEFT + mixture", "HEFT + mixture (production form)", FM.C_HEFT, "-"),
           (bestL, f"HEFT + sigma(q) = sigma_1 e^(beta delta_L^R), {', '.join(bestL.split(', ')[1:])} (LPT level)", FM.C_L, "-"),
           (bestE, f"HEFT + sigma(q) from the evolved density, {', '.join(bestE.split(', ')[1:])}", FM.C_E, "-"),
           (bestP, "HEFT + virial kick: sigma(q) = alpha sqrt(well depth / 3) from the forward's own potential", "#6250d6", "-"),
           ("S3 ladder", "S3 ladder, own virial FoG", FM.C_S3, "-")]
    fig, ax = plt.subplots(4, 2, figsize=(12.5, 14), sharex=True)
    for c, t in enumerate(TARGETS):
        d = res["targets"][t]
        for key, lab, col, ls in SEL:
            if key not in d:
                continue
            v = d[key]
            hp = (f"  [alpha {v['sigma_1']:g}, f_s {v['f_s']:.2f}]" if key.startswith("HEFT + sigma(P") else
                  f"  [sigma_1 {v['sigma_1']:g}, f_s {v['f_s']:.2f}]") if v.get("sigma_1") else ""
            ax[0, c].semilogx(kc, v["Perr_over_Pshot"], ls, marker="o", ms=3.5, lw=2, color=col, label=lab + hp)
            ax[1, c].semilogx(kc, v["r"], ls, marker="o", ms=3.5, lw=2, color=col)
            y, s = onp.array(v["P2err_over_Pshot"]), onp.array(v["P2err_over_Pshot_scatter"])
            ax[2, c].semilogx(kc, y, ls, marker="o", ms=3.5, lw=2, color=col)
            ax[2, c].fill_between(kc, y - s, y + s, color=col, alpha=0.12, lw=0)
            ax[3, c].semilogx(kc, onp.array(v["P2mdl_over_P0mdl"]) - onp.array(v["P2dat_over_P0dat"]), ls, marker="o", ms=3.5, lw=2, color=col)
        for a in ax[:, c]:
            a.axvline(res["K_FIT"], color=FM.GRID, lw=1, ls="--")
            a.grid(True, color=FM.GRID, lw=0.5)
        ax[2, c].axhline(0, color="#c3c2b7", lw=1)
        ax[3, c].axhline(0, color="#c3c2b7", lw=1)
        ax[0, c].set(title=f"target '{t[2:]}': test boxes {res['test']}", ylabel="P_err / P_shot")
        ax[1, c].set(ylabel="r(k), model vs Abacus")
        ax[2, c].set(ylabel="P2 of the residual / P_shot  (+- box scatter)")
        ax[3, c].set(xlabel="k [h/Mpc]", ylabel="(P2/P0)_model - (P2/P0)_data")
        ax[0, c].legend(fontsize=7.3, loc="upper left")
    fig.suptitle(f"To what k is the FoG model trusted vs Abacus? AbacusSummit small boxes at {RES}^3 (dx {DX:.2f}), z = 0.2, true ICs"
                 f"{' -- ORACLE: the galaxy layer on Abacus own particles' if SRC != 'oos' else ''}, HEFT coefficients and "
                 f"FoG hyperparameters chosen on {res['train']} at k <= {res['K_FIT']}, scored on the test boxes to k = 0.8\n"
                 f"hyperparameter criterion '{CRIT}'; row 3: a residual quadrupole = an anisotropic model error (the FoG signature); "
                 "row 4: the model's quadrupole ratio vs the data's (shot noise removed from the data's monopole)", fontsize=9.5)
    fig.tight_layout()
    out = FIG / f"abacus_fog_oos{RTAG}{TAG}.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


# ============================================================================== stage 4: fields and slices of a test box
SLICE_MODELS = [("HEFT (no FoG)", "HEFT, no FoG"), ("HEFT + mixture", "HEFT + mixture kernel (production form)"),
                ("L", "HEFT + per-particle width, exponential in delta_L^R (fitted)"), ("E", "HEFT + width from the evolved density (fitted)"),
                ("P", "HEFT + virial kick from the forward's own potential well"), ("S3 ladder", "S3 collapse ladder, own virial FoG")]


def fields(ph):
    """Real-space fields on test box ph of the out-of-sample models (coefficients and hyperparameters of the `band` record),
    built on the device from the same binned deposits as `box` but on the FULL k grid -> $OUT3/ph{ph}_fields_oos{RTAG}.npz."""
    import jax
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    res = json.loads((ROOT / "results" / f"abacus_fog_oos{RTAG}.json").read_text())["targets"]["T_sat"]
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    z, cached = targets(ph)
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    W = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    Od = heft_ops_gpu(jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,)), W, kv, k2, jnp)
    sd = jnp.asarray(st["s"], jnp.float64)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xd = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX
    del q
    N = int(sd.shape[0])
    gs = lambda f, R: jnp.fft.irfftn(jnp.fft.rfftn(f) * jnp.exp(-0.5 * k2 * R ** 2), s=(RES,) * 3)
    prox = {f"L{R_L:g}": onp.asarray(gs(jnp.asarray(st["dL"], jnp.float64) * meta["D_z"], R_L)).reshape(-1)}
    m = deposit_plain(xd, jnp.ones((N, 1)), RES, BOX, worder=AV.WORDER)
    prox[f"E{R_E:g}"] = onp.asarray(jnp.log1p(jnp.maximum(gather_gpu(gs(m / m.mean() - 1.0, R_E), xd, jnp), -0.999)))
    if R_P > 0:
        phi_k = jnp.fft.rfftn(m / m.mean() - 1.0) * jnp.where(k2 > 0, -1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
        prox[f"P{R_P:g}"] = onp.asarray(gather_gpu(jnp.fft.irfftn(phi_k * jnp.exp(-0.5 * k2 * R_P ** 2), s=(RES,) * 3)
                                                   - jnp.fft.irfftn(phi_k, s=(RES,) * 3), xd, jnp))
    del m, xd
    kzf = jnp.asarray(onp.fft.rfftfreq(RES, d=DX / (2 * onp.pi)))[None, None, :]
    log(f"[ph{ph}] fields: operators and proxies ready  ({time.time() - t0:.0f}s)")

    def dep5(idx):
        n = len(idx)
        m_ = -(-n // PAD) * PAD
        idd = jnp.asarray(onp.pad(idx, (0, m_ - n)))
        wm = jnp.asarray(onp.pad(onp.ones(n), (0, m_ - n)))
        pos, w = sd[idd], Od[idd] * wm[:, None]
        return jnp.stack([jnp.fft.rfftn(deposit_plain(pos, w[:, n_][:, None], RES, BOX, worder=AV.WORDER)) for n_ in range(5)])

    Ck = dep5(onp.arange(N))                                                    # (5, RES, RES, nz), full k grid

    def smeared(g, sg):
        """Sum over width bins of K_b(kz; sg g_b) x the bin's deposit, full k grid."""
        lo, hi = max(float(g.min()), 0.02), float(g.max())
        edges = onp.geomspace(lo, hi * 1.0001, NB + 1)
        b = onp.clip(onp.searchsorted(edges, g, side="right") - 1, 0, NB - 1)
        gb = onp.sqrt(onp.bincount(b, g ** 2, NB) / onp.maximum(onp.bincount(b, minlength=NB), 1))
        order = onp.argsort(b, kind="stable")
        starts = onp.concatenate([[0], onp.cumsum(onp.bincount(b, minlength=NB))])
        S = jnp.zeros_like(Ck)
        for i in range(NB):
            idx = order[starts[i]:starts[i + 1]]
            if len(idx) == 0:
                continue
            S = S + jnp.exp(-0.5 * (kzf * sg * float(gb[i])) ** 2)[None] * dep5(idx)
        return S

    real = lambda Fk: onp.asarray(jnp.fft.irfftn(Fk, s=(RES,) * 3))
    out = {"T_sat": (z["T_sat"] / z["T_sat"].mean() - 1.0).astype(onp.float32)}
    pick = lambda pre: min([m_ for m_ in res if m_.startswith(pre) and not m_.endswith(" split")], key=lambda m_: res[m_]["train_band"], default=None)
    names = {"L": pick("HEFT + sigma(L"), "E": pick("HEFT + sigma(E"), "P": pick("HEFT + sigma(P")}
    for key, lab in SLICE_MODELS:
        name = names.get(key, key)
        if name is None or name not in res:
            continue
        v = res[name]
        c = onp.array(v["coef"])
        if name == "S3 ladder":
            if not cached:
                continue
            B = AV.hats(3)
            zf = lambda n_: z[n_].astype(onp.float64)
            lad = ([sum(B[j, i] * zf(f"C{l}_cen") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)]
                   + [sum(B[j, i] * zf(f"C{l}_sat") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)] + [zf("O_1_rsd")])
            fld = sum(ci * f for ci, f in zip(c, lad))
        else:
            sg, fs = v.get("sigma_1"), v.get("f_s")
            if name == "HEFT (no FoG)":
                G = Ck
            elif name == "HEFT + mixture":
                G = (1 - fs) * Ck + fs * jnp.exp(-0.5 * (kzf * sg) ** 2)[None] * Ck
            else:
                pk, form, val = FM.parse_name(name)
                G = (1 - fs) * Ck + fs * smeared(FM.g_of(prox[pk], val, form), sg)
            fld = real(jnp.einsum("n,nxyz->xyz", jnp.asarray(c), G)) / RES ** 3 * RES ** 3   # counts
        out[name] = (fld - fld.mean()).astype(onp.float32)
        log(f"[ph{ph}] field '{name}'  ({time.time() - t0:.0f}s)")
    fo = OUT3 / f"ph{ph}_fields_oos{RTAG}.npz"
    onp.savez(fo, meta=json.dumps(dict(ph=ph, res=RES, names=names)), **out)
    log(f"[ph{ph}] saved {fo}")


def slices(ph, zoom=160.0, slab=6.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.patches import Rectangle
    from scipy.ndimage import gaussian_filter
    FM._style(plt)
    try:
        from hyppm.balance_cmaps import balance_blue
        cm_d = balance_blue()
        cm_d = cm_d.to_mpl() if hasattr(cm_d, "to_mpl") else cm_d
    except Exception:
        cm_d = "magma"
    try:
        import cmocean
        cm_r = cmocean.cm.balance
    except Exception:
        cm_r = "RdBu_r"
    f = dict(onp.load(OUT3 / f"ph{ph}_fields_oos{RTAG}.npz"))
    meta = json.loads(str(f.pop("meta")))
    res = json.loads((ROOT / "results" / f"abacus_fog_oos{RTAG}.json").read_text())["targets"]["T_sat"]
    T = f["T_sat"].astype(onp.float64)
    cols = [(meta["names"].get(k, k), lab) for k, lab in SLICE_MODELS]
    cols = [(k, l) for k, l in cols if k and k in f]
    n_sl = max(1, int(round(slab / DX)))
    kx, ky, kz = AV.kgrid()
    Ts = onp.fft.irfftn(onp.fft.rfftn(T) * onp.exp(-0.5 * (kx ** 2 + ky ** 2 + kz ** 2) * 4.0 ** 2), s=T.shape, axes=(0, 1, 2))
    ix, iy, iz = onp.unravel_index(onp.argmax(Ts), T.shape)
    i0 = int(onp.clip(ix - n_sl // 2, 0, RES - n_sl))
    nz = int(zoom / DX)
    y0, z0 = (int(onp.clip(c - nz // 2, 0, RES - nz)) for c in (iy, iz))
    pan = {"target": T[i0:i0 + n_sl].mean(0)}
    for k, _ in cols:
        pan[k] = f[k].astype(onp.float64)[i0:i0 + n_sl].mean(0)
    vmax = float(onp.percentile(pan["target"], 99.9))
    norm = SymLogNorm(linthresh=1.0, vmin=-1.0, vmax=vmax)
    zs = onp.s_[y0:y0 + nz, z0:z0 + nz]
    sm = lambda v: gaussian_filter(v, 3.0 / DX, mode="wrap")
    rsd = {k: sm(pan[k] - pan["target"])[zs] for k, _ in cols}
    rmax = float(onp.percentile(onp.abs(onp.concatenate([v.ravel() for v in rsd.values()])), 99.5))
    nc = len(cols) + 1
    fig, ax = plt.subplots(3, nc, figsize=(3.3 * nc, 10.4))
    ext = [y0 * DX, (y0 + nz) * DX, z0 * DX, (z0 + nz) * DX]
    for j, (k, lab) in enumerate([("target", "target: Abacus HOD galaxies ('sat')")] + cols):
        v = pan[k]
        ax[0, j].imshow(v.T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cm_d, norm=norm, interpolation="nearest")
        ax[0, j].add_patch(Rectangle((y0 * DX, z0 * DX), nz * DX, nz * DX, fill=False, ec="#eb6834", lw=1.2))
        ax[1, j].imshow(v[zs].T, origin="lower", extent=ext, cmap=cm_d, norm=norm, interpolation="nearest")
        if k == "target":
            ax[0, j].set_title(lab, fontsize=9)
            ax[2, j].axis("off")
            ax[2, j].text(0.02, 0.95, "rows: full-box slab; zoom (orange box); model - target in the zoom,\nsmoothed 3 Mpc/h "
                          f"(colour scale +-{rmax:.1f}; red = model too high)\nLOS vertical, native {DX:.2f} Mpc/h cells, {n_sl * DX:.0f} Mpc/h "
                          "slab\ncoefficients and FoG hyperparameters from the TRAIN boxes", va="top", fontsize=8, transform=ax[2, j].transAxes)
        else:
            sc = res.get(k, {})
            ttl = lab + (f"\nP_err/P_shot 0.1-0.4 on the test boxes: {sc['band']:.3f}" if sc else "")
            if sc.get("sigma_1") is not None:
                ttl += f"; {'alpha' if k.startswith('HEFT + sigma(P') else 'sigma_1'} {sc['sigma_1']:g}, f_s {sc['f_s']:.2f}"
            ax[0, j].set_title(ttl, fontsize=7.6)
            ax[2, j].imshow(rsd[k].T, origin="lower", extent=ext, cmap=cm_r, vmin=-rmax, vmax=rmax, interpolation="nearest")
            ax[2, j].set_xlabel("y [Mpc/h]")
        for r in range(2):
            ax[r, j].set_xticks([])
            if j:
                ax[r, j].set_yticks([])
        if j:
            ax[2, j].set_yticks([])
    ax[0, 0].set_ylabel("s_z [Mpc/h] (line of sight)")
    ax[1, 0].set_ylabel("s_z, zoom")
    fig.suptitle(f"Fingers of God at the field level, AbacusSummit small ph{ph} ({RES}^3, a TEST box), z = 0.2: the target against the HEFT "
                 "modes, out of sample", fontsize=10)
    fig.tight_layout()
    out = FIG / f"abacus_fog_oos_slices{RTAG}.png"
    fig.savefig(out, dpi=120)
    log(f"-> {out}")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "box":
        box(sys.argv[2])
    elif stage == "fit":
        fit(sys.argv[2].split(","), sys.argv[3].split(","))
    elif stage == "figs":
        figs()
    elif stage == "fields":
        fields(sys.argv[2])
    elif stage == "slices":
        slices(sys.argv[2])
    else:
        raise SystemExit(__doc__)
