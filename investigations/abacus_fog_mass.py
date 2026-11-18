"""Fingers-of-God width as a function of halo mass, and field-level samples of three ways to assign it.

What the HOD's satellites actually have -- the line-of-sight velocity dispersion of their host's subsample particles, per
host mass -- against what each model gives a satellite at that host:
  * HEFT + mixture (production, 7.20): ONE width sigma_1 for every satellite, fraction f_s;
  * the S3 collapse ladder: a width per level from the simulation-measured sigma_add(M_level) (virial scaling);
  * the proposal: a per-particle width sigma(q) = sigma_1 g(p(q)),  g^2 = softplus(1 + alpha p) / softplus(1)
    (the `hyppm/dispersion.py` form, one new parameter alpha), with p a density proxy at the particle: the LPT-level one,
    delta_L^R(q) (Gaussian R Mpc/h on the Lagrangian grid), or ln(1 + delta) of the EVOLVED density at the particle's
    position (the forward's own output).

All CPU. The particle set is the cached state of `abacus_evolved_ops.py build` (psi_ev, pi, s, dL); the targets and the
ladder channels are the cached 7.5 fields; the fit is the in-sample analogue of `abacus_tracer_validation.fit` (k <= 0.4,
Hermitian-weighted shells, CIC-aliased shot noise). Per-particle widths are deposited by binning g into FM_NB bins (5% in
width), one CIC deposit per bin, and the LOS kernel per bin in Fourier space -- exact up to the bin width.

    python abacus_fog_mass.py halos [PH]   CompaSO haloes: mass, subsample LOS dispersion, Lagrangian centroid (unpacked PIDs)
                                           -> $OUT3/ph{PH}_halos.npz
    python abacus_fog_mass.py scan  [PH]   width models x (sigma_1, f_s) grid per alpha, in-sample fit on the box, both targets
                                           -> results/abacus_fog_mass.json, $OUT3/ph{PH}_fields.npz (best fields for the slices)
    python abacus_fog_mass.py figs  [PH]   figures/abacus_fog_mass_width.png, figures/abacus_fog_mass_slices.png

Env: FM_R (Lagrangian smoothing of the delta_L proxy, Mpc/h, default 3), FM_RE (Eulerian smoothing of the evolved proxy, 2),
     FM_ALPHAS (default "0.5,1,2,4,8"), FM_NB (width bins, 40).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import scipy.fft as sfft

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV          # noqa: E402  (enables x64)
import abacus_evolved_ops as AEO               # noqa: E402

RES, BOX, DX = AV.RES, AV.BOX, AV.DX
ROOT = Path(__file__).resolve().parents[1]
OUT3 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_fog_mass")
FIG = ROOT / "figures"
R_L = float(os.environ.get("FM_R", 3.0))
R_E = float(os.environ.get("FM_RE", 2.0))
ALPHAS = [float(v) for v in os.environ.get("FM_ALPHAS", "0.5,1,2,4,8").split(",") if v]
BETAS = [float(v) for v in os.environ.get("FM_BETAS", "").split(",") if v]          # the exp form, off by default
NB = int(os.environ.get("FM_NB", 40))
TAG = os.environ.get("FM_TAG", "")                 # a second scan process writes its own record (merged at figure time)
PROXIES = os.environ.get("FM_PROXIES", "L,E").split(",")
SIG_GRID = tuple(float(v) for v in os.environ.get("FM_SIG", "1,1.5,2,3,4,5,6,8,10,12,15").split(",") if v)
FS_GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0)
SOFTPLUS_1 = float(onp.log1p(onp.exp(1.0)))
TARGETS = ("T_sat", "T_bgs")
log = AV.log


def softplus(x):
    return onp.log1p(onp.exp(-onp.abs(x))) + onp.maximum(x, 0.0)


def g_of(p, v, form="sp"):
    """sigma(q) / sigma_1 for proxy value p (g = 1 at p = 0): 'sp' = sqrt(softplus(1 + alpha p) / softplus(1)), the
    hyppm/dispersion.py form (sigma^2 linear in p where it is large); 'exp' = exp(beta p) (sigma log-linear in p)."""
    if form == "exp":
        return onp.exp(onp.clip(v * p, -20, 20))
    if form == "cap":                                   # v = (beta, p_cap): the width saturates above p_cap
        beta, pc = v
        return onp.exp(onp.clip(beta * onp.minimum(p, pc), -20, 20))
    if form == "vir":                                   # p = potential-well depth: sigma = sigma_1 sqrt(depth / 3); sigma_1 = alpha
        return onp.sqrt(onp.maximum(p, 0.0) / 3.0)
    return onp.sqrt(softplus(1.0 + v * p) / SOFTPLUS_1)


def model_name(pk, form, v):
    if form == "cap":
        return f"HEFT + sigma({pk}), beta {v[0]:g}, cap {v[1]:g}"
    if form == "vir":
        return f"HEFT + sigma({pk}), vir {v:g}"
    return f"HEFT + sigma({pk}), {'alpha' if form == 'sp' else 'beta'} {v:g}"


def parse_name(name):
    """-> (proxy key, form, value) of a width-model name."""
    pk = name.split("sigma(")[1].split(")")[0]
    parts = name.split(", ")[1:]
    kind, v = parts[0].split(" ")
    if len(parts) > 1 and parts[1].startswith("cap "):
        return pk, "cap", (float(v), float(parts[1].split(" ")[1]))
    return pk, {"alpha": "sp", "beta": "exp", "vir": "vir"}[kind], float(v)


def gauss_smooth(f, R):
    kx, ky, kz = AV.kgrid()
    return onp.fft.irfftn(onp.fft.rfftn(f) * onp.exp(-0.5 * (kx ** 2 + ky ** 2 + kz ** 2) * R ** 2), s=f.shape, axes=(0, 1, 2))


def gather(grid, pos, off):
    """Trilinear, periodic gather of a RES^3 grid at pos (n, 3) Mpc/h; cell i is centred at (i + off) dx."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(grid, (pos / DX - off).T, order=1, mode="grid-wrap")


def cic_np(pos, W, off, chunk=1 << 24):
    """CIC deposit of W (n, C) at pos (n, 3) Mpc/h onto the periodic RES^3 grid -> (C, RES^3). Cell i at (i + off) dx.
    Processed in chunks (the index and weight arrays of 8 corners would otherwise be 16x the particle count)."""
    if len(pos) > chunk:
        out = onp.zeros((W.shape[1], RES ** 3))
        for i in range(0, len(pos), chunk):
            out += cic_np(pos[i:i + chunk], W[i:i + chunk], off, chunk)
        return out
    u = pos / DX - off
    i0 = onp.floor(u).astype(onp.int64)
    f = u - i0
    i0 %= RES
    i1 = (i0 + 1) % RES
    out = onp.zeros((W.shape[1], RES ** 3))
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                w = ((f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2]))
                idx = (((i1 if cx else i0)[:, 0] * RES + (i1 if cy else i0)[:, 1]) * RES + (i1 if cz else i0)[:, 2])
                for c in range(W.shape[1]):
                    out[c] += onp.bincount(idx, w * W[:, c], minlength=RES ** 3)
    return out


def cic_offset(s, ref):
    """Which cell convention reproduces the cached JAX deposit `ref` (O_1 at s): off = 0 or 0.5."""
    best = None
    for off in (0.0, 0.5):
        d = cic_np(s, onp.ones((len(s), 1)), off)[0].reshape((RES,) * 3)
        err = float(onp.abs(d - ref).max() / ref.max())
        log(f"  CIC convention off={off}: max |numpy - cached| / max = {err:.2e}")
        if best is None or err < best[1]:
            best = (off, err)
    assert best[1] < 1e-3, "numpy CIC does not reproduce the cached deposit"   # 5e-5: float32 positions in the state file
    return best[0]


def load_state(ph):
    from hyppm.inference.heft_rsd_forward import build_q_grid
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{AV.RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    q = onp.asarray(build_q_grid(RES, BOX)).reshape(-1, 3)
    psi_ev = st["psi_ev"].astype(onp.float64)
    return dict(meta=meta, q=q, psi_ev=psi_ev, x=(q + psi_ev) % BOX, s=st["s"].astype(onp.float64),
                psi_za=st["psi_za"], dLz=st["dL"].astype(onp.float64) * meta["D_z"])


# ============================================================================== stage 1: haloes
def halos(ph):
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    OUT3.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cat = CompaSOHaloCatalog(f"{AV.ABA}/small/AbacusSummit_small_c000_ph{ph}/halos/z{AV.Z:.3f}",
                             fields=["N", "x_L2com", "v_L2com", "npstartA", "npoutA", "sigmav3d_L2com"],
                             subsamples=dict(A=True, rv=True, pid=True), unpack_bits=["lagr_pos"], cleaned=False)
    mp = float(cat.header["ParticleMassHMsun"])
    hal = cat.halos
    M = onp.asarray(hal["N"], onp.float64) * mp
    x = (onp.asarray(hal["x_L2com"], onp.float64) + 0.5 * BOX) % BOX
    v = onp.asarray(hal["v_L2com"], onp.float64)
    sv3 = onp.asarray(hal["sigmav3d_L2com"], onp.float64)
    ps, pn = onp.asarray(hal["npstartA"], onp.int64), onp.asarray(hal["npoutA"], onp.int64)
    sv = onp.asarray(cat.subsamples["vel"], onp.float64)
    lq_raw = onp.asarray(cat.subsamples["lagr_pos"], onp.float64)
    log(f"[ph{ph}] {len(M)} haloes, {len(sv)} subsample particles, lagr_pos range {lq_raw.min():.1f}..{lq_raw.max():.1f}, "
        f"sum npoutA {pn.sum()}  ({time.time() - t0:.0f}s)")
    nh, npart = len(M), int(pn.sum())
    hid = onp.repeat(onp.arange(nh), pn)
    idx = onp.repeat(ps, pn) + (onp.arange(npart) - onp.repeat(onp.cumsum(pn) - pn, pn))
    dvz = sv[idx, 2] - v[hid, 2]
    m1 = onp.bincount(hid, dvz, nh) / onp.maximum(pn, 1)
    m2 = onp.bincount(hid, dvz ** 2, nh) / onp.maximum(pn, 1)
    sig_sub = onp.sqrt(onp.maximum(m2 - m1 ** 2, 0.0)) * AV.RSD_FAC          # comoving Mpc/h, LOS
    st = load_state(ph)
    psi_grid = st["psi_ev"].reshape((RES,) * 3 + (3,))
    best = None
    for shift in (0.5 * BOX, 0.0):
        lq = (lq_raw + shift) % BOX
        ref = lq[ps]
        d = (lq[idx] - ref[hid] + 0.5 * BOX) % BOX - 0.5 * BOX
        qh = (ref + onp.stack([onp.bincount(hid, d[:, c], nh) for c in range(3)], 1) / onp.maximum(pn, 1)[:, None]) % BOX
        rq = onp.sqrt(onp.bincount(hid, (d ** 2).sum(1), nh) / onp.maximum(pn, 1))
        pred = (qh + onp.stack([gather(psi_grid[..., c], qh, 0.0) for c in range(3)], 1)) % BOX
        dd = onp.sqrt((((pred - x + 0.5 * BOX) % BOX - 0.5 * BOX) ** 2).sum(1))
        ok = pn >= 20
        med, p90 = float(onp.median(dd[ok])), float(onp.percentile(dd[ok], 90))
        log(f"  lagr shift {shift:5.1f}: |q_h + psi_ev(q_h) - x_h| median {med:.2f}, 90% {p90:.2f} Mpc/h (haloes with >= 20 "
            f"subsample particles: {ok.sum()})")
        if best is None or med < best[0]:
            best = (med, shift, qh, rq)
    med, shift, qh, rq = best
    assert med < 5.0, "halo Lagrangian centroids do not map onto the forward's particles"
    meta = json.loads(str(onp.load(AV.OUT / f"ph{ph}.npz")["meta"]))
    lmin = meta["hod_sat"]["log_Mmin"]
    sig_, dl1, al = AV.HODS["sat"]
    from scipy.special import erf
    lM = onp.log10(onp.maximum(M, 1.0))
    nc = 0.5 * (1 + erf((lM - lmin) / sig_))
    ns = nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** al
    ns[pn == 0] = 0
    s_rms = float(onp.sqrt((ns * sig_sub ** 2).sum() / ns.sum()))
    s_mean = float((ns * sig_sub).sum() / ns.sum())
    log(f"[ph{ph}] HOD 'sat' satellites: width RMS over satellites {s_rms:.2f} Mpc/h ({s_rms / AV.RSD_FAC:.0f} km/s), mean "
        f"{s_mean:.2f}; the 7.51 field-level mixture fit gave sigma_1 8.69 (f_s 0.286)")
    onp.savez(OUT3 / f"ph{ph}_halos.npz", M=M, x=x, v=v, q=qh, rq=rq, sig_sub=sig_sub, sv3=sv3, pn=pn, ns=ns,
              meta=json.dumps(dict(mp=mp, shift=shift, log_Mmin=lmin, sat_rms=s_rms, sat_mean=s_mean, centroid_err_med=med)))
    log(f"[ph{ph}] saved {OUT3 / f'ph{ph}_halos.npz'}  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 2: the scan
class Modes:
    """The k-space bookkeeping of abacus_tracer_validation.box_modes / fit, in-sample on one box."""

    def __init__(self, z):
        kx, ky, kz = AV.kgrid()
        kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
        wH = onp.full(kz.shape[-1], 2.0)
        wH[0] = 1.0
        wH[-1] = 1.0
        wH = onp.broadcast_to(wH[None, None, :], kmag.shape)
        self.sel = (kmag > 0) & (kmag <= AV.K_SC)
        self.k = kmag[self.sel]
        self.w = wH[self.sel]
        s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
        cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
        self.ctsc = (cic(kx) * cic(ky) * cic(kz))[self.sel]
        self.kz = onp.broadcast_to(kz, kmag.shape)[self.sel]
        self.fw = self.w * (self.k <= AV.K_FIT)
        self.ib = onp.digitize(self.k, AV.EDGES) - 1
        self.ok = (self.ib >= 0) & (self.ib < len(AV.EDGES) - 1)
        self.band = (self.k > 0.1) & (self.k <= 0.4)
        self.T, self.N = {}, {}
        for t in TARGETS:
            f = z[t].astype(onp.float64)
            self.N[t] = float(f.sum())
            self.T[t] = self.fk(f / f.mean() - 1.0)

    def fk(self, f):
        return onp.fft.rfftn(f)[self.sel] / RES ** 3

    def fit(self, chs, t):
        n = len(chs)
        A_ = onp.zeros((n, n))
        b_ = onp.zeros(n)
        for i in range(n):
            b_[i] = (self.fw * (chs[i] * self.T[t].conj()).real).sum()
            for j in range(i, n):
                A_[i, j] = A_[j, i] = (self.fw * (chs[i] * chs[j].conj()).real).sum()
        return onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / n * onp.eye(n), b_)

    def score(self, chs, c, t):
        mdl = sum(ci * ch for ci, ch in zip(c, chs))
        r_ = self.T[t] - mdl
        nb = len(AV.EDGES) - 1
        bc = lambda v: onp.bincount(self.ib[self.ok], (self.w * v)[self.ok], nb)
        Pe, Pt, Pm, X = bc(abs(r_) ** 2), bc(abs(self.T[t]) ** 2), bc(abs(mdl) ** 2), bc((mdl * self.T[t].conj()).real)
        Ps = bc(self.ctsc / self.N[t])
        band = float((self.w * abs(r_) ** 2)[self.band].sum() / (self.w * self.ctsc / self.N[t])[self.band].sum())
        return dict(n_par=len(chs), coef=[float(v) for v in c], Perr_over_Pshot=(Pe / Ps).tolist(),
                    r=(X / onp.sqrt(Pt * Pm)).tolist(), band=band)


def fmt(sc):
    e = AV.EDGES
    pick = lambda lo, hi: int(onp.argmin(onp.abs(onp.sqrt(e[:-1] * e[1:]) - onp.sqrt(lo * hi))))
    i = [pick(0.1, 0.15), pick(0.2, 0.25), pick(0.3, 0.4)]
    return (f"band 0.1-0.4 {sc['band']:.3f} | P_err/P_shot " + " ".join(f"{sc['Perr_over_Pshot'][j]:.2f}" for j in i)
            + " | r " + " ".join(f"{sc['r'][j]:.3f}" for j in i))


def scan(ph):
    OUT3.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = load_state(ph)
    z = dict(onp.load(AV.OUT / f"ph{ph}.npz"))
    md = Modes(z)
    s, x = st["s"], st["x"]
    off = cic_offset(s, z["O_1_rsd"].astype(onp.float64))
    # the 5 HEFT operators on the Lagrangian grid (particle order), the 7.5 cut
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    o, _ = AEO.ops_from_psi(st["psi_za"].reshape((RES,) * 3 + (3,)), AEO._filter(kmag, "lam"), extras=False)
    O = onp.stack([onp.ones(RES ** 3)] + [o[n].reshape(-1) for n in ("O_delta", "O_delta2", "O_s2", "O_lap")], 1)
    del o
    log(f"[ph{ph}] operators ready; CIC off {off}  ({time.time() - t0:.0f}s)")
    # the proxies at the particles
    prox = {f"L{R_L:g}": gauss_smooth(st["dLz"], R_L).reshape(-1)}
    m = cic_np(x, onp.ones((len(x), 1)), off)[0].reshape((RES,) * 3)
    dE = gauss_smooth(m / m.mean() - 1.0, R_E)
    prox[f"E{R_E:g}"] = onp.log1p(onp.maximum(gather(dE, x, off), -0.999))
    prox = {k: v for k, v in prox.items() if k[0] in PROXIES}
    for k, p in prox.items():
        log(f"  proxy {k}: mean {p.mean():+.3f} std {p.std():.3f} range {p.min():+.2f}..{p.max():+.2f}")
    log(f"[ph{ph}] proxies ready  ({time.time() - t0:.0f}s)")
    kzf = onp.fft.rfftfreq(RES, d=DX / (2 * onp.pi))                    # the LOS axis of the rfft layout
    kz_full = kzf[None, None, :]
    # additive: a second pass (more alphas, the exp form) extends the record and the field store instead of redoing it
    jf = ROOT / "results" / f"abacus_fog_mass{TAG}.json"
    res = json.loads(jf.read_text()) if jf.exists() else {}
    if res.get("ph") != ph:
        res = dict(ph=ph, K_FIT=AV.K_FIT, edges=AV.EDGES.tolist(), R_L=R_L, R_E=R_E, n_bins=NB, sig_grid=SIG_GRID,
                   fs_grid=FS_GRID, targets={t: {} for t in TARGETS})
    if TAG:                                             # a tagged pass: the main record's models count as done
        main = ROOT / "results" / "abacus_fog_mass.json"
        if main.exists():
            for t in TARGETS:
                res["targets"][t].update(json.loads(main.read_text())["targets"][t])
    ff = OUT3 / f"ph{ph}_fields{TAG}.npz"
    fields = {k: v for k, v in onp.load(ff).items() if k != "meta"} if ff.exists() else {}
    fields["T_sat"] = (z["T_sat"] / z["T_sat"].mean() - 1.0).astype(onp.float32)
    for t in TARGETS:                                   # the first pass wrote the ladder under its long name
        if "S3 ladder (3 hats x cen/sat + O_1)" in res["targets"][t]:
            res["targets"][t]["S3 ladder"] = res["targets"][t].pop("S3 ladder (3 hats x cen/sat + O_1)")
    done = lambda name: all(name in res["targets"][t] for t in TARGETS)

    def save():
        jf.write_text(json.dumps(res, indent=1))
        onp.savez(ff, meta=json.dumps(dict(ph=ph)), **fields)

    centred = lambda f: (f - f.mean()).astype(onp.float32)

    def to_k(fz):
        """x, y FFTs of a z-rfft'd field -> rfftn layout, selected modes / N."""
        return sfft.fft2(fz, axes=(0, 1), workers=32)[md.sel] / RES ** 3

    def real_field(fz):
        return sfft.irfftn(sfft.fft2(fz, axes=(0, 1), workers=32), s=(RES,) * 3, workers=32)

    def width_model(name, g, keep):
        """g (N,) = sigma(q)/sigma_1 per particle. Returns the best mixture and split fits for each target."""
        t1 = time.time()
        if g is None:
            nb, b, gb = 1, onp.zeros(len(s), onp.int64), onp.ones(1)
        else:
            lo, hi = max(float(g.min()), 0.02), float(g.max())
            edges = onp.geomspace(lo, hi * 1.0001, NB + 1)
            b = onp.clip(onp.searchsorted(edges, g, side="right") - 1, 0, NB - 1)
            gb = onp.sqrt(onp.bincount(b, g ** 2, NB) / onp.maximum(onp.bincount(b, minlength=NB), 1))
            nb = NB
        order = onp.argsort(b, kind="stable")
        counts = onp.bincount(b, minlength=nb)
        starts = onp.concatenate([[0], onp.cumsum(counts)])
        Z = onp.zeros((nb, 5, RES, RES, RES // 2 + 1), onp.complex128)       # z-rfft of each bin's 5 deposits
        for i in range(nb):
            sel = order[starts[i]:starts[i + 1]]
            if len(sel) == 0:
                continue
            D = cic_np(s[sel], O[sel], off).reshape(5, RES, RES, RES)
            Z[i] = sfft.rfft(D, axis=3, workers=32)
        Cz = Z.sum(0)                                                          # the undamped channels
        Ck = [to_k(Cz[n]) for n in range(5)]
        out = {}
        for t in TARGETS:
            best_mix, best_split = None, None
            for sg in SIG_GRID:
                K = onp.exp(-0.5 * (kz_full * sg) ** 2 * (gb ** 2)[:, None, None, None])      # (nb, 1, 1, nz)
                Sz = (K[:, None] * Z).sum(0)
                Sk = [to_k(Sz[n]) for n in range(5)]
                for fs in FS_GRID:
                    G = [(1 - fs) * Ck[n] + fs * Sk[n] for n in range(5)]
                    c = md.fit(G, t)
                    sc = md.score(G, c, t)
                    sc.update(sigma_1=sg, f_s=fs)
                    if best_mix is None or sc["band"] < best_mix["band"]:
                        best_mix = sc
                        if keep and t == "T_sat":
                            best_mix["_field"] = real_field(sum(ci * ((1 - fs) * Cz[n] + fs * Sz[n]) for n, ci in enumerate(c)))
                c = md.fit(Ck + Sk, t)
                sc = md.score(Ck + Sk, c, t)
                sc.update(sigma_1=sg)
                if best_split is None or sc["band"] < best_split["band"]:
                    best_split = sc
            out[t] = dict(mixture=best_mix, split=best_split)
            log(f"  {t} {name:34s} mixture (sigma_1 {best_mix['sigma_1']:4.1f}, f_s {best_mix['f_s']:.2f}): {fmt(best_mix)}")
            log(f"  {t} {name:34s} split   (sigma_1 {best_split['sigma_1']:4.1f}, 10 coef)  : {fmt(best_split)}")
        log(f"  [{name}] {nb} bins, {time.time() - t1:.0f}s")
        return out, Ck, Cz

    # references
    if not done("HEFT + mixture"):
        out0, Ck, Cz = width_model("HEFT + mixture (alpha = 0)", None, keep=True)
        for t in TARGETS:
            c = md.fit(Ck, t)
            res["targets"][t]["HEFT (no FoG)"] = md.score(Ck, c, t)
            log(f"  {t} {'HEFT (no FoG)':34s}: {fmt(res['targets'][t]['HEFT (no FoG)'])}")
            res["targets"][t]["HEFT + mixture"] = {k: v for k, v in out0[t]["mixture"].items() if k != "_field"}
            res["targets"][t]["HEFT + split damping"] = out0[t]["split"]
            if t == "T_sat":
                fields["HEFT (no FoG)"] = centred(real_field(sum(ci * Cz[n] for n, ci in enumerate(c))))
                fields["HEFT + mixture"] = centred(out0[t]["mixture"]["_field"])
        del Cz
    if not done("S3 ladder"):
        # the cached ladder channels
        B = AV.hats(3)
        zf = lambda n: z[n].astype(onp.float64)
        lad = ([sum(B[j, i] * zf(f"C{l}_cen") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)]
               + [sum(B[j, i] * zf(f"C{l}_sat") for i, l in enumerate(AV.LEV) if B[j, i] > 0) for j in range(3)] + [zf("O_1_rsd")])
        sc_f = sum(zf(f"C{l}_old") for l in AV.LEV)
        for t in TARGETS:
            ch = [md.fk(f) for f in lad]
            c = md.fit(ch, t)
            res["targets"][t]["S3 ladder"] = md.score(ch, c, t)
            log(f"  {t} {'S3 ladder (7)':34s}: {fmt(res['targets'][t]['S3 ladder'])}")
            if t == "T_sat":
                fields["S3 ladder"] = centred(sum(ci * f for ci, f in zip(c, lad)))
            ch = [md.fk(sc_f)]
            c = md.fit(ch, t)
            res["targets"][t]["SC fixed (production)"] = md.score(ch, c, t)
            log(f"  {t} {'SC fixed (production)':34s}: {fmt(res['targets'][t]['SC fixed (production)'])}")
    save()
    log(f"[ph{ph}] references done  ({time.time() - t0:.0f}s)")
    # the width models
    for pk, p in prox.items():
        for form, vals in (("sp", ALPHAS), ("exp", BETAS)):
            for v in vals:
                name = model_name(pk, form, v)
                if done(name):
                    continue
                out, _, _ = width_model(name, g_of(p, v, form), keep=True)
                for t in TARGETS:
                    res["targets"][t][name] = {k: v_ for k, v_ in out[t]["mixture"].items() if k != "_field"}
                    res["targets"][t][name + " split"] = out[t]["split"]
                fields[name] = centred(out["T_sat"]["mixture"]["_field"])
                for pk_ in prox:
                    cands = [n for n in res["targets"]["T_sat"] if n.startswith(f"HEFT + sigma({pk_}),") and not n.endswith(" split")]
                    if cands:
                        res[f"best_{pk_}"] = min(cands, key=lambda n: res["targets"]["T_sat"][n]["band"])
                save()
                log(f"[ph{ph}] {name} done  ({time.time() - t0:.0f}s)")
    log(f"[ph{ph}] saved results/abacus_fog_mass.json and {ff}  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 3: figures
INK, INK2, GRID = "#1f1e1b", "#52514e", "#e1e0d9"
C_HEFT, C_S3, C_L, C_E, C_TRUTH, C_EVR = "#52514e", "#1baf7a", "#2a78d6", "#eb6834", "#1f1e1b", "#eda100"


def _style(plt):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                         "font.size": 9.5, "legend.frameon": False})


def _best(res, pk):
    """(name, form, value, score dict) of the best width model for proxy pk, or None."""
    d = res["targets"]["T_sat"]
    cands = [n for n in d if n.startswith(f"HEFT + sigma({pk}),") and not n.endswith(" split")]
    if not cands:
        return None
    n = min(cands, key=lambda k: d[k]["band"])
    _, form, v = parse_name(n)
    return n, form, v, d[n]


def _load_res(ph=None):
    """All scan records (the main one and any FM_TAG passes) merged: later files add models."""
    res = None
    for jf in sorted((ROOT / "results").glob("abacus_fog_mass*.json")):
        r = json.loads(jf.read_text())
        if ph is not None and r.get("ph") != ph:
            continue
        if res is None:
            res = r
        else:
            for t in TARGETS:
                res["targets"][t].update(r["targets"][t])
    if res is None:
        return None
    for t in TARGETS:
        if "S3 ladder (3 hats x cen/sat + O_1)" in res["targets"][t]:
            res["targets"][t]["S3 ladder"] = res["targets"][t].pop("S3 ladder (3 hats x cen/sat + O_1)")
    return res


def fig_width(ph):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    from hyppm.tracer import hs_collapse_anneal as A
    from hyppm.tracer.halo_surrogate import sigma_v_evrard
    h = onp.load(OUT3 / f"ph{ph}_halos.npz")
    hm = json.loads(str(h["meta"]))
    M, qh, xh, sig_sub, pn = h["M"], h["q"], h["x"], h["sig_sub"], h["pn"]
    res = _load_res(ph)
    st = load_state(ph)
    off = 0.0
    pL = gather(gauss_smooth(st["dLz"], R_L), qh, 0.0)
    m = cic_np(st["x"], onp.ones((len(st["x"]), 1)), off)[0].reshape((RES,) * 3)
    pE = onp.log1p(onp.maximum(gather(gauss_smooth(m / m.mean() - 1.0, R_E), xh, off), -0.999))
    ok = pn >= 20
    lM = onp.log10(M)
    mb = onp.arange(12.0, 15.6, 0.2)
    ib = onp.digitize(lM, mb) - 1
    stat = lambda v, sel: onp.array([(onp.percentile(v[sel & (ib == i)], (16, 50, 84)) if (sel & (ib == i)).sum() >= 15
                                      else [onp.nan] * 3) for i in range(len(mb) - 1)])
    mc = 10 ** (0.5 * (mb[:-1] + mb[1:]))
    tr = stat(sig_sub, ok)
    log(f"  Evrard 1D width at 1e14 / 1e15 Msun/h, z = 0.2: "
        f"{sigma_v_evrard(1e14, a=AV.A_END, E_a=AV.E_Z):.0f} / {sigma_v_evrard(1e15, a=AV.A_END, E_a=AV.E_Z):.0f} km/s")
    mix = (res["targets"]["T_sat"]["HEFT + mixture"] if res else dict(sigma_1=8.69, f_s=0.286))
    prox = {"L": (pL, C_L, f"delta_L^R(q), R = {R_L:g} Mpc/h (LPT level)", f"L{R_L:g}"),
            "E": (pE, C_E, f"ln(1 + delta) evolved, R = {R_E:g} Mpc/h", f"E{R_E:g}")}
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1.1]))
    a = ax[0]
    a.fill_between(mc, tr[:, 0], tr[:, 2], color=C_TRUTH, alpha=0.12, lw=0)
    a.plot(mc, tr[:, 1], "-", color=C_TRUTH, lw=2.2, label="Abacus: LOS dispersion of the host's particles (median, 16-84%)")
    a.axhline(hm["sat_rms"], color=C_TRUTH, lw=1, ls=":", label=f"RMS over the HOD's satellites: {hm['sat_rms']:.1f} Mpc/h")
    Mg = onp.geomspace(1e12, 4e15, 100)
    a.plot(Mg, sigma_v_evrard(Mg, a=AV.A_END, E_a=AV.E_Z) * AV.RSD_FAC, "--", color=C_EVR, lw=1.6, label="Evrard+08 virial scaling (1D)")
    Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    efac = AV.E_Z ** (0.3361 - 1.0) / AV.A_END
    a.plot([masses[l] for l in A.LEVELS], [sig_los[l] / gamma * efac for l in A.LEVELS], "s-", color=C_S3, ms=5, lw=1.6,
           label="S3 ladder: width per level at the level mass (held)")
    a.axhline(mix["sigma_1"], color=C_HEFT, lw=2, label=f"HEFT + mixture: one width sigma_1 = {mix['sigma_1']:g}, f_s {mix['f_s']:.2f}")
    for lab, (p, col, nm, pk) in prox.items():
        b = _best(res, pk) if res else None
        if b:
            n, form, v, sc = b
            w = stat(sc["sigma_1"] * g_of(p, v, form), ok)
            a.fill_between(mc, w[:, 0], w[:, 2], color=col, alpha=0.15, lw=0)
            a.plot(mc, w[:, 1], "-", color=col, lw=2, label=f"HEFT + sigma(q), p = {nm}: {n.split(', ')[1]}, sigma_1 {sc['sigma_1']:g}, f_s {sc['f_s']:.2f}")
    # the virial kick (7.56): alpha sqrt(depth / 3) of OUR potential well at the halo, alpha from the out-of-sample galaxy record
    jo = ROOT / "results" / f"abacus_fog_oos{AV.RTAG}.json"
    if jo.exists():
        d = json.loads(jo.read_text())["targets"]["T_sat"]
        pn_ = [k for k in d if k.startswith("HEFT + sigma(P") and not k.endswith(" split")]
        if pn_:
            kx, ky, kz = AV.kgrid()
            k2 = kx ** 2 + ky ** 2 + kz ** 2
            R_P = float(pn_[0].split("sigma(P")[1].split(")")[0])
            dk = onp.fft.rfftn(m / m.mean() - 1.0)
            phik = onp.where(k2 > 0, -dk / onp.where(k2 > 0, k2, 1.0), 0.0)
            phi = onp.fft.irfftn(phik, s=m.shape, axes=(0, 1, 2))
            phiR = onp.fft.irfftn(phik * onp.exp(-0.5 * k2 * R_P ** 2), s=m.shape, axes=(0, 1, 2))
            depth = gather(phiR - phi, xh, off)
            al = d[pn_[0]]["sigma_1"]
            for a_, ls, lab_ in ((al, "-", f"galaxy fit, alpha {al:g}, f_s {d[pn_[0]]['f_s']:.2f}"), (0.6, "--", "matter calibration, alpha 0.6")):
                w = stat(a_ * onp.sqrt(onp.maximum(depth, 0) / 3.0), ok)
                a.plot(mc, w[:, 1], ls, color="#6250d6", lw=2, label=f"virial kick, sqrt(well depth/3) of OUR potential at the halo: {lab_}")
                if ls == "-":
                    a.fill_between(mc, w[:, 0], w[:, 2], color="#6250d6", alpha=0.15, lw=0)
    a.set(xscale="log", yscale="log", xlim=(1e12, 4e15), ylim=(0.4, 30), xlabel="host halo mass M [Msun/h] (CompaSO)",
          ylabel=f"LOS width [Mpc/h comoving]  (x {1 / AV.RSD_FAC:.0f} = km/s)",
          title="what a satellite's FoG width is, and what each model gives it")
    a.legend(fontsize=7.2, loc="upper left")
    a.grid(True, color=GRID, lw=0.6)
    b = ax[1]
    for lab, (p, col, nm, pk) in prox.items():
        w = stat(p, ok)
        b.fill_between(mc, w[:, 0], w[:, 2], color=col, alpha=0.15, lw=0)
        b.plot(mc, w[:, 1], "-", color=col, lw=2, label=nm + (" at the Lagrangian centroid" if lab == "L" else " at the halo"))
    b.set(xscale="log", xlim=(1e12, 4e15), xlabel="host halo mass M [Msun/h]", ylabel="density proxy p at the halo",
          title="the proxies vs mass (median, 16-84%): the mapping's width")
    b.axhline(0, color=GRID, lw=1)
    b.legend(fontsize=8, loc="upper left")
    b.grid(True, color=GRID, lw=0.6)
    c = ax[2]
    if res:
        rows = []
        d = res["targets"]
        for n, lab, col in (("HEFT (no FoG)", "HEFT, no FoG", C_HEFT), ("HEFT + mixture", "HEFT + mixture (production form)", C_HEFT),
                            ("HEFT + split damping", "HEFT + per-operator damping (10)", C_HEFT), ("S3 ladder", "S3 ladder, own FoG (7)", C_S3),
                            ("SC fixed (production)", "SC fixed (1)", C_S3)):
            if n in d["T_sat"]:
                rows.append((lab, col, d["T_sat"][n]["band"], d["T_bgs"][n]["band"]))
        for lab, (p, col, nm, pk) in prox.items():
            names = sorted([n for n in d["T_sat"] if n.startswith(f"HEFT + sigma({pk}),") and not n.endswith(" split")],
                           key=lambda n: (parse_name(n)[1], parse_name(n)[2]))
            for n in names:
                rows.append((f"sigma(q) from {pk}, {n.split(', ')[1]}", col, d["T_sat"][n]["band"], d["T_bgs"][n]["band"]))
        y = onp.arange(len(rows))[::-1]
        for yi, (lab, col, bs, bb) in zip(y, rows):
            c.plot([bs], [yi], "o", color=col, ms=6)
            c.plot([bb], [yi], "s", color=col, ms=5, mfc="none")
        c.set_yticks(y)
        c.set_yticklabels([r[0] for r in rows], fontsize=7.5)
        c.plot([], [], "o", color=INK2, label="target 'sat' (f_sat 0.29)")
        c.plot([], [], "s", color=INK2, mfc="none", label="target 'bgs' (f_sat 0.07)")
        c.set(xlabel="P_err / P_shot over k 0.1-0.4 (in-sample, best sigma_1 and f_s)", title=f"ph{ph}: fits at k <= {AV.K_FIT}")
        c.legend(fontsize=7.5, loc="upper left")
        c.grid(True, axis="x", color=GRID, lw=0.6)
    else:
        c.text(0.5, 0.5, "scan not run yet", ha="center", transform=c.transAxes)
    fig.suptitle(f"FoG width vs host mass, AbacusSummit small ph{ph}, z = 0.2 (HOD 'sat', f_sat 0.29; haloes with >= 20 subsample "
                 f"particles; Lagrangian centroids from the unpacked PIDs, |q_h + psi(q_h) - x_h| median {hm['centroid_err_med']:.1f} Mpc/h)",
                 fontsize=9.5)
    fig.tight_layout()
    out = FIG / "abacus_fog_mass_width.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


def fig_slices(ph, zoom=160.0, slab=6.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.patches import Rectangle
    _style(plt)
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
    f = {}
    for ff in sorted(OUT3.glob(f"ph{ph}_fields*.npz")):
        f.update({k: v for k, v in onp.load(ff).items() if k != "meta"})
    res = _load_res(ph)
    d = res["targets"]["T_sat"]
    T = f["T_sat"].astype(onp.float64)
    cols = [("HEFT (no FoG)", "HEFT, no FoG"), ("HEFT + mixture", "HEFT + mixture kernel (production form)")]
    for pk, nm in ((f"L{R_L:g}", f"delta_L^R, R = {R_L:g} (LPT level)"), (f"E{R_E:g}", f"the evolved density, R = {R_E:g}")):
        b = _best(res, pk)
        if b:
            key = b[0] if b[0] in f else f"HEFT + sigma({pk})"          # the first pass stored only its best field
            if key in f:
                cols.append((key, f"HEFT + sigma(q) from {nm}: {b[0].split(', ')[1]}"))
                d[key] = d[b[0]]
    cols.append(("S3 ladder", "S3 collapse ladder, own virial FoG"))
    cols = [(k, l) for k, l in cols if k in f]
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
    from scipy.ndimage import gaussian_filter
    sm = lambda v: gaussian_filter(v, 1.5, mode="wrap")              # the residual row: 3 Mpc/h smoothing, else shot noise
    rsd = {k: sm(pan[k] - pan["target"])[zs] for k, _ in cols}
    rmax = float(onp.percentile(onp.abs(onp.concatenate([v.ravel() for v in rsd.values()])), 99.5))
    nc = len(cols) + 1
    fig, ax = plt.subplots(3, nc, figsize=(3.4 * nc, 10.6))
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
                          f"(colour scale +-{rmax:.1f}; red = model too high)\nLOS vertical, native 1.95 Mpc/h cells, 6 Mpc/h slab\n"
                          "coefficients fit in-sample at k <= 0.4", va="top", fontsize=8, transform=ax[2, j].transAxes)
        else:
            sc = d.get(k, {})
            ttl = lab + (f"\nP_err/P_shot 0.1-0.4: {sc['band']:.3f}" if sc else "")
            if "sigma_1" in sc:
                ttl += f"; sigma_1 {sc['sigma_1']:g}, f_s {sc['f_s']:.2f}"
            ax[0, j].set_title(ttl, fontsize=8)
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
    fig.suptitle(f"Fingers of God at the field level, AbacusSummit small ph{ph}, z = 0.2: the target against HEFT without FoG, "
                 f"with the production mixture kernel, with a density-conditioned per-particle width, and the S3 ladder", fontsize=10)
    fig.tight_layout()
    out = FIG / "abacus_fog_mass_slices.png"
    fig.savefig(out, dpi=120)
    log(f"-> {out}")


if __name__ == "__main__":
    stage = sys.argv[1]
    ph = sys.argv[2] if len(sys.argv) > 2 else "3001"
    if stage == "halos":
        halos(ph)
    elif stage == "scan":
        scan(ph)
    elif stage == "figs":
        fig_width(ph)
        if (OUT3 / f"ph{ph}_fields.npz").exists():
            fig_slices(ph)
    else:
        raise SystemExit(__doc__)
