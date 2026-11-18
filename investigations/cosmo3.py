"""SAMPLING_RESULTS 9.46: the field-level sampler in theta = (omega_m, ln(10^10 A_s), h) (user, 2026-10-30), n_s and omega_b held. On top of omega_hmc_open's model.

The map theta -> (S_k, vfac, tab) on device, differentiable: P(k, a = 1) = (8 pi^2 / 25) A_s k H0^-4 (k h / 0.05)^(n_s - 1) T_EH(k; Omega_m, Omega_b, h)^2 (g(Omega_m) / Omega_m)^2, k in h/Mpc, H0 = 1 / 2997.92458,
T_EH = DiscoDJ's eisenstein_hu (the same function the table uses), Omega_m = omega_m / h^2, Omega_b = omega_b / h^2, g = D(1) / (D(a) / a)|_{a = 0.01} (DiscoDJ's D: no radiation, so A_s here is THIS model's, not CLASS's).
The dynamics depend on Omega_m alone: step constants, 2LPT factors and the RSD factor come from split_table's 1-D spline, unchanged. sigma_8 is derived.

    python cosmo3.py gate            (the map against a direct DiscoDJ build; dU/dtheta against finite differences)
    python cosmo3.py probe STATE...  (the theta geometry at chain states, against the fixed-sigma_8 slice)
    python cosmo3.py run             (the chain: joint HMC on (u, theta), dense theta mass; C3_WARM = a 1-D chain's state.npz to continue from its phases on the fixed-sigma_8 slice, else WF-CR at OM_START_OM + anneal + hold)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1] if len(sys.argv) > 1 else "import"
ARGS = sys.argv[2:]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import omega_hmc_open as M                             # noqa: E402
from discodj.cosmology.transfer_functions import eisenstein_hu   # noqa: E402
from discodj.cosmology.cosmo_utils import get_sigma8_squared_from_Pk   # noqa: E402
from scipy.interpolate import CubicSpline              # noqa: E402

log = M.log
H0 = 1.0 / 2997.92458
NAMES = ("omega_m", "ln1e10As", "h", "ln_alpha")
PGD = bool(os.environ.get("C3_PGD_PRIOR"))             # 9.62: "mean,sd" of the Gaussian prior on ln alpha; sampled with theta. OM_PGD=1 too
PGD_MU, PGD_SD = [float(v) for v in os.environ.get("C3_PGD_PRIOR", "0,1").split(",")]
assert not PGD or M.PGD_ON


class _C:                                              # what eisenstein_hu reads from a cosmology
    def __init__(self, Om, Ob, h):
        self.Omega_m, self.Omega_b, self.h = Om, Ob, h


class Theta3:
    def __init__(self):
        kw0 = M.cosmo_kwargs(M.OM_TRUE)
        self.h0, self.ns, self.Ob0 = float(kw0["h"]), float(kw0["n_s"]), float(kw0["Omega_b"])
        self.ob = self.Ob0 * self.h0 ** 2              # omega_b held (Omega_b moves with h)
        self.om0 = M.OM_TRUE
        ev = M.split_table()["ev"]; nodes = M.split_table()["nodes"]; self.ev = ev
        f = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_g_{M.COSMO_NAME or 'quijote'}_{nodes[0]:.4f}_{nodes[-1]:.4f}_{len(nodes)}.npy")
        if f.exists():
            gt = onp.load(f)
        else:
            def g_of(o):
                c = M.build_cosmo(float(o)).cosmo
                return float(c.Dplus(1.0)) / (float(c.Dplus(0.01)) / 0.01)
            gt = onp.array([g_of(o) for o in nodes]); onp.save(f, gt)
        sp = CubicSpline(nodes, gt); self.gc = jnp.asarray(sp.c); self.gx0 = float(nodes[0]); self.gh = float(nodes[1] - nodes[0]); self.gn = len(nodes) - 1
        km = M.kgrid(); ku, kinv = onp.unique(km.ravel(), return_inverse=True)
        self.ku = jnp.asarray(onp.where(ku > 0, ku, 1.0)); self.KI = jnp.asarray(kinv.reshape(km.shape)); self.K0 = jnp.asarray(km == 0)
        self.k8 = jnp.geomspace(1e-5, max(2 * onp.pi / M.DX * onp.sqrt(3.0), 1e3), 1000)
        self.camb = None
        if os.environ.get("C3_CAMB"):                  # 9.59: CAMB's linear P(k, z = 0; omega_m, h) from camb_vs_ic.py's table, differentiable: tensor cubic spline (the same not-a-knot spline as cosmo3_pk) in (omega_m, h), linear in ln k onto this grid. ln A is then CAMB's own A_s: the truth at c000 is ln(10^10 * 2.083e-9)
            CT = onp.load(os.environ["C3_CAMB"]); W_, H_ = onp.asarray(CT["W"]), onp.asarray(CT["H"]); lnk = onp.log(CT["k"]); lku = onp.log(onp.asarray(self.ku)); T_ = onp.asarray(CT["lnP"])
            Tu = onp.stack([onp.stack([onp.interp(lku, lnk, T_[i, j]) for j in range(len(H_))]) for i in range(len(W_))])
            self.camb = dict(Tu=jnp.asarray(Tu), Ts=jnp.asarray(onp.log(CT["s8"])), cW=jnp.asarray(CubicSpline(W_, onp.eye(len(W_))).c), cH=jnp.asarray(CubicSpline(H_, onp.eye(len(H_))).c), W0=float(W_[0]), dW=float(W_[1] - W_[0]), nW=len(W_) - 1, H0=float(H_[0]), dH=float(H_[1] - H_[0]), nH=len(H_) - 1, lnA_ref=float(onp.log(2.083e-9 * 1e10)), W=W_, H=H_)
        # theta at the fiducial cosmology: ln A_s from the table's own sigma_8 normalisation (so the fiducial spectrum is the 1-D harness's to rounding)
        self.lnA0 = float(self.lnA_at_sigma8(self.om0, float(kw0["sigma8"]), self.h0))
        self.jit_S = jax.jit(self.S_k); self.jit_s8 = jax.jit(self.sigma8)

    def g(self, om):
        i = jnp.clip(jnp.floor((om - self.gx0) / self.gh).astype(jnp.int32), 0, self.gn - 1); t = om - (self.gx0 + self.gh * i); c = self.gc[:, i]
        return ((c[0] * t + c[1]) * t + c[2]) * t + c[3]

    def _cw(self, wm, h):
        C = self.camb; iw = jnp.clip(jnp.floor((wm - C["W0"]) / C["dW"]).astype(jnp.int32), 0, C["nW"] - 1); ih = jnp.clip(jnp.floor((h - C["H0"]) / C["dH"]).astype(jnp.int32), 0, C["nH"] - 1)
        tw = wm - (C["W0"] + C["dW"] * iw); th_ = h - (C["H0"] + C["dH"] * ih); a = C["cW"][:, iw]; b = C["cH"][:, ih]
        return ((a[0] * tw + a[1]) * tw + a[2]) * tw + a[3], ((b[0] * th_ + b[1]) * th_ + b[2]) * th_ + b[3]

    def lnP_camb_u(self, th):
        wW, wH = self._cw(th[0], th[2]); return jnp.einsum("i,j,ijk->k", wW, wH, self.camb["Tu"]) + th[1] - self.camb["lnA_ref"]

    def lnP(self, th, k):
        wm, lnA, h = th[0], th[1], th[2]; om = wm / h ** 2
        T = eisenstein_hu(_C(om, self.ob / h ** 2, h), k)
        return (jnp.log(8 * jnp.pi ** 2 / 25.0) + lnA - jnp.log(1e10) + jnp.log(k) - 4 * jnp.log(H0) + (self.ns - 1) * jnp.log(k * h / 0.05)
                + 2 * jnp.log(jnp.abs(T)) + 2 * jnp.log(self.g(om) / om))

    def sigma8(self, th):
        if self.camb is not None:
            wW, wH = self._cw(th[0], th[2]); return jnp.exp(wW @ self.camb["Ts"] @ wH + 0.5 * (th[1] - self.camb["lnA_ref"]))
        return jnp.sqrt(get_sigma8_squared_from_Pk(self.k8, jnp.exp(self.lnP(th, self.k8))))

    def lnA_at_sigma8(self, om, s8, h):
        th = jnp.asarray([om * h ** 2, 3.0, h])
        return 3.0 + 2 * jnp.log(s8 / self.sigma8(th))       # holds for the CAMB branch too: sigma_8 scales as sqrt(A)

    def theta_of(self, om, s8=None, h=None):
        """the theta on the fixed-sigma_8 slice at this Omega_m: its spectrum is the 1-D harness's exactly (h, omega_b, sigma_8 at the fiducial)."""
        h = self.h0 if h is None else h; s8 = float(M.cosmo_kwargs(om)["sigma8"]) if s8 is None else s8
        return onp.array([om * h ** 2, float(self.lnA_at_sigma8(om, s8, h)), h])

    def S_k(self, th):
        lp = self.lnP_camb_u(th) if self.camb is not None else self.lnP(th, self.ku)
        return jnp.where(self.K0, 0.0, jnp.exp(0.5 * lp[self.KI]) / M.DX ** 1.5)

    def pack(self, th):
        _sv, vf, tb = self.ev(th[0] / th[2] ** 2)
        if PGD:                                        # 9.62: theta[3] = ln alpha, the PGD amplitude, carried to the forward in the table
            tb = dict(tb, pgd_alpha=jnp.exp(th[3]))
        return self.S_k(th), vf, tb


def build():
    PO = M.Posterior(); T3 = Theta3()
    if PO.Tk is not None:                                   # OM_LIK_KCAP: the production band-limited likelihood (7.33), 7.56 h
        Ut = lambda s, th: PO.Ut_(s, *T3.pack(th), PO.data, PO.Tk)
    else:
        Ut = (lambda s, th: PO.U_(s, *T3.pack(th), PO.data) + 0.5 * ((th[3] - PGD_MU) / PGD_SD) ** 2) if PGD else (lambda s, th: PO.U_(s, *T3.pack(th), PO.data))
    return PO, T3, jax.jit(Ut), jax.jit(jax.value_and_grad(Ut, argnums=(0, 1)))


if MODE == "gate":
    PO, T3, Ut, vgt = build(); t0 = time.time()
    th0 = T3.theta_of(M.OM_TRUE); km = M.kgrid(); pos = km > 0
    P0 = onp.asarray(T3.jit_S(jnp.asarray(th0))) ** 2 * M.DX ** 3; Pt = onp.asarray(PO.p0["sqrt_var"]) ** 2 * M.DX ** 3
    log(f"[gate] ABSOLUTE fiducial: 10^10 A_s {onp.exp(th0[1]):.4f} (this model's, no radiation; CLASS c000 20.83 is the same convention only if D had radiation), ln {th0[1]:.4f}; omega_m {th0[0]:.5f}, h {th0[2]:.4f}; sigma_8 {float(T3.jit_s8(jnp.asarray(th0))):.5f}; g {float(T3.g(M.OM_TRUE)):.4f}")
    log(f"[gate] (1) fiducial S_k^2 vs the table: max |ratio - 1| {onp.abs(P0[pos] / Pt[pos] - 1).max():.2e}")
    dj0 = M.build_cosmo(M.OM_TRUE); kt = jnp.asarray(dj0._pk_table["k"]); Ptab = onp.asarray(dj0._pk_table["Pk"]); Pmine = onp.exp(onp.asarray(T3.lnP(jnp.asarray(th0), kt)))
    Dn = float(dj0.cosmo.Dplus(1.0)); kk = onp.asarray(kt); rng_ = (kk > 0.01) & (kk < 2.0)
    log(f"[gate] (1b) against DiscoDJ's own {len(kk)}-node table AT ITS NODES, k 0.01-2 (D(1) {Dn:.6f}): max |ratio - 1| {onp.abs(Pmine[rng_] / (Ptab[rng_] * Dn ** 2) - 1).max():.2e}: the (1) difference is that table's interpolation if this is ~0")
    from discodj import DiscoDJ
    for om, s8, h in ((0.28, 0.80, 0.70), (0.36, 0.85, 0.62), (0.31, 0.75, 0.75)):
        th = T3.theta_of(om, s8, h)
        P3 = onp.asarray(T3.jit_S(jnp.asarray(th))) ** 2 * M.DX ** 3
        kw = dict(M.cosmo_kwargs(om)); Ob = T3.ob / h ** 2; kw.update(h=h, Omega_b=Ob, Omega_c=om - Ob, sigma8=s8)
        dj = DiscoDJ(dim=3, res=M.RES, boxsize=M.BOX, cosmo=kw, precision="double").with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
        Pd = onp.where(pos, onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(pos, km, 1.0)))), 0.0)
        log(f"[gate] (2) (Om {om}, s8 {s8}, h {h}): theta {onp.round(th, 4)}; S_k^2 vs a direct DiscoDJ build, max |ratio - 1| {onp.abs(P3[pos] / Pd[pos] - 1).max():.2e}; sigma_8 back {float(T3.jit_s8(jnp.asarray(th))):.5f}")
    s = PO.s_true; th0j = jnp.asarray(th0); u0, (gs, gt) = vgt(s, th0j); gt = onp.asarray(gt)
    log(f"[gate] (3) U at the fiducial theta vs the 1-D harness: {float(u0):.4f} / {float(PO.Uo_(s, M.OM_TRUE, PO.data)):.4f}; dU/dtheta {onp.round(gt, 2)}")
    for i, hs in enumerate(((1e-3, 3e-4), (3e-3, 1e-3), (3e-3, 1e-3))):
        for h_ in hs:
            e = onp.zeros(3); e[i] = h_
            fd = (float(Ut(s, th0j + e)) - float(Ut(s, th0j - e))) / (2 * h_)
            log(f"[gate] (3) dU/d{NAMES[i]}, h {h_}: FD {fd:.3f} adjoint {gt[i]:.3f} rel {abs(fd / gt[i] - 1):.1e}")
    log(f"[gate] done ({time.time() - t0:.0f}s)")

if MODE == "run":
    t0 = time.time(); TAG = os.environ["OM_TAG"]; CHAIN = int(os.environ.get("OM_CHAIN", 0))
    OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_{TAG}") / f"chain{CHAIN}"; OUT.mkdir(parents=True, exist_ok=True); M.OUT.mkdir(parents=True, exist_ok=True)   # M.OUT: phase_anneal's state
    PO, T3, Ut, vgt = build(); end_t = float(os.environ.get("OM_END_TIME", 1e18)); nleap = int(os.environ.get("OM_NLEAP", 10)); target = 0.7
    hold, m_refresh, adapt_to = int(os.environ.get("C3_HOLD", 150)), [int(v) for v in os.environ.get("C3_MASS_AT", "25,50,100,150").split(",") if v], int(os.environ.get("C3_ADAPT", 200))
    LOb = onp.array([0.08, 1.5, 0.5]); HIb = onp.array([0.25, 4.5, 0.9]); OMb = (0.1, 0.7)   # the flat prior's box, and Omega_m inside the table
    if T3.camb is not None:                            # 9.59: inside the CAMB table's nodes, never its extrapolation
        LOb[[0, 2]] = T3.camb["W"][0] + 1e-3, T3.camb["H"][0] + 1e-3; HIb[[0, 2]] = T3.camb["W"][-1] - 1e-3, T3.camb["H"][-1] - 1e-3
    inside = lambda t_: bool(onp.all(t_ > LOb) and onp.all(t_ < HIb) and OMb[0] < t_[0] / t_[2] ** 2 < OMb[1])
    SC = onp.array([0.01, 0.1, 0.05] + ([0.3] if PGD else []))                  # scales for the mass's eigenvalue floor
    if PGD:
        LOb = onp.r_[LOb, onp.log(1e-3)]; HIb = onp.r_[HIb, onp.log(1.0)]
    if os.environ.get("C3_UNIT_SC"):                   # 9.61: prior-only test: the unit mass's theta scales, so a trajectory crosses a useful part of the box (the 9.46 test moved 0.0034 in omega_m per trajectory: tau 8000+)
        SC = onp.array([float(v) for v in os.environ["C3_UNIT_SC"].split(",")])
    unit = os.environ.get("C3_UNIT_MASS", "0") == "1"
    km = M.kgrid(); edges = [0, 0.1, 0.2, 0.3, 0.4, 0.6, 1e9]; w_ = onp.full(km.shape[-1], 2.0); w_[0] = 1.0; w_[-1] = 1.0; wH = onp.broadcast_to(w_, km.shape)
    masks = [jnp.asarray(wH * ((km > a) & (km <= b))) for a, b in zip(edges[:-1], edges[1:])]; ndof = [float(m_.sum()) for m_ in masks]

    @jax.jit
    def stein(u_, g_):
        uk, gk = jnp.fft.rfftn(u_), jnp.fft.rfftn(g_)
        return jnp.stack([jnp.sum(m_ * (uk * gk.conj()).real) for m_ in masks]) / M.RES ** 3

    def theta_mass(s_, th_):
        """the dense theta mass: the curvature at fixed u by a central difference of dU/dtheta, eigenvalues floored in scaled coordinates."""
        nt_ = len(th_); H = onp.zeros((nt_, nt_))
        for i in range(nt_):
            d = onp.zeros(nt_); d[i] = 0.05 * SC[i] * (0.1 if i == 0 else 1.0)
            H[i] = (onp.asarray(vgt(s_, jnp.asarray(th_ + d))[1][1]) - onp.asarray(vgt(s_, jnp.asarray(th_ - d))[1][1])) / (2 * d[i])
        H = 0.5 * (H + H.T); Hs = H * SC[None] * SC[:, None]; w, V = onp.linalg.eigh(Hs); w = onp.maximum(w, float(os.environ.get("C3_MASS_FLOOR", 100.0)))
        return (V * w) @ V.T / (SC[None] * SC[:, None]), onp.linalg.eigvalsh(Hs)

    st_path = OUT / "state.npz"; rng_seed = 777 + 100 * CHAIN + sum(map(ord, TAG))
    if st_path.exists():
        z = onp.load(st_path, allow_pickle=True); s = jnp.asarray(z["s"]); th = onp.asarray(z["th"]); Mk = jnp.asarray(z["Mk"]); Mt = onp.asarray(z["Mt"]); eps = float(z["eps"]); hist = json.loads(str(z["hist"])); da = json.loads(str(z["da"]))
        log(f"[c3] resumed at trajectory {len(hist)}: theta {onp.round(th, 4)}, eps {eps:.4f}")
    else:
        hist = []; eps = float(os.environ.get("OM_EPS0", 0.003))
        if os.environ.get("C3_WARM"):
            z = onp.load(os.environ["C3_WARM"], allow_pickle=True); assert str(z["coords"]) == "partial"
            s = jnp.asarray(z["s"]); th = T3.theta_of(float(z["om"])); Mk = jnp.asarray(z["Mk"]); eps = float(z["eps"]); hold = 0
            u0 = float(Ut(s, jnp.asarray(th))); u1 = float(PO.Uo_(s, float(z["om"]), PO.data))
            log(f"[c3] WARM from {os.environ['C3_WARM']}: Omega_m {float(z['om']):.4f} -> theta {onp.round(th, 4)}; U in this map {u0:.3f}, in the 1-D harness {u1:.3f}; eps {eps:.4f}")
        elif os.environ.get("C3_START_TRUE"):          # 9.54 (user, 2026-11-01): start ON the true phases and fiducial theta; a test of whether the truth is a stationary region of the free-phase chain, not a truth-free posterior
            s = PO.s_true; th = T3.theta_of(M.OM_TRUE); Mk = jnp.asarray(1.0 + onp.load(M.FISHER_FILE)); hold = 0
            if PGD:
                th = onp.r_[th, onp.log(float(os.environ.get("C3_PGD_START", M.PGD_ALPHA)))]
            log(f"[c3] START at the TRUE phases: theta {onp.round(th, 4)}, U {float(Ut(s, jnp.asarray(th))):.1f}, sigma_8 {float(T3.jit_s8(jnp.asarray(th))):.4f}  ({time.time() - t0:.0f}s)")
        else:
            om = float(os.environ["OM_START_OM"]); s = PO.wfcr_pcg(om, 4242 + 100 * CHAIN); th = T3.theta_of(om)
            if os.environ.get("OM_ANNEAL"):
                s = M.phase_anneal(PO, s, om)
            Mk = jnp.asarray(1.0 + onp.load(M.FISHER_FILE))
            log(f"[c3] START WF-CR at Omega_m {om:.4f}: theta {onp.round(th, 4)}, U {float(Ut(s, jnp.asarray(th))):.1f} vs U(truth) {float(Ut(PO.s_true, jnp.asarray(T3.theta_of(M.OM_TRUE)))):.1f}  ({time.time() - t0:.0f}s)")
        if int(os.environ.get("C3_HOLD", 150)) >= 10 ** 6:   # 9.70: theta held for EVER (a fixed-theta node), whatever the start branch set (C3_START_TRUE / C3_WARM set hold = 0)
            hold = 10 ** 9
        if os.environ.get("C3_THETA_SHIFT"):           # 9.70: a fixed-theta NODE for the marginal-score instrument (cosmo3_score_analyze.py): theta = the start's theta + the shift, held for ever (C3_HOLD >= 1e6)
            th = th + onp.array([float(v) for v in os.environ["C3_THETA_SHIFT"].split(",")])
            log(f"[c3] theta shifted to the node {onp.round(th, 5)}: Omega_m {th[0] / th[2] ** 2:.5f}, sigma_8 {float(T3.jit_s8(jnp.asarray(th))):.5f}; U there {float(Ut(s, jnp.asarray(th))):.1f}")
        if unit or os.environ.get("C3_UNIT_K"):      # 9.61: C3_UNIT_K: unit phase mass, measured theta mass (the prior-only chain with the production theta geometry)
            Mk = jnp.ones_like(Mk)
        Mt, ev0 = theta_mass(s, th) if not (unit or hold >= 10 ** 6) else (onp.diag((1.0 / SC) ** 2), onp.ones(len(SC)))
        da = dict(mu=float(onp.log(10 * eps)), Hbar=0.0, logeps_bar=float(onp.log(eps)), t=0)
        log(f"[c3] theta mass (scaled eigenvalues {onp.array2string(ev0, precision=1)}); hold {hold}")
    Minv = jax.jit(lambda x, M_: jnp.fft.irfftn(jnp.fft.rfftn(x) / M_, s=M.SHAPE)); Msq = jax.jit(lambda x, M_: jnp.fft.irfftn(jnp.fft.rfftn(x) * jnp.sqrt(M_), s=M.SHAPE))
    if os.environ.get("C3_CLEAR_CACHES"):              # 9.66: drop every compiled executable built during setup (~2 GB of GPU code each) so the gradient's 35 GB of scratch fits a 40 GB A100
        import gc
        jax.clear_caches(); gc.collect(); log(f"[c3] compiled caches cleared before the chain")
    rng = onp.random.default_rng(rng_seed + len(hist)); key = jax.random.PRNGKey(rng_seed + len(hist))
    TMS = float(os.environ.get("C3_TMASS_SCALE", 1.0))  # 9.91 mixing test: theta mass x TMS (< 1: larger theta steps per trajectory); 1 = unchanged
    if TMS != 1.0:
        Mt = Mt * TMS; log(f"[c3] theta mass scaled by {TMS}")
    Ltm = onp.linalg.cholesky(Mt); Mti = onp.linalg.inv(Mt)
    u, (gs, gt) = vgt(s, jnp.asarray(th)); u = float(u); gt = onp.asarray(gt); it = len(hist)

    def save():
        onp.savez(str(st_path) + ".tmp.npz", s=onp.asarray(s), th=th, Mk=onp.asarray(Mk), Mt=Mt, eps=eps, hist=json.dumps(hist), da=json.dumps(da)); os.replace(str(st_path) + ".tmp.npz", st_path)
    while time.time() < end_t:
        held = it < hold
        if it in m_refresh and not unit and hold < 10 ** 6 and it <= max(m_refresh):
            Mt, ev_ = theta_mass(s, th); Mt = Mt * TMS; Ltm = onp.linalg.cholesky(Mt); Mti = onp.linalg.inv(Mt); log(f"[c3] it {it}: theta mass re-measured, scaled eigenvalues {onp.array2string(ev_, precision=1)}")
        key, k1 = jax.random.split(key); pm = Msq(jax.random.normal(k1, M.SHAPE, jnp.float64), Mk); pt = Ltm @ rng.standard_normal(len(th)) if not held else onp.zeros(len(th))
        h0 = u + 0.5 * float(jnp.vdot(pm, Minv(pm, Mk))) + 0.5 * float(pt @ Mti @ pt)
        L = int(rng.integers(max(1, nleap - 2), nleap + 2)); x, tx, q, qt, gx, gxt = s, th.copy(), pm, pt.copy(), gs, gt; ok = True; ux = u
        for _ in range(L):
            q = q - 0.5 * eps * gx
            if not held:
                qt = qt - 0.5 * eps * gxt; tx = tx + eps * (Mti @ qt)
                if not inside(tx):
                    ok = False; break
            x = x + eps * Minv(q, Mk); ux, (gx, gxt) = vgt(x, jnp.asarray(tx)); ux = float(ux); gxt = onp.asarray(gxt)
            q = q - 0.5 * eps * gx
            if not held:
                qt = qt - 0.5 * eps * gxt
        h1 = ux + 0.5 * float(jnp.vdot(q, Minv(q, Mk))) + 0.5 * float(qt @ Mti @ qt) if ok else onp.inf
        dH = h1 - h0; acc = float(onp.exp(min(0.0, -dH))) if onp.isfinite(dH) else 0.0; yes = rng.uniform() < acc
        if yes:
            s, th, u, gs, gt = x, tx, ux, gx, gxt
        if it < adapt_to:                              # dual averaging (Hoffman & Gelman 2014), then frozen at its average
            da["t"] += 1; t_ = da["t"]; da["Hbar"] = (1 - 1 / (t_ + 10)) * da["Hbar"] + (target - acc) / (t_ + 10); le = da["mu"] - onp.sqrt(t_) / 0.05 * da["Hbar"]
            da["logeps_bar"] = t_ ** -0.75 * le + (1 - t_ ** -0.75) * da["logeps_bar"]; eps = float(min(onp.exp(le), float(os.environ.get("OM_EPS_MAX", 0.1))))
        elif it == adapt_to:
            eps = float(min(onp.exp(da["logeps_bar"]), float(os.environ.get("OM_EPS_MAX", 0.1))))
        st_ = onp.asarray(stein(s, gs)) / onp.array(ndof); s8 = float(T3.jit_s8(jnp.asarray(th)))
        hist.append(dict(it=it, th=th.tolist(), Om=th[0] / th[2] ** 2, s8=s8, U=u, dH=float(dH), acc=acc, eps=eps, L=L, held=held, stein=st_.tolist(), gt=gt.tolist()))   # gt (9.70): dU/dtheta at the state, the marginal score's integrand
        log(f"[c3] it {it:4d} {'H' if held else ' '} Om {th[0] / th[2] ** 2:.4f} s8 {s8:.4f} h {th[2]:.4f} | om {th[0]:.4f} lnA {th[1]:.3f}{f" alpha {onp.exp(th[3]):.4f}" if PGD else ""} | U {u:.1f} dH {dH:+.3f} acc {acc:.2f} {'Y' if yes else 'n'} eps {eps:.4f} L {L} | stein {' '.join(f'{v:.2f}' for v in st_)} ({time.time() - t0:.0f}s)")
        it += 1
        if it % int(os.environ.get("C3_SAVE_EVERY", 5)) == 0:
            save()
        if it % int(os.environ.get("C3_SNAP_EVERY", 20)) == 0:
            onp.savez(OUT / f"snap_{it:05d}.npz", s=onp.asarray(s, onp.float32), th=th)
    save(); log("[c3] stopping before the allocation ends")

if MODE == "fixed":
    # 7.56 (2026-11-01): the 3-term cosmology vector at FIXED (true) phases on a small box -- adaptive random-walk Metropolis on
    # theta (one forward per step, no gradients), the proposal from the finite-difference curvature of U at the start and then
    # from the chain's own covariance; flat prior in theta inside the box, Omega_m inside the table. Data: OM_DATA_FILE.
    t0 = time.time(); TAG = os.environ["OM_TAG"]; PO, T3, Ut, vgt = build(); s = PO.s_true
    LOb = onp.array([0.08, 1.5, 0.5]); HIb = onp.array([0.25, 4.5, 0.9]); OMb = (0.1, 0.7)
    inside = lambda t_: bool(onp.all(t_ > LOb) and onp.all(t_ < HIb) and OMb[0] < t_[0] / t_[2] ** 2 < OMb[1])
    th0 = T3.theta_of(M.OM_TRUE); th = th0.copy(); u = float(Ut(s, jnp.asarray(th)))
    derived = lambda t_: (float(t_[0] / t_[2] ** 2), float(T3.jit_s8(jnp.asarray(t_))), float(t_[2]))
    log(f"[fixed] {TAG}: fog kernel {M.FOG_VIR and 'virial' or 'mixture'}; fiducial theta {onp.round(th0, 4)} = Omega_m {derived(th0)[0]:.4f}, "
        f"sigma_8 {derived(th0)[1]:.4f}, h {derived(th0)[2]:.4f}; U(fiducial, true phases) {u:.2f}  ({time.time() - t0:.0f}s)")
    SC = onp.array([0.01, 0.1, 0.05]); H = onp.zeros((3, 3))
    if os.environ.get("C3F_PROP"):                          # a given diagonal proposal (no gradient needed; the chain adapts after 200 steps)
        C = onp.diag(onp.array([float(v) for v in os.environ["C3F_PROP"].split(",")]) ** 2); Cp = (2.38 ** 2 / 3) * C
        log(f"[fixed] proposal from C3F_PROP: sigma omega_m {onp.sqrt(C[0, 0]):.4f}, ln A_s {onp.sqrt(C[1, 1]):.4f}, h {onp.sqrt(C[2, 2]):.4f}")
    else:
        for i in range(3):
            d = onp.zeros(3); d[i] = 0.05 * SC[i] * (0.1 if i == 0 else 1.0)
            H[i] = (onp.asarray(vgt(s, jnp.asarray(th + d))[1][1]) - onp.asarray(vgt(s, jnp.asarray(th - d))[1][1])) / (2 * d[i])
        H = 0.5 * (H + H.T); w, V = onp.linalg.eigh(H * SC[None] * SC[:, None]); w = onp.maximum(w, 1.0)
        C = (SC[:, None] * SC[None]) * ((V / w) @ V.T); Cp = (2.38 ** 2 / 3) * C
        log(f"[fixed] curvature at the fiducial: Laplace sigma Omega_m {onp.sqrt(C[0, 0]) / th0[2] ** 2:.4f} (omega_m {onp.sqrt(C[0, 0]):.4f}), ln A_s {onp.sqrt(C[1, 1]):.4f}, "
            f"h {onp.sqrt(C[2, 2]):.4f}; eigenvalues (scaled) {onp.round(w, 1)}  ({time.time() - t0:.0f}s)")
    N = int(os.environ.get("C3F_N", 1200)); end_t = float(os.environ.get("OM_END_TIME", 1e18)); rng = onp.random.default_rng(4242 + sum(map(ord, TAG)))
    TH, UU, acc = [th.copy()], [u], 0
    out = M.RESDIR / f"cosmo3_fixed_{TAG}.npz"
    for it in range(1, N + 1):
        if time.time() > end_t:
            log(f"[fixed] time limit at step {it}"); break
        prop = th + rng.multivariate_normal(onp.zeros(3), Cp)
        if inside(prop):
            up = float(Ut(s, jnp.asarray(prop)))
            if onp.log(rng.random()) < u - up:
                th, u, acc = prop, up, acc + 1
        TH.append(th.copy()); UU.append(u)
        if it % 50 == 0:
            A = onp.array(TH); D = onp.array([derived(t_) for t_ in A[len(A) // 2:]])
            log(f"[fixed] step {it}: acc {acc / it:.2f}; Omega_m {D[:, 0].mean():.4f} +- {D[:, 0].std():.4f}, sigma_8 {D[:, 1].mean():.4f} +- {D[:, 1].std():.4f}, "
                f"h {D[:, 2].mean():.4f} +- {D[:, 2].std():.4f} (second half); U {u:.2f}  ({time.time() - t0:.0f}s)")
            if it >= 200:
                Cp = (2.38 ** 2 / 3) * onp.cov(A[it // 2:].T) + 1e-12 * onp.eye(3)
            onp.savez(out, th=A, U=onp.array(UU), th0=th0, acc=acc / it, derived=onp.array([derived(t_) for t_ in A]), kernel=("virial" if M.FOG_VIR else "mixture"))
    A = onp.array(TH); D = onp.array([derived(t_) for t_ in A]); Dh = D[len(D) // 2:]
    res = dict(tag=TAG, kernel=("virial" if M.FOG_VIR else "mixture"), n=len(A), acc=acc / max(len(A) - 1, 1), U_fiducial=UU[0], U_min=float(min(UU)),
               fiducial=dict(Omega_m=derived(th0)[0], sigma_8=derived(th0)[1], h=derived(th0)[2]),
               posterior_second_half={k: [float(Dh[:, i].mean()), float(Dh[:, i].std())] for i, k in enumerate(("Omega_m", "sigma_8", "h"))},
               laplace_sigma=dict(omega_m=float(onp.sqrt(C[0, 0])), lnA=float(onp.sqrt(C[1, 1])), h=float(onp.sqrt(C[2, 2]))))
    if os.environ.get("C3F_RESID", "0") == "1" and M.BIAS_MARG:
        # 9.70: the residual's shell power against the noise model, at the fiducial theta and at the posterior mean, with the coefficients at their
        # posterior mean -- a model-error detector per k: P0 / N > 1 where the model fails beyond the assumed stochastic power, P2 / N != 0 where
        # the residual is anisotropic (a wrong FoG shape). N = rho(k) / n_bar (OM_NOISE_SHAPE) or 1 / n_bar. Band edges 2 k_f to k 0.62.
        km = M.kgrid(); kf_ = 2 * onp.pi / M.BOX; k1 = 2 * onp.pi * onp.fft.fftfreq(M.RES, M.DX); kz = 2 * onp.pi * onp.fft.rfftfreq(M.RES, M.DX)
        kc = [onp.broadcast_to(k1[:, None, None], km.shape), onp.broadcast_to(k1[None, :, None], km.shape), onp.broadcast_to(kz[None, None, :], km.shape)][M.LOS]
        mu2 = onp.where(km > 0, kc / onp.where(km > 0, km, 1.0), 0.0) ** 2; L2 = 0.5 * (3 * mu2 - 1); w_ = onp.full(km.shape[-1], 2.0); w_[0] = 1.0; w_[-1] = 1.0; w_ = onp.broadcast_to(w_, km.shape)
        edges = kf_ * onp.arange(2, int(0.62 / kf_) + 2, 2); rho = (lambda k: float(onp.interp(k, M.NOISE_SHAPE["k"], M.NOISE_SHAPE["rho"]))) if M.NOISE_SHAPE is not None else (lambda k: 1.0)
        res["resid_pk"] = {}
        for name, th_ in (("fiducial", th0), ("posterior_mean", A[len(A) // 2:].mean(0))):
            Sv, vf, tb = T3.pack(jnp.asarray(th_)); G = M.GALAXY_CH(s, Sv, vf, tb); x, _cov = M.BIAS_POST(s, Sv, vf, tb, PO.data, PO.Tk); Gf, df = M.SPLIT_FIXED(G, PO.data)
            r = onp.asarray(df) - onp.einsum("i,i...->...", onp.asarray(x), onp.asarray(Gf)); F = onp.fft.rfftn(r); P = (F.real ** 2 + F.imag ** 2) * M.BOX ** 3 / M.RES ** 6
            rows = []
            for a, b in zip(edges[:-1], edges[1:]):
                m_ = (km > a) & (km <= b); ww = w_[m_]; kk = 0.5 * (a + b); p0 = float((ww * P[m_]).sum() / ww.sum()); p2 = float(5 * (ww * P[m_] * L2[m_]).sum() / ww.sum())
                rows.append((kk, p0 * M.N_BAR / rho(kk), p2 * M.N_BAR / rho(kk), int(ww.sum())))
            res["resid_pk"][name] = dict(theta=[float(v) for v in th_], coef_mean=onp.asarray(x).tolist(), k=[r_[0] for r_ in rows], P0_over_N=[r_[1] for r_ in rows], P2_over_N=[r_[2] for r_ in rows], n_modes=[r_[3] for r_ in rows])
            log(f"[fixed] residual / noise at {name} (theta {onp.round(th_, 4)}): k " + " ".join(f"{r_[0]:.3f}" for r_ in rows))
            log(f"[fixed]   P0 / N  " + " ".join(f"{r_[1]:5.2f}" for r_ in rows) + f"   (1 = the assumed stochastic power; > 1 = model error beyond it)")
            log(f"[fixed]   P2 / N  " + " ".join(f"{r_[2]:+5.2f}" for r_ in rows) + f"   (0 = isotropic residual)")
    (M.RESDIR / f"cosmo3_fixed_{TAG}.json").write_text(json.dumps(res, indent=1)); log(f"[fixed] -> {out} and .json  ({time.time() - t0:.0f}s)")
    sys.exit(0)

if MODE == "probe":
    PO, T3, Ut, vgt = build(); t0 = time.time(); res = {}
    Dk = jnp.asarray(1.0 + onp.load(os.environ["OM_FISHER"]))
    Dinv = jax.jit(lambda x: jnp.fft.irfftn(jnp.fft.rfftn(x) / Dk, s=M.SHAPE))
    S3 = jnp.asarray([0.01, 0.02, 0.01]); F = lambda th: jnp.stack([th[0] / th[2] ** 2, jnp.log(T3.sigma8(th)), th[2]])    # theta -> (Omega_m, ln sigma_8, h)
    Jf = jax.jit(jax.jacfwd(F))
    for path in ARGS:
        if path == "truth":
            s, om = PO.s_true, M.OM_TRUE
        else:
            z = onp.load(path, allow_pickle=True); s, om = jnp.asarray(z["s"]), float(z["om"])
        th = jnp.asarray(T3.theta_of(om)); g0 = vgt(s, th)[1][1]
        H = onp.zeros((3, 3)); C = [None] * 3
        for i in range(3):
            d = onp.zeros(3); d[i] = float(S3[i]) * 0.05
            _, (gsp, gtp) = vgt(s, th + d); _, (gsm, gtm) = vgt(s, th - d)
            H[i] = onp.asarray(gtp - gtm) / (2 * d[i]); C[i] = (gsp - gsm) / (2 * d[i])
        H = 0.5 * (H + H.T)
        Cross = onp.array([[float(jnp.vdot(C[i], Dinv(C[j]))) for j in range(3)] for i in range(3)])
        J = onp.asarray(Jf(th)); Ji = onp.linalg.inv(J); Hp = Ji.T @ H @ Ji; Cp = Ji.T @ Cross @ Ji    # in (Omega_m, ln sigma_8, h)
        slice_sig = 1 / onp.sqrt(Hp[0, 0]); w, V = onp.linalg.eigh(Hp)
        rec = dict(state=path, om=om, theta=onp.asarray(th).tolist(), grad=onp.asarray(g0).tolist(), H_theta=H.tolist(), H_phys=Hp.tolist(), cross_phys=Cp.tolist())
        log(f"[probe] {path}: Om {om:.4f}, theta {onp.round(onp.asarray(th), 4)}, dU/dtheta {onp.round(onp.asarray(g0), 1)}")
        log(f"   H in (omega_m, lnA, h):\n{onp.array2string(H, precision=3)}")
        log(f"   H in (Omega_m, ln s8, h):\n{onp.array2string(Hp, precision=3)}")
        log(f"   sigma(Omega_m | u) on the fixed-sigma_8, fixed-h slice {slice_sig:.5f}; fixed h, sigma_8 free {onp.sqrt(onp.linalg.inv(Hp[:2, :2])[0, 0]):.5f}; all 3 free {onp.sqrt(onp.linalg.inv(Hp)[0, 0]) if (w > 0).all() else float('nan'):.5f}")
        log(f"   sigma(ln s8 | u) alone {1 / onp.sqrt(Hp[1, 1]):.5f}; sigma(h | u) alone {1 / onp.sqrt(Hp[2, 2]):.5f}, all free {onp.sqrt(onp.abs(onp.linalg.inv(Hp)[2, 2])):.5f}; H eigenvalues {onp.array2string(w, precision=3)}")
        log(f"   softest direction (Omega_m, ln s8, h) {onp.round(V[:, 0], 3)}, moves Omega_m per sigma by {abs(V[0, 0]) / onp.sqrt(abs(w[0])):.5f}")
        log(f"   coupling to the phases h^T D^-1 h / H, diagonal (Omega_m, ln s8, h) {onp.round(onp.diag(Cp) / onp.diag(Hp), 2)}; Schur H - h D^-1 h eigenvalues {onp.array2string(onp.linalg.eigvalsh(Hp - Cp), precision=3)}")
        res[path] = rec
    (M.RESDIR / "cosmo3_probe.json").write_text(json.dumps(res, indent=1))
    log(f"[probe] done ({time.time() - t0:.0f}s)")
