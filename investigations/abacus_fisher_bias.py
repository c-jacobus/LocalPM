"""Level 1 Fisher-bias test (REALISTIC_HALO_MODEL.md 7.21): how much does each tracer's misspecification shift the
INITIAL CONDITIONS a field-level fit would infer, given the TRUE ICs?

At the true ICs x0 of an Abacus box, with tracer coefficients c fit on the TRAIN boxes (7.5 / 7.20 -- never on the box
under test), the first-order shift of the posterior mode caused by the model residual r = d - m(x0; c) is

    dx = (I + J^T N^-1 J)^-1 J^T N^-1 r        (whitened IC variables w, prior I; Gauss-Newton at x0)

J the Jacobian of the FULL forward (Zel'dovich -> BullFrog PM, the same frozen schedule as the cached 7.5 fields ->
redshift space along z -> tracer deposit), N the production Poisson noise (P_shot with the aliased CIC window), both the
likelihood and the IC update restricted to the MAP band k <= K_BAND = 0.4 (cap = band, LIGHTCONE_MAP_RUNBOOK sec 1.2).
Solved by preconditioned CG; preconditioner 1/(1 + F_k), F_k the shell Fisher MEASURED with a random probe.

Reported per k shell (delta_L units, aggregate first, then ratio): the IC amplitude shift
A_bias = sum Re(dx^ x0^*) / sum |x0^|^2, the same split by |mu| (A_par vs A_perp: FoG pushes along the LOS only),
and A_bias in units of (i) the posterior sigma of that shell amplitude and (ii) the scatter the DATA NOISE alone would
induce in dx (diagonal approximations, stated). The residual contains the data's own shot noise, so (ii) is the
yardstick: a correctly specified model gives |A_bias| ~ sigma_noise.

    python abacus_fisher_bias.py smoke                         (CPU, 64^3: differentiability, dot tests, CG)
    python abacus_fisher_bias.py run PHASE [MODELS] [TARGETS]  (one GPU, one test box -> results/abacus_fisher_bias_ph{P}.json)
    python abacus_fisher_bias.py agg 3001,3003,3005,3009       (-> results/abacus_fisher_bias_agg.{json,png})
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

K_BAND = float(os.environ.get("FB_KBAND", 0.4))
FDT = int(os.environ.get("FB_DT", 32))     # PM precision: float32 with the exact J v (FB_CIC=jnp); the FD J v needed 64
PDT = jnp.float64 if FDT == 64 else jnp.float32
CG_MAX = int(os.environ.get("FB_CG_MAX", 30))
CG_TOL = float(os.environ.get("FB_CG_TOL", 3e-3))
ALL_MODELS = ("HEFT", "HEFT_FoG", "S3")
EDGES = onp.array([0.0126, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
log = lambda *a: print(*a, flush=True)


# ============================================================================== plain-JAX CIC (exact forward mode)
# DISCO-DJ's scatter / gather carry only a custom VJP, so jax.jvp cannot pass through them, and a finite-difference J v
# was not symmetric enough for CG at 256^3 (7.22: most HEFT solves stalled at residual 0.5-1 and diverged). These are
# the SAME CIC (node convention u = x / dx, verified against DISCO-DJ to 3e-15) written with .at[].add and indexing,
# which JAX differentiates in both modes. FB_CIC=discodj restores the old path.
CIC = os.environ.get("FB_CIC", "jnp")


def _cic_corners(pos, res, dx):
    u = pos / dx
    i0 = jnp.floor(u).astype(jnp.int32)
    f = u - i0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                yield ((i0[:, 0] + a) % res, (i0[:, 1] + b) % res, (i0[:, 2] + c) % res), w


def _cic_scatter(pos, weight, res, box, dtype):
    g = jnp.zeros((res,) * 3, dtype)
    for idx, w in _cic_corners(pos, res, box / res):
        g = g.at[idx].add((w * weight).astype(dtype))
    return g


def _cic_gather(field, pos, res, box):
    return sum(w * field[idx] for idx, w in _cic_corners(pos, res, box / res))


# checkpointed: the backward pass recomputes the 8 corners' indices and weights instead of storing them (at 256^3 the
# stored corners of every scatter / gather exhausted an 80 GB device); res, box, dtype are static
cic_scatter = jax.checkpoint(_cic_scatter, static_argnums=(2, 3, 4))
cic_gather = jax.checkpoint(_cic_gather, static_argnums=(2, 3))


# ============================================================================== the differentiable forward
class Forward:
    """m(w) for one tracer: whitened band IC perturbation w (real, res^3) -> sqrt(N^-1)-weighted band galaxy modes
    (real vector: Re, Im stacked), at fixed coefficients. Everything static is resolved here, outside any trace."""

    def __init__(self, cosmo, res, box, a_end, dL0, p_lin, kind, coef, fog=None, s_steps=8):
        from hyppm import hyperbolic
        from hyppm.bullfrog import BullFrogSchedule
        from hyppm.run_no_split_smooth import frozen_schedule_at_s
        from hyppm.inference import heft_common as hc
        from hyppm.inference.heft_rsd_forward import build_q_grid
        from hyppm import driver
        from hyppm.tracer import halo_surrogate as hs
        from hyppm.tracer import hs_collapse_anneal as A
        self.res, self.box, self.dx = res, box, box / res
        self.kind, self.coef = kind, jnp.asarray(coef, jnp.float64)
        self.dL0 = jnp.asarray(dL0, PDT)
        dx = self.dx
        sch = frozen_schedule_at_s(cosmo, box, res, hc.A_INI, a_end, s_steps, cs=1.0, dtype_num=FDT, n_max=s_steps)
        self.sched = BullFrogSchedule(alpha=sch["alphas"], beta=sch["betas"], ddrift1=sch["ddrift1s"],
                                      ddrift2=sch["ddrift2s"], m_n=sch["m_n"], deta_n=sch["deta_n"], all_a=(), all_D=())
        self.tau = float(hyperbolic.critical_damping(1.0, 2 * 2 * onp.pi / box))
        self.q = jnp.asarray(build_q_grid(res, box).reshape(-1, 3), PDT)
        # Zel'dovich initial state is LINEAR in psi1 (grad_inv_mu2 = 0): x0 = q + c_x psi1, pi0 = c_p psi1
        one = jnp.ones((1, 3), jnp.float64)
        x1, p1 = driver.initial_state(cosmo, jnp.zeros((1, 3)), one, 0.0, hc.A_INI)
        self.cx, self.cp = float(onp.asarray(x1)[0, 0]), float(onp.asarray(p1)[0, 0])
        self.vfac = float(a_end * cosmo.Dplusda(a_end))                 # x^s - x = a D'(a) pi  (rsd_shift_from_pi)
        self.Dz = float(cosmo.Dplus(a_end) / cosmo.Dplus(1.0))
        # Fourier geometry, band, prior filter S = sqrt(P_L / dx^3) (w white unit-variance per cell -> delta_L)
        k1 = 2 * onp.pi * onp.fft.fftfreq(res, dx)
        kz = 2 * onp.pi * onp.fft.rfftfreq(res, dx)
        kx, ky, kzz = k1[:, None, None], k1[None, :, None], kz[None, None, :]
        kmag = onp.sqrt(kx ** 2 + ky ** 2 + kzz ** 2)
        self.kmag, self.kpar = kmag, onp.broadcast_to(onp.abs(kzz), kmag.shape)
        self.band = (kmag > 0) & (kmag <= K_BAND)
        self.S = jnp.asarray(onp.where(self.band, onp.sqrt(onp.maximum(p_lin, 0) / dx ** 3), 0.0), jnp.float32)
        wH = onp.full(res // 2 + 1, 2.0)
        wH[0] = 1.0
        if res % 2 == 0:
            wH[-1] = 1.0
        self.wH = onp.broadcast_to(wH[None, None, :], kmag.shape)
        self.kzf = jnp.asarray(onp.broadcast_to(kzz, kmag.shape))
        self.idx = onp.nonzero(self.band)
        if kind.startswith("HEFT"):
            self.lam = 0.5 * onp.pi / dx
            self.fog = fog
        else:
            Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
            self.cfg = (Bb, tau_l, bvec)
            self.lad = hs.build_ladder(dx, res)
            self.efac = float(fog["efac"])
            self.sadd = {l: float(sig_los[l] / gamma) for l in A.LEVELS}
            self.levels = A.LEVELS
            lv = onp.asarray(self.levels, float)
            nodes = onp.linspace(lv[0], lv[-1], 3)
            self.B = onp.maximum(0.0, 1.0 - onp.abs(lv[None, :] - nodes[:, None]) / (nodes[1] - nodes[0]))   # (3, 10)
        self.noise_w = None                                            # sqrt(W) per band mode, set by set_noise
        # EAGER by default: jitting the whole 256^3 forward captures ~9.5 GB of constants (the scatter's precomputed
        # particle index lists, per call site) into the program -> ~60 GB host RSS per process; eager dispatch does not
        self._m = jax.jit(self._model) if os.environ.get("FB_JIT", "0") == "1" else self._model

    # ---- pieces
    def BS(self, w):
        return jnp.fft.irfftn(jnp.fft.rfftn(w) * self.S, s=w.shape)

    def dynamics(self, dL):
        from hyppm import driver, kernelsplit
        from hyppm.bullfrog import run_steps
        from hyppm.ic.local_2lpt import fft_2lpt_psi1
        from discodj.core.scatter_and_gather import scatter
        res, box, dx, tau = self.res, self.box, self.dx, self.tau
        n = self.q.shape[0]
        psi1 = fft_2lpt_psi1(dL, box).reshape(-1, 3).astype(PDT)
        x, pi = self.q + self.cx * psi1, self.cp * psi1
        if CIC == "jnp":
            sc = lambda pos: cic_scatter(pos, 1.0, res, box, PDT)
        else:
            sc = lambda pos: scatter(jnp.zeros((res,) * 3, PDT), pos, n, res, box, dtype_num=FDT, worder=2)
        phi = driver.fft_poisson_solve(sc(x), box).astype(PDT)

        def body(c, carry):           # == run_no_split_jitted._build_jitted_loop's step, through the sanctioned loop
            x, pi, phi, phi_prev = carry
            x_mid = x + c.ddrift1 * pi
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, sc(x_mid), dx, c.deta, 1.0, tau, c.m)
            if CIC == "jnp":    # == kernelsplit.short_range_acceleration: -grad phi (local central differences), CIC-gathered
                A_mid = jnp.stack([cic_gather(-kernelsplit.gradient(phi, dx, axis=ax), x_mid, res, box) for ax in range(3)], -1)
            else:
                A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, box, res, dtype_num=FDT, worder=2)
            pi1 = c.alpha * pi + c.beta * A_mid
            return x_mid + c.ddrift2 * pi1, pi1, phi, phi_prev
        x, pi, _, _ = run_steps(self.sched, (x, pi, phi, phi), body, mode="loop")
        x = jnp.mod(x, box)
        s = x.at[:, 2].set(jnp.mod(x[:, 2] + self.vfac * pi[:, 2], box))
        return s

    def dep(self, s, w):
        from hyppm.paint import deposit_plain
        if CIC == "jnp":
            return cic_scatter(s.astype(PDT), w.reshape(-1).astype(PDT), self.res, self.box, PDT)
        return deposit_plain(s.astype(jnp.float64), w.reshape(-1, 1).astype(jnp.float64), self.res, self.box, worder=2)

    def fields_k(self, dL):
        """the model galaxy field's rfft / res^3 at coefficients `coef` (all modes)."""
        s = self.dynamics(dL)
        dLz = dL.astype(jnp.float64) * self.Dz
        N3 = self.res ** 3
        if self.kind.startswith("HEFT"):
            from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
            ops = build_operators_jax(dLz, self.box, self.lam)
            g = sum(self.coef[i] * self.dep(s, ops[nm]) for i, nm in enumerate(OPERATOR_NAMES))
            gk = jnp.fft.rfftn(g) / N3
            if self.kind == "HEFT_FoG":
                fs, sg = self.fog["f_s"], self.fog["sigma"]
                gk = gk * ((1 - fs) + fs * jnp.exp(-0.5 * (self.kzf * sg) ** 2))
            return gk
        from hyppm.tracer import halo_surrogate as hs
        Bb, tau_l, bvec = self.cfg
        tot = hs.survival_totals(dLz, self.lad, Bb, tau_l)
        c = self.coef
        gk = c[6] * jnp.fft.rfftn(self.dep(s, jnp.ones(s.shape[0]))) / N3          # O_1 (redshift-space matter)
        il = {l: i for i, l in enumerate(self.levels)}
        for L, p_l, d_l in hs.first_crossing_iter(dLz, self.lad, Bb, tau_l, tot):
            if L.index not in il:
                continue
            w = p_l * hs.peak_weight(d_l, self.lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
            if L.n_dec:
                w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
            w = w.reshape(-1) * bvec[f"C{L.index}"]
            j = il[L.index]
            a_c = sum(c[h] * self.B[h, j] for h in range(3))
            a_s = sum(c[3 + h] * self.B[h, j] for h in range(3))
            fk = jnp.fft.rfftn(self.dep(s, w)) / N3
            gk = gk + fk * (a_c + a_s * jnp.exp(-0.5 * (self.kzf * self.sadd[L.index] * self.efac) ** 2))
        return gk

    def band_vec(self, gk):
        v = gk[self.idx]
        return jnp.concatenate([v.real, v.imag]) * self.noise_w

    def _model(self, w):
        return self.band_vec(self.fields_k(self.dL0 + self.BS(w).astype(PDT)))

    def set_noise(self, n_gal):
        dx = self.dx
        s2 = lambda k: onp.sin(0.5 * k * dx) ** 2
        k1 = 2 * onp.pi * onp.fft.fftfreq(self.res, dx)
        kz = 2 * onp.pi * onp.fft.rfftfreq(self.res, dx)
        cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
        ctsc = cic(k1)[:, None, None] * cic(k1)[None, :, None] * cic(kz)[None, None, :]
        Ps = ctsc[self.idx] / n_gal                       # per-mode noise power in rfft/N^3 units
        W = self.wH[self.idx] / Ps                        # -lnL = 1/2 sum_band wH |r|^2 / Ps  (Re and Im each)
        self.Ps_band = Ps
        self.noise_w = jnp.asarray(onp.sqrt(onp.concatenate([W, W])))


# ============================================================================== Gauss-Newton CG
def linear_maps(fw, w0):
    """(m(w0), vjp, jvp). J^T u is the exact VJP. J v is a CENTRAL FINITE DIFFERENCE of the forward along v, scaled to a
    1% (of the prior's per-cell amplitude) perturbation: the scatter has only a custom VJP (no forward-mode rule), and
    reverse-over-reverse runs out of memory at 256^3 on a 40 GB device. Smoke test (64^3): FD vs the exact JVP
    3.7e-3 (HEFT) / 4.5e-3 (S3) relative -- the float32 PM's own limit, well inside the CG tolerance."""
    y0, vjp_fn = jax.vjp(fw._m, w0)
    mode = os.environ.get("FB_JVP", "fwd" if CIC == "jnp" else "fd")
    if mode == "fwd":                    # exact forward mode (plain-JAX CIC)
        return y0, vjp_fn, (lambda v: jax.jvp(fw._m, (w0,), (v.astype(w0.dtype),))[1])
    if mode == "exact":
        _, tr = jax.vjp(lambda u: vjp_fn(u)[0], jnp.zeros(y0.shape, y0.dtype))
        return y0, vjp_fn, (lambda v: tr(v)[0])
    eps = float(os.environ.get("FB_FD_EPS", 1e-2))

    def jvp_fn(v):
        sc = float(jnp.sqrt(jnp.mean(v.astype(jnp.float64) ** 2)))
        if sc == 0.0:
            return jnp.zeros_like(y0)
        u = v * (eps / sc)
        return (fw._m(w0 + u) - fw._m(w0 - u)) * (sc / (2 * eps))
    return y0, vjp_fn, jvp_fn


def dot(a, b):
    return float(jnp.vdot(a.astype(jnp.float64).ravel(), b.astype(jnp.float64).ravel()))


def solve(fw, rvec, w0, label, probe_seed=0, x0k=None):
    t0 = time.time()
    y0, vjp_fn, jvp_fn = linear_maps(fw, w0)
    rvec = jnp.asarray(rvec, y0.dtype)
    vjp_j = lambda u: vjp_fn(u)[0]          # not jitted: a jit would capture the VJP residuals as constants
    GN = lambda v: vjp_j(jvp_fn(v))
    b = vjp_j(rvec)
    log(f"  [{label}] forward+VJP ready, |J^T N^-1 r| {onp.sqrt(dot(b, b)):.4e}  ({time.time() - t0:.0f}s)")
    # ---- measured shell Fisher from one random probe -> preconditioner 1/(1 + F_k)
    z = jax.random.normal(jax.random.PRNGKey(probe_seed), w0.shape, jnp.float32)
    gz = GN(z)
    zk, gk = onp.asarray(jnp.fft.rfftn(z)), onp.asarray(jnp.fft.rfftn(gz))
    kf = 2 * onp.pi / fw.box
    ib = onp.floor(fw.kmag / kf + 0.5).astype(int)
    nb = int(ib.max()) + 1
    num = onp.bincount(ib.ravel(), (fw.wH * (gk * zk.conj()).real).ravel(), nb)
    den = onp.bincount(ib.ravel(), (fw.wH * abs(zk) ** 2).ravel(), nb)
    F_sh = onp.where(den > 0, num / onp.maximum(den, 1e-300), 0.0)
    F = onp.where(fw.band, onp.maximum(F_sh[ib], 0.0), 0.0)
    log(f"  [{label}] measured shell Fisher F_k at k = 0.05/0.1/0.2/0.3/0.4: " + " ".join(
        f"{F_sh[int(round(k / kf))]:.2f}" for k in (0.05, 0.1, 0.2, 0.3, 0.4)) + f"  ({time.time() - t0:.0f}s)")
    pre = jnp.asarray(1.0 / (1.0 + F), jnp.float32)
    Minv = lambda v: jnp.fft.irfftn(jnp.fft.rfftn(v) * pre, s=v.shape)
    H = lambda v: v + GN(v)
    # ---- PCG
    x = jnp.zeros_like(w0)
    r = b
    zz = Minv(r)
    p = zz
    rz = dot(r, zz)
    bn = onp.sqrt(dot(b, b))
    hist, hist_A = [], []
    best = (onp.inf, x)
    for it in range(CG_MAX):
        Hp = H(p)
        al = rz / dot(p, Hp)
        x = x + al * p
        r = r - al * Hp
        rel = onp.sqrt(dot(r, r)) / bn
        hist.append(float(rel))
        if rel < best[0]:
            best = (rel, x)
        msg = ""
        if x0k is not None and (it + 1) % 5 == 0:
            a = shell_stats(fw, x, F, x0k)["all"]
            hist_A.append([r["A_bias"] for r in a])
            msg = "  A_bias " + " ".join(f"{r['A_bias']:+.4f}" for r in a)
        log(f"  [{label}] CG {it + 1:2d} rel residual {rel:.3e}{msg}  ({time.time() - t0:.0f}s)")
        if rel < CG_TOL:
            break
        zz = Minv(r)
        rz_new = dot(r, zz)
        p = zz + (rz_new / rz) * p
        rz = rz_new
    solve.hist_A = hist_A
    if best[0] < hist[-1]:
        log(f"  [{label}] returning the BEST iterate (rel {best[0]:.3e}), not the last ({hist[-1]:.3e})")
        x = best[1]
    return x, F, hist


def shell_stats(fw, dx_w, F, x0k):
    """A_bias per shell (delta_L units) + its noise-only and posterior sigmas (diagonal approximations)."""
    D = onp.asarray(jnp.fft.rfftn(fw.BS(dx_w)))
    N3 = fw.res ** 3
    S2 = onp.asarray(fw.S, onp.float64) ** 2
    var_noise = S2 * N3 * F / (1 + F) ** 2              # E|D_k|^2 from the data noise alone
    var_post = S2 * N3 / (1 + F)                        # posterior variance of delta_L^_k
    mu = fw.kpar / onp.maximum(fw.kmag, 1e-12)
    out = {}
    for nm, m in (("all", onp.ones_like(mu, bool)), ("mu_lt_0p5", mu < 0.5), ("mu_ge_0p5", mu >= 0.5)):
        rows = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            s = fw.band & m & (fw.kmag > lo) & (fw.kmag <= hi)
            w = fw.wH[s]
            P0 = (w * abs(x0k[s]) ** 2).sum()
            num = (w * (D[s] * x0k[s].conj()).real).sum()
            sn = onp.sqrt((w ** 2 * 0.5 * abs(x0k[s]) ** 2 * var_noise[s]).sum())
            sp = onp.sqrt((w ** 2 * 0.5 * abs(x0k[s]) ** 2 * var_post[s]).sum())
            rows.append(dict(A_bias=float(num / P0), sigma_noise=float(sn / P0), sigma_post=float(sp / P0),
                             rms_shift=float(onp.sqrt((w * abs(D[s]) ** 2).sum() / P0)), n_modes=int(s.sum()),
                             F_mean=float(F[s].mean())))
        s = fw.band & m
        w = fw.wH[s]
        P0 = (w * abs(x0k[s]) ** 2).sum()
        rows.append(dict(A_bias=float((w * (D[s] * x0k[s].conj()).real).sum() / P0),
                         sigma_noise=float(onp.sqrt((w ** 2 * 0.5 * abs(x0k[s]) ** 2 * var_noise[s]).sum()) / P0),
                         sigma_post=float(onp.sqrt((w ** 2 * 0.5 * abs(x0k[s]) ** 2 * var_post[s]).sum()) / P0),
                         rms_shift=float(onp.sqrt((w * abs(D[s]) ** 2).sum() / P0)), n_modes=int(s.sum()),
                         F_mean=float(F[s].mean()), band="0-0.4"))
        out[nm] = rows
    return out


# ============================================================================== run on one Abacus test box
def setup_box(ph):
    import abacus_tracer_validation as AV
    from discodj import DiscoDJ
    from hyppm import calibration
    dj = DiscoDJ(dim=3, res=AV.RES, boxsize=AV.BOX, cosmo=AV.COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    cosmo = dj.cosmo
    dL = AV.load_ic(ph) * float(cosmo.Dplus(1.0)) / float(cosmo.Dplus(1.0 / 100.0))
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    p_t = onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(kmag > 0, kmag, 1.0))))
    p_t = onp.where(kmag > 0, p_t, 0.0)
    s8, s8e = float(calibration.sigma_R(dL, AV.BOX, 8.0)), float(calibration.expected_sigma_R(p_t, AV.BOX, 8.0))
    log(f"[fb ph{ph}] ABSOLUTE: sigma_8(delta_L) {s8:.4f} vs band-limited {s8e:.4f} (ratio {s8 / s8e:.3f})")
    assert 0.85 < s8 / s8e < 1.15, "IC amplitude miscalibrated"
    return cosmo, dL, p_t


def run(ph, models, targets):
    import abacus_tracer_validation as AV
    t0 = time.time()
    rec_fog = json.loads((AV.RES_DIR / f"abacus_fog_forward_ph{ph}.json").read_text())
    cosmo, dL, p_t = setup_box(ph)
    z = onp.load(AV.OUT / f"ph{ph}.npz")
    efac = AV.E_Z ** (0.3361 - 1.0) / AV.A_END
    out_path = AV.RES_DIR / f"abacus_fisher_bias_ph{ph}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else dict(phase=ph, K_BAND=K_BAND, edges=EDGES.tolist(), runs={})
    x0k = onp.fft.rfftn(dL)
    checked = False
    for tk in targets:
        T = z["T_" + tk].astype(onp.float64)
        n_gal = float(T.sum())
        dk = onp.fft.rfftn(T / T.mean() - 1.0) / AV.RES ** 3
        info = rec_fog["targets"][tk]
        for mn in models:
            key = f"{tk}/{mn}"
            if key in res["runs"]:
                log(f"[fb ph{ph}] {key} already done, skipping")
                continue
            coef = dict(HEFT=info["coef"]["HEFT"], HEFT_FoG=info["coef"]["HEFT_FoG"], S3=info["coef"]["S3"])[mn]
            fog = dict(f_s=info["fog"]["f_s"], sigma=info["fog"]["sigma"], efac=efac)
            fw = Forward(cosmo, AV.RES, AV.BOX, AV.A_END, dL, p_t, mn, coef, fog=fog)
            fw.set_noise(n_gal)
            w0 = jnp.zeros((AV.RES,) * 3, jnp.float32)
            y0 = fw._m(w0)
            dvec = fw.band_vec(jnp.asarray(dk))
            rvec = dvec - y0
            if not checked:
                # the differentiable forward must reproduce the CACHED fields the coefficients were fit on
                gk = onp.asarray(fw.fields_k(fw.dL0))[fw.band]
                cache = {"HEFT": lambda: sum(c * onp.fft.rfftn(z["H_" + n].astype(onp.float64)) for c, n in
                                             zip(coef, ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")))}.get(mn)
                if cache is not None:
                    ck = cache()[fw.band] / AV.RES ** 3
                    rel = onp.sqrt((abs(gk - ck) ** 2).sum() / (abs(ck) ** 2).sum())
                    log(f"[fb ph{ph}] forward vs cached 7.5 fields (HEFT, band): relative difference {rel:.2e}")
                    assert rel < 2e-2, "differentiable forward does not reproduce the cached fields"
                    checked = True
            chi2_r = float(dot(rvec, rvec))
            log(f"[fb ph{ph}] {key}: chi^2(residual) / band modes {chi2_r / (2 * fw.band.sum() * 1.0):.3f} "
                f"({time.time() - t0:.0f}s)")
            dxw, F, hist = solve(fw, rvec, w0, key, x0k=x0k)
            st = shell_stats(fw, dxw, F, x0k)
            res["runs"][key] = dict(stats=st, cg=hist, A_bias_vs_iter=solve.hist_A, chi2_resid_per_mode=chi2_r / (2 * fw.band.sum()), coef=coef,
                                    fog=fog if mn != "HEFT" else None)
            a = st["all"]
            log(f"[fb ph{ph}] {key}: A_bias per shell " + " ".join(f"{r['A_bias']:+.4f}" for r in a[:-1])
                + f" | band {a[-1]['A_bias']:+.4f}\n" + " " * 20 + "/ sigma_noise " +
                " ".join(f"{r['A_bias'] / r['sigma_noise']:+.1f}" for r in a[:-1]) + f" | band {a[-1]['A_bias'] / a[-1]['sigma_noise']:+.1f}"
                + "\n" + " " * 20 + "A_par - A_perp (band) " +
                f"{st['mu_ge_0p5'][-1]['A_bias'] - st['mu_lt_0p5'][-1]['A_bias']:+.4f}  ({time.time() - t0:.0f}s)")
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=1))
            os.replace(tmp, out_path)
            del fw, dxw
            jax.clear_caches()
    log(f"[fb ph{ph}] done ({time.time() - t0:.0f}s)")


# ============================================================================== smoke test (CPU, small)
def smoke():
    import abacus_tracer_validation as AV
    from discodj import DiscoDJ
    res, box = 64, 125.0
    dj = DiscoDJ(dim=3, res=res, boxsize=box, cosmo=AV.COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    cosmo = dj.cosmo
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, box / res)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, box / res)
    kmag = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    p_t = onp.where(kmag > 0, onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(kmag > 0, kmag, 1.0)))), 0.0)
    rng = onp.random.default_rng(1)
    wn = onp.fft.rfftn(rng.standard_normal((res,) * 3))
    dL = onp.fft.irfftn(wn * onp.sqrt(p_t / (box / res) ** 3), s=(res,) * 3)
    rec = json.loads((AV.RES_DIR / "abacus_fog_forward_ph3001.json").read_text())["targets"]["sat"]
    efac = AV.E_Z ** (0.3361 - 1.0) / AV.A_END
    for mn in ALL_MODELS:
        t0 = time.time()
        coef = dict(HEFT=rec["coef"]["HEFT"], HEFT_FoG=rec["coef"]["HEFT_FoG"], S3=rec["coef"]["S3"])[mn]
        fw = Forward(cosmo, res, box, AV.A_END, dL, p_t, mn, coef,
                     fog=dict(f_s=rec["fog"]["f_s"], sigma=rec["fog"]["sigma"], efac=efac))
        fw.set_noise(3e-4 * box ** 3)
        w0 = jnp.zeros((res,) * 3, jnp.float32)
        global CIC
        _c = CIC
        CIC = "discodj"; y_dj = fw._model(w0)
        CIC = "jnp"; y_jn = fw._model(w0)
        CIC = _c
        log(f"[smoke] {mn}: forward, plain-JAX CIC vs DISCO-DJ scatter/gather rel {onp.sqrt(dot(y_jn - y_dj, y_jn - y_dj) / dot(y_dj, y_dj)):.2e}")
        y0, vjp_fn, jvp_fn = linear_maps(fw, w0)
        _jv = os.environ.get("FB_JVP")
        os.environ["FB_JVP"] = "fd"
        _, _, jvp_ex = linear_maps(fw, w0)            # here: the FD J v, as a cross-check of the exact one
        if _jv is None:
            del os.environ["FB_JVP"]
        else:
            os.environ["FB_JVP"] = _jv
        u0 = jax.random.normal(jax.random.PRNGKey(3), w0.shape, jnp.float32)
        a_ex, a_fd = jvp_ex(u0), jvp_fn(u0)
        log(f"[smoke] {mn}: J v (mode {os.environ.get('FB_JVP', 'fwd' if CIC == 'jnp' else 'fd')}) vs FD (eps {os.environ.get('FB_FD_EPS', 1e-2)}) rel {onp.sqrt(dot(a_fd - a_ex, a_fd - a_ex) / dot(a_ex, a_ex)):.2e} (FB_DT {FDT})")
        u = jax.random.normal(jax.random.PRNGKey(3), w0.shape, jnp.float32)
        v = jax.random.normal(jax.random.PRNGKey(4), y0.shape, y0.dtype)
        Ju = jvp_fn(u)
        JTv = vjp_fn(v)[0]
        a, b = dot(Ju, v), dot(u, JTv)
        log(f"[smoke] {mn}: dot test <Ju,v> {a:.6e} <u,J^T v> {b:.6e} rel {abs(a - b) / abs(a):.2e}")
        eps = 1e-2
        fd = (fw._m(eps * u) - fw._m(-eps * u)) / (2 * eps)
        log(f"[smoke] {mn}: JVP vs central FD rel {onp.sqrt(dot(fd - Ju, fd - Ju) / dot(Ju, Ju)):.2e}")
        rvec = jax.random.normal(jax.random.PRNGKey(5), y0.shape, jnp.float32)
        global CG_MAX
        CG_MAX = int(os.environ.get("FB_CG_MAX", 8))
        dxw, F, hist = solve(fw, rvec, w0, f"smoke {mn}")
        log(f"[smoke] {mn}: CG history {' '.join(f'{h:.1e}' for h in hist)}  ({time.time() - t0:.0f}s)")
        x0k = onp.fft.rfftn(dL)
        st = shell_stats(fw, dxw, F, x0k)
        log(f"[smoke] {mn}: band A_bias {st['all'][-1]['A_bias']:+.4f} sigma_noise {st['all'][-1]['sigma_noise']:.4f}")


# ============================================================================== aggregate
def agg(phases):
    import abacus_tracer_validation as AV
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = {ph: json.loads((AV.RES_DIR / f"abacus_fisher_bias_ph{ph}.json").read_text()) for ph in phases}
    kc = 0.5 * (EDGES[:-1] + EDGES[1:])
    cols = {"HEFT": "#2a78d6", "HEFT_FoG": "#eda100", "S3": "#1baf7a"}
    lbl = {"HEFT": "HEFT", "HEFT_FoG": "HEFT + FoG kernel", "S3": "collapse S3"}
    out = dict(phases=phases, edges=EDGES.tolist(), rows={})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for c, tk in enumerate(("bgs", "sat")):
        for mn in ALL_MODELS:
            key = f"{tk}/{mn}"
            have = [ph for ph in phases if key in recs[ph]["runs"]]
            if not have:
                continue
            A = onp.array([[r["A_bias"] for r in recs[ph]["runs"][key]["stats"]["all"]] for ph in have])
            sn = onp.array([[r["sigma_noise"] for r in recs[ph]["runs"][key]["stats"]["all"]] for ph in have])
            sp = onp.array([[r["sigma_post"] for r in recs[ph]["runs"][key]["stats"]["all"]] for ph in have])
            Apar = onp.array([recs[ph]["runs"][key]["stats"]["mu_ge_0p5"][-1]["A_bias"] for ph in have])
            Aper = onp.array([recs[ph]["runs"][key]["stats"]["mu_lt_0p5"][-1]["A_bias"] for ph in have])
            m = A.mean(0)
            e = A.std(0, ddof=1) / onp.sqrt(len(have)) if len(have) > 1 else onp.zeros_like(m)
            out["rows"][key] = dict(boxes=have, A_bias_mean=m.tolist(), A_bias_sem=e.tolist(),
                                    sigma_noise_mean=sn.mean(0).tolist(), sigma_post_mean=sp.mean(0).tolist(),
                                    A_par_minus_perp=(Apar - Aper).tolist())
            ax[0, c].errorbar(kc, m[:-1], e[:-1], fmt="-o", ms=4, lw=2, color=cols[mn], capsize=2, label=lbl[mn])
            ax[1, c].plot(kc, m[:-1] / sp.mean(0)[:-1], "-o", ms=4, lw=2, color=cols[mn])
            log(f"[agg] {key:14s} A_bias " + " ".join(f"{v:+.4f}" for v in m[:-1]) + f" | band {m[-1]:+.4f} +- {e[-1]:.4f}"
                + f"; band / sigma_post {m[-1] / sp.mean(0)[-1]:+.1f}; A_par - A_perp {(Apar - Aper).mean():+.4f}")
        sn_ref = onp.mean([[r["sigma_noise"] for r in recs[ph]["runs"][f"{tk}/HEFT"]["stats"]["all"]] for ph in phases
                           if f"{tk}/HEFT" in recs[ph]["runs"]], axis=0) if any(f"{tk}/HEFT" in recs[ph]["runs"] for ph in phases) else None
        if sn_ref is not None:
            ax[0, c].fill_between(kc, -sn_ref[:-1] / onp.sqrt(len(phases)), sn_ref[:-1] / onp.sqrt(len(phases)), color="0.85",
                                  label="data-noise scatter / sqrt(N boxes)")
        ax[0, c].axhline(0, color="0.5", lw=1)
        ax[1, c].axhline(0, color="0.5", lw=1)
        ax[0, c].set(title=f"{tk}: IC amplitude shift a fit would make at the true ICs", ylabel=r"$A_{\rm bias}(k)$")
        ax[1, c].set(xlabel="k [h/Mpc]", ylabel=r"$A_{\rm bias}$ / posterior $\sigma_A$ (per box)")
        ax[0, c].legend(frameon=False, fontsize=8)
        for a in ax[:, c]:
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Level 1 Fisher bias on AbacusSummit test boxes (true ICs; Gauss-Newton at the truth, band k <= 0.4, "
                 "Poisson noise): dx = (I + J^T N^-1 J)^-1 J^T N^-1 r", fontsize=10)
    fig.tight_layout()
    fig.savefig(AV.RES_DIR / "abacus_fisher_bias_agg.png", dpi=140)
    (AV.RES_DIR / "abacus_fisher_bias_agg.json").write_text(json.dumps(out, indent=1))
    log(f"[agg] -> {AV.RES_DIR / 'abacus_fisher_bias_agg.png'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        smoke()
    elif cmd == "run":
        run(sys.argv[2], (sys.argv[3].split(",") if len(sys.argv) > 3 else ALL_MODELS),
            (sys.argv[4].split(",") if len(sys.argv) > 4 else ("bgs", "sat")))
    elif cmd == "agg":
        agg(sys.argv[2].split(","))
