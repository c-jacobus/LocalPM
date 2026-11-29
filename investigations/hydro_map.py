"""Field-level MAP of the initial phases from a HYDRO simulation's z = 0 gas density, cosmology and sub-grid parameters FIXED
(FLUID_RESULTS sec 18). The method is LIGHTCONE_MAP_RUNBOOK.md section 1 -- every element, as in lightcone_map_sharded.py -- on the
periodic CAMELS box with the differentiable hydro forward (hyppm/fluid/subgrid_model.py):

  * tblur band (1.1): the likelihood sees the data through smoothstep_taper(K, k_max, 6.0); k_max walked from k_cap / 8 to k_cap in
    N_STOPS stops over the first RAMP (0.6) of the iterations, then held;
  * Wiener constrained-realisation start (1.1, 1.6): x_WF + sqrt(g) xi, the WF from the model's MEASURED linear response (calibration
    draws), never the WF mean or a prior draw;
  * draw-centred prior 0.5 |x - xi|^2 (1.5) with pCN steps of the centre at every stop, rho = 0.9, the iterate kicked by
    g_k = 1 / (1 + F_k) (1.6; the periodic box is fully observed: the "inside the footprint" kick applies to every mode);
  * preconditioner 1 + F_k taper(k) from a MEASURED one-sided finite-difference shell Fisher at the start, refreshed at 30% / 60%
    with the robustness rules (1.3): non-positive shells below the last positive one dropped + interpolated, above it kept at ~0;
  * L-BFGS two-loop, Armijo from lr0 = 1, history carried across stops, reset after a refresh;
  * health checks every stop (1.4): realisation r(k), A(k) against the TRUE ICs (known for CAMELS) in narrow shells, IC excess
    kurtosis (peak-planting detector, must stay ~0), and the data-space r(k);
  * chunked running (1.8): state every iteration, resumes by itself, stops before SLURM_JOB_END_TIME.
Absolute checks at startup (CLAUDE.md READ FIRST): sigma_8 / band amplitude of the true linear field and of the start realisation
against the CAMELS input spectrum.

Data / likelihood: d = 1 + delta_gas of the target (CIC of the code's gas, Fourier-truncated to the model mesh) or, for the CONTROL, our
own forward at the true ICs plus Gaussian noise of the SAME N_k. Fourier-diagonal Gaussian: 0.5 sum_k W_k |m_k - d_k|^2 / N_k, N_k the
inter-code disagreement (mean over code pairs of P(d_a - d_b) / 2, floored at 1% of P_d) -- a hydro model-error scale that does not
use our model at the true ICs.

usage: python hydro_map.py TARGET TAG     TARGET in {TNG, SIMBA, Astrid, control_TNG}; sub-grid theta = results/gate_camels_fit.json
       [<code>_s96].  Env: HM_N (256), HM_STEPS (96), HM_ITERS (200), HM_STOPS (25), HM_KCAP (1.5), HM_MHIST (6), HM_RUNDIR.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import camels_fit_subgrid as cf  # noqa: E402
import camels_tng_bench as cb  # noqa: E402
from hyppm.fluid import subgrid_model as sm  # noqa: E402
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper  # noqa: E402

TAPER_W = 6.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ differentiable 2LPT (port of hyppm/fluid/ics.lpt2 to jnp)

def kvecs(n, dx):
    kx = 2 * onp.pi * onp.fft.fftfreq(n, d=dx)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=dx)
    return kx[:, None, None], kx[None, :, None], kz[None, None, :]


def lpt2_jnp(delta, dx):
    n = delta.shape[0]
    ks = kvecs(n, dx)
    k2 = ks[0] ** 2 + ks[1] ** 2 + ks[2] ** 2
    inv = jnp.asarray(onp.where(k2 > 0, -1.0 / onp.where(k2 > 0, k2, 1.0), 0.0), delta.dtype)
    ksj = [jnp.asarray(k, delta.dtype) for k in ks]
    fphi1 = inv * jnp.fft.rfftn(delta)
    psi1 = jnp.stack([jnp.fft.irfftn(-1j * ksj[a] * fphi1, s=delta.shape) for a in range(3)])
    ph = {(i, j): jnp.fft.irfftn(-ksj[i] * ksj[j] * fphi1, s=delta.shape) for i in range(3) for j in range(i, 3)}
    S2 = (ph[0, 0] * ph[1, 1] - ph[0, 1] ** 2) + (ph[0, 0] * ph[2, 2] - ph[0, 2] ** 2) + (ph[1, 1] * ph[2, 2] - ph[1, 2] ** 2)
    fphi2 = inv * jnp.fft.rfftn(S2)
    psi2 = jnp.stack([jnp.fft.irfftn(1j * ksj[a] * fphi2, s=delta.shape) for a in range(3)])
    return psi1, psi2


def particles_jnp(psi1, psi2, dx, D, D2, dD2):
    n = psi1.shape[1]
    q = jnp.asarray(onp.stack([a.ravel() for a in onp.meshgrid(*[onp.arange(n) * dx] * 3, indexing="ij")], 1), psi1.dtype)
    p1, p2 = psi1.reshape(3, -1).T, psi2.reshape(3, -1).T
    return jnp.mod(q + D * p1 + D2 * p2, n * dx), p1 + dD2 * p2


def embed(x1, n, fine_real):
    """coarse whitened field x1 (n1^3) -> n^3: coarse modes copied x (n / n1)^(3/2) (Nyquist planes of the coarse mesh excluded), the
    rest taken from fine_real's modes. Unit white noise in, unit white noise out; restrict(result) = x1 (sec 19)."""
    n1 = x1.shape[0]
    X1 = onp.fft.rfftn(x1.astype(onp.float64))
    X = onp.fft.rfftn(fine_real.astype(onp.float64))
    h = n1 // 2
    ix = onp.r_[0:h, n - h + 1:n]; ix1 = onp.r_[0:h, n1 - h + 1:n1]
    X[onp.ix_(ix, ix, onp.arange(h))] = X1[onp.ix_(ix1, ix1, onp.arange(h))] * (n / n1) ** 1.5
    return onp.fft.irfftn(X, s=(n,) * 3).astype(onp.float32)


# ------------------------------------------------------------------ the run

def main(target, tag):
    n = int(os.environ.get("HM_N", 256)); steps = int(os.environ.get("HM_STEPS", 96))
    n_it = int(os.environ.get("HM_ITERS", 200)); n_stops = int(os.environ.get("HM_STOPS", 25))
    k_cap = float(os.environ.get("HM_KCAP", 1.5)); ramp = float(os.environ.get("HM_RAMP", 0.6)); m_hist = int(os.environ.get("HM_MHIST", 6))
    rho_pcn = float(os.environ.get("HM_PCN_RHO", 0.9))
    out = os.path.join(os.environ.get("HM_RUNDIR", "/pscratch/sd/c/cjacobus/hyppm_runs/hydro_map"), tag)
    os.makedirs(out, exist_ok=True)
    end_time = float(os.environ.get("SLURM_JOB_END_TIME", 0)) or (time.time() + float(os.environ.get("HM_WALL", 1e9)))
    code = target.replace("control_", "")
    control = target.startswith("control_")
    DT = jnp.float32
    from diffpm import bullfrog as bf
    fits = json.load(open(cf.OUT))
    fkey = f"{code}_s96" if f"{code}_s96" in fits else code               # the 96-step refit when it exists
    _pin = os.path.join(os.environ.get("HM_RUNDIR", "/pscratch/sd/c/cjacobus/hyppm_runs/hydro_map"), tag, "theta_pinned.json")
    if os.path.exists(_pin):                                                 # a resumed run keeps the theta it started with
        _p = json.load(open(_pin)); fkey, u_raw = _p["fkey"], _p["u"]
    else:
        u_raw = fits[fkey]["best_u"]
        os.makedirs(os.path.dirname(_pin), exist_ok=True)
        json.dump(dict(fkey=fkey, u=u_raw, steps=int(os.environ.get("HM_STEPS", 96))), open(_pin, "w"), indent=1)
    u_th = {k: jnp.asarray(v, DT) for k, v in u_raw.items()}
    theta = sm.to_theta(u_th)
    log(f"[hydro-map] target {target} tag {tag}: n {n}, steps {steps}, iters {n_it}, stops {n_stops}, k_cap {k_cap}; sub-grid theta of "
        f"{fkey}: " + " ".join(f"{k}={float(v):.3g}" for k, v in theta.items()))

    # ---- geometry, prior spectrum (CAMELS input P(k), z = 0, unit growth), absolute checks on the true linear field
    dx = sm.BOX / n
    K = onp.sqrt(sum(k ** 2 for k in kvecs(n, dx)))
    t = onp.loadtxt(os.path.join(cb.DATA, "TNG_CV0", "ICs", "Pk_m_z=0.000.txt"))
    lp = lambda lk: onp.interp(lk, onp.log(t[:, 0]), onp.log(t[:, 1]))
    Pk = onp.where(K > 0, onp.exp(lp(onp.log(onp.maximum(K, 1e-6)))), 0.0)
    nyq = onp.zeros(K.shape, bool); nyq[n // 2] = True; nyq[:, n // 2] = True; nyq[:, :, n // 2] = True
    Amp = onp.where(nyq, 0.0, onp.sqrt(Pk / dx ** 3))                     # delta_L(k) = Amp rfft(x): ics.gaussian_delta's convention
    AmpJ = jnp.asarray(Amp, DT)
    rf = lambda f: jnp.fft.rfftn(f)
    irf = lambda F: jnp.fft.irfftn(F, s=(n,) * 3)
    dL_of = lambda x: irf(AmpJ * rf(x)).astype(DT)
    dL_true = sm.fourier_truncate(onp.load(os.path.join(cb.RUNDIR, "dL_unit_256.npy")).astype(onp.float64), n)
    x_true = onp.asarray(irf(jnp.asarray(onp.where(Amp > 0, onp.fft.rfftn(dL_true) / onp.where(Amp > 0, Amp, 1.0), 0.0)))).astype(onp.float32)
    import fluid_gates as fg
    s8, s8e = fg._sigma_R_grid(dL_true, dx), fg._sigma_R_expected(lambda k: onp.exp(lp(onp.log(k))), (n,) * 3, dx)
    log(f"[absolute] true linear field: sigma_8 {s8:.4f} vs band-limited CAMELS input {s8e:.4f} (ratio {s8 / s8e:.4f}); whitened truth "
        f"std {x_true.std():.4f} (expect ~1)")

    # ---- the model
    fp = cf.fiducial()
    # FLUID_RESULTS 20.8: a non-decreasing pair schedule (fewer step groups) halves the gradient's memory for fast-wind theta (SIMBA 110
    # -> 49 GiB); NEW runs only (HM_MONO, default 1) -- a resumed run keeps the schedule rule it started with
    from hyppm.fluid import cosmo_gas as _cg
    _cg.MONO_SCHED = (os.environ.get("HM_MONO", "1") == "1") and not os.path.exists(os.path.join(out, "state.npz"))
    log(f"[schedule] monotone pair schedule: {_cg.MONO_SCHED}")
    m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=DT, cfl=0.45, theta0=theta)
    C = m.C
    D0, D20, dD20 = bf.initial_momentum_coeff(C, sm.A_INI)

    def forward_gas(x):
        p1, p2 = lpt2_jnp(dL_of(x), dx)
        x0, pi0 = particles_jnp(p1, p2, dx, D0, D20, dD20)
        o = m.forward(theta, x0=x0, p0=pi0, U0=m.gas_from_particles(x0, pi0))
        return o["gas"], o["courant"]

    def resolve_at(x):
        """re-resolve the Courant substep schedule at the ICs of iterate x (the one resolved at the true ICs does not hold once x
        moves: smoke test, Courant 0.45 -> 2.8 in six iterations at 32^3) and rebuild the step constants."""
        from hyppm.fluid import cosmo_gas as cg_
        p1, p2 = lpt2_jnp(dL_of(jnp.asarray(x, DT)), dx)
        x0, pi0 = particles_jnp(p1, p2, dx, D0, D20, dD20)
        fps = fp._replace(**{k: float(v) for k, v in theta.items()})
        m.sched, _ = cg_.resolve_substeps(C, sm.A_INI, 1.0, steps, m.fdx, m.fshape, f_gas=m.fbar, x0=x0, pi0=pi0,
                                          U0=m.gas_from_particles(x0, pi0), limiter=m.lim, feedback=fps, omega_b=m.P.Omega_b,
                                          h=m.P.h, cfl=0.45, gas_r=m.force_r, gas_src=m.gsrc)
        m.fbc = m.fbm.step_consts(C, m.sched, cg_.conv, fp=fp, dx_cells_mpc=m.dx, n_cells=n)
        log(f"[schedule] re-resolved at the current iterate: n_sub {m.sched.n_sub}")

    fwd = jax.jit(forward_gas)

    # ---- data and noise
    edges = onp.geomspace(2 * math.pi / sm.BOX, math.pi / dx, 25)
    kb = onp.clip(onp.digitize(K, edges) - 1, 0, len(edges) - 2)
    wz = onp.ones(K.shape); wz[:, :, 1:] = 2.0
    if n % 2 == 0:
        wz[:, :, -1] = 1.0

    def shell_power(F):
        p = onp.bincount(kb.ravel(), (wz * onp.abs(F) ** 2).ravel(), minlength=len(edges) - 1)
        c = onp.bincount(kb.ravel(), wz.ravel(), minlength=len(edges) - 1)
        return p / onp.maximum(c, 1)

    def code_gas(s):
        g = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[s][2]))["gas"].astype(onp.float64)
        return sm.fourier_truncate(g / g.mean(), n)
    Fc = {s: onp.fft.rfftn(code_gas(s) - 1.0) for s in ("TNG", "SIMBA", "Astrid")}
    pairs = [("TNG", "SIMBA"), ("TNG", "Astrid"), ("SIMBA", "Astrid")]
    Nsh = onp.mean([shell_power(Fc[a] - Fc[b]) for a, b in pairs], 0) / 2.0
    Pd_sh = shell_power(Fc[code])
    Nsh = onp.maximum(Nsh, 0.01 * Pd_sh)
    Nk = Nsh[kb]                                                          # per-mode noise variance (rfft units)
    if control:
        g_true, _ = fwd(jnp.asarray(x_true))
        rng = onp.random.default_rng(31337)
        noise_k = (rng.standard_normal(K.shape) + 1j * rng.standard_normal(K.shape)) * onp.sqrt(Nk / 2.0)
        noise_k[0, 0, 0] = 0.0
        d_k = onp.fft.rfftn(onp.asarray(g_true, onp.float64) - 1.0) + noise_k
        d_k = onp.fft.rfftn(onp.fft.irfftn(d_k, s=(n,) * 3))                  # hermitian-consistent
        log(f"[data] CONTROL: our forward at the true ICs + Gaussian noise with the inter-code N_k")
    else:
        d_k = Fc[code]
        log(f"[data] {code} z = 0 gas density (CIC, Fourier-truncated to {n}^3)")
    d_real = onp.fft.irfftn(d_k, s=(n,) * 3)
    log(f"[absolute] data 1 + delta_gas: std {d_real.std():.3f}, skew {((d_real - d_real.mean()) ** 3).mean() / d_real.std() ** 3:.2f}, "
        f"max {1 + d_real.max():.1f} -- a z = 0 hydro field must be strongly non-Gaussian")
    log("[noise] N_k / P_d by shell: " + " ".join(f"k={0.5 * (a + b):.2f}:{nn / max(pp, 1e-30):.3f}" for a, b, nn, pp in
                                                   zip(edges[:-1], edges[1:], Nsh, Pd_sh) if pp > 0))
    dJ = jnp.asarray(d_k.astype(onp.complex64)); iN = jnp.asarray((wz / Nk).astype(onp.float32))

    def objective(x, xi, W):
        g, cour = forward_gas(x)
        r = rf(g - 1.0) - dJ
        lik = 0.5 * jnp.sum(W * iN * jnp.abs(r) ** 2)
        pri = 0.5 * jnp.sum((x - xi) ** 2)
        return lik + pri, (lik, cour)
    def make_fns():
        return (jax.jit(forward_gas), jax.jit(jax.value_and_grad(objective, has_aux=True)),
                jax.jit(lambda x, xi, W: objective(x, xi, W)[0]))
    fwd, vg, U_only = make_fns()

    # ---- state / resume
    st_path = os.path.join(out, "state.npz")
    meta_path = os.path.join(out, "meta.json")
    rng_xi = lambda key: onp.random.default_rng(key).standard_normal((n,) * 3).astype(onp.float32)
    init_from = os.environ.get("HM_INIT_FROM")
    if os.path.exists(st_path):
        S = onp.load(st_path); x = jnp.asarray(S["x"]); xi = jnp.asarray(S["xi"]); meta = json.load(open(meta_path))
        log(f"[resume] iteration {meta['it']}, stop {meta['stop']}, pcn n {meta['pcn_n']}")
    elif init_from:
        # MULTI-RESOLUTION start (sec 19; the nested-tier rule of hyppm/lightcone/nested.py): every mode the coarse mesh represents is
        # the coarse solution's (x (n / n1)^(3/2), which keeps x unit white noise), every finer mode the stage's own prior draw -- so
        # restrict(x_fine) = x_coarse. The prior centre xi is embedded the same way. No Wiener start: the coarse MAP is the start.
        S = onp.load(os.path.join(init_from, "state.npz"))
        meta = dict(it=0, stop=-1, pcn_n=0, refreshed=[], history=[], init_from=init_from)
        fine_draw = rng_xi(4242 + 99)
        x = jnp.asarray(embed(S["x"], n, fine_draw)); xi = jnp.asarray(embed(S["xi"], n, fine_draw))
        log(f"[multires] embedded the {S['x'].shape[0]}^3 solution of {init_from} into {n}^3 (fine modes from the prior draw)")
    else:
        meta = dict(it=0, stop=-1, pcn_n=0, refreshed=[], history=[])
        # ---- Wiener constrained-realisation start from the MEASURED linear response (2 calibration draws)
        Tk_num, Tk_den = onp.zeros(len(edges) - 1), onp.zeros(len(edges) - 1)
        for c_ in range(2):
            xc = rng_xi(4000 + c_)
            gc, _ = fwd(jnp.asarray(xc))
            Fg = onp.fft.rfftn(onp.asarray(gc, onp.float64) - 1.0); FL = onp.fft.rfftn(onp.asarray(dL_of(jnp.asarray(xc)), onp.float64))
            Tk_num += onp.bincount(kb.ravel(), (wz * (Fg * onp.conj(FL)).real).ravel(), minlength=len(edges) - 1)
            Tk_den += onp.bincount(kb.ravel(), (wz * onp.abs(FL) ** 2).ravel(), minlength=len(edges) - 1)
        Tsh = Tk_num / onp.maximum(Tk_den, 1e-30)
        Tk = Tsh[kb]
        # rfft of unit white noise has variance n^3 per mode (unnormalised FFT): signal S = T^2 Amp^2 n^3 in data units, and the
        # posterior mean of rfft(x) given d = T Amp rfft(x) + noise is T Amp n^3 / (S + N) d (smoke test: without the n^3, g = 1 and the
        # "Wiener" start was a bare prior draw)
        S_lin = (Tk * Amp) ** 2 * n ** 3
        Nwf = onp.maximum(Pd_sh[kb] - S_lin, 0.0) + Nk                      # everything the linear response does not explain
        gk = onp.where(Amp > 0, Nwf / (S_lin + Nwf), 1.0)
        x_wf_k = onp.where(Amp > 0, (Tk * Amp * n ** 3) / (S_lin + Nwf) * d_k, 0.0)
        xi = jnp.asarray(rng_xi(4242 + 99))
        x = irf(jnp.asarray((x_wf_k + onp.sqrt(gk) * onp.asarray(rf(xi))).astype(onp.complex64))).astype(DT)
        log("[wiener] measured response T(k): " + " ".join(f"{v:.3f}" for v in Tsh[::3]) + "; g(k): "
            + " ".join(f"{float(onp.mean(gk[kb == i])):.3f}" for i in range(0, len(edges) - 1, 3)))
    # ---- diagnostics
    def diag(x, label):
        F = onp.fft.rfftn(onp.asarray(x, onp.float64)); Ft = onp.fft.rfftn(x_true.astype(onp.float64))
        cross = onp.bincount(kb.ravel(), (wz * (F * onp.conj(Ft)).real).ravel(), minlength=len(edges) - 1)
        pa, pt = shell_power(F), shell_power(Ft)
        cnt = onp.bincount(kb.ravel(), wz.ravel(), minlength=len(edges) - 1)
        r = cross / onp.maximum(cnt, 1) / onp.sqrt(onp.maximum(pa * pt, 1e-30))
        A = onp.sqrt(pa / onp.maximum(pt, 1e-30))
        xr = onp.asarray(x, onp.float64)
        kurt = float(((xr - xr.mean()) ** 4).mean() / xr.var() ** 2 - 3.0)
        sel = [i for i in range(len(edges) - 1) if 0.2 < 0.5 * (edges[i] + edges[i + 1]) < 6.0][::2]
        log(f"[{label}] IC r " + " ".join(f"{0.5 * (edges[i] + edges[i + 1]):.2f}:{r[i]:.3f}" for i in sel)
            + " | A " + " ".join(f"{A[i]:.2f}" for i in sel) + f" | kurt {kurt:+.4f}")
        return dict(r=r.tolist(), A=A.tolist(), kurt=kurt)
    meta.setdefault("diag", [])
    if float(fwd(x)[1]) > 0.9:                                                # the start iterate needs its own schedule
        resolve_at(x); fwd, vg, U_only = make_fns()
    if meta["it"] == 0:
        meta["diag"].append(dict(it=0, **diag(x, "start (WF-CR)")))

    # ---- finite-difference shell Fisher (one-sided, random-phase probes; runbook 1.1 / 1.3)
    fedges = onp.geomspace(edges[0], math.pi / dx, 8)

    def fisher(x, xi, W, seed):
        prng = onp.random.default_rng(seed)
        (u0, _), g0 = vg(x, xi, W); g0 = g0 - (x - xi)
        h = float(os.environ.get("HM_FISHER_H", 1e-2))
        fis = []
        for lo, hi in zip(fedges[:-1], fedges[1:]):
            mk = (K >= lo) & (K < hi)
            if mk.sum() == 0:
                continue
            v = irf(jnp.asarray(onp.where(mk, onp.exp(2j * onp.pi * prng.random(K.shape)), 0.0).astype(onp.complex64)))
            v = (v / jnp.sqrt(jnp.sum(v * v))).astype(DT)
            (_, _), gp = vg(x + h * v, xi, W); gp = gp - (x + h * v - xi)
            fis.append(dict(k_lo=float(lo), k_hi=float(hi), F=float(jnp.sum(v * (gp - g0)) / h)))
            log(f"  [fisher] k [{lo:.3f}, {hi:.3f}): F = {fis[-1]['F']:.4e}")
        return fis

    def fisher_field(fis, prev=None):
        pos = [i for i, f_ in enumerate(fis) if f_["F"] > 0]
        if not pos:
            return onp.full(K.shape, 1e-6)
        last = max(pos)
        use = [f_ if i <= last else dict(f_, F=1e-6) for i, f_ in enumerate(fis) if f_["F"] > 0 or i > last]
        cen = onp.array([math.sqrt(f_["k_lo"] * f_["k_hi"]) for f_ in use]); Fv = onp.array([f_["F"] for f_ in use])
        return onp.where(K > 0, onp.exp(onp.interp(onp.log(onp.clip(K, cen[0], cen[-1])), onp.log(cen), onp.log(Fv))), 0.0)

    kstart = float(os.environ.get("HM_KSTART", 1.0 / 8.0))                    # first band as a fraction of k_cap (fine stage: ~0.5)
    k_of_stop = lambda s: k_cap * kstart * (1.0 / kstart) ** (min(s, n_stops - 1) / max(n_stops - 1, 1))
    W_of = lambda s: jnp.asarray(smoothstep_taper(K, k_of_stop(s), TAPER_W).astype(onp.float32)) * jnp.asarray((K > 0).astype(onp.float32))
    stop_of = lambda it: min(n_stops - 1, int(n_stops * it / max(1, ramp * n_it)))
    f_path = os.path.join(out, "fisher.json")
    if os.path.exists(f_path):
        FIS = json.load(open(f_path))
    else:
        FIS = dict(start=fisher(x, xi, W_of(n_stops - 1), 42), refresh={})
        json.dump(FIS, open(f_path, "w"), indent=1)
    cur = FIS["refresh"][max(FIS["refresh"], key=int)] if FIS["refresh"] else FIS["start"]
    Fk = fisher_field(cur)

    # ---- L-BFGS two-loop on the preconditioned objective
    hist = []
    t_max = 0.0
    cache = None                                                             # (U, lik, cour, g) at the current x, valid for (stop, xi)
    while meta["it"] < n_it:
        it = meta["it"]; t0 = time.time()
        for fr in (0.3, 0.6):                                                # mass refresh at 30% / 60% (runbook 1.3)
            if it == int(fr * n_it) and str(it) not in FIS["refresh"] and it > 0:
                FIS["refresh"][str(it)] = fisher(x, xi, W_of(n_stops - 1), 1000 + it)
                json.dump(FIS, open(f_path, "w"), indent=1)
                Fk = fisher_field(FIS["refresh"][str(it)]); hist = []; cache = None
                log(f"[refresh] Fisher re-measured at iteration {it}; L-BFGS history reset")
        s = stop_of(it)
        W = W_of(s)
        if s != meta["stop"]:                                               # a new stop: pCN step of the centre + Fisher-weighted kick
            if meta["stop"] >= 0:
                meta["pcn_n"] += 1
                new = (rho_pcn * onp.asarray(xi) + math.sqrt(1 - rho_pcn ** 2) * rng_xi(7000 + meta["pcn_n"])).astype(onp.float32)
                dk = onp.fft.rfftn(new - onp.asarray(xi)) / (1.0 + Fk)
                x = (x + irf(jnp.asarray(dk.astype(onp.complex64)))).astype(DT)
                xi = jnp.asarray(new)
                hist = hist                                                  # history carried across stops (runbook 1.1)
            meta["stop"] = s
            cache = None
            meta["diag"].append(dict(it=it, stop=s, k_max=k_of_stop(s), **diag(x, f"stop {s} k_max {k_of_stop(s):.3f}")))
        P = jnp.asarray((1.0 + Fk * onp.asarray(W)).astype(onp.float32))     # preconditioner 1 + F_k taper
        if cache is None:
            (U, (lik, cour)), g = vg(x, xi, W)
        else:
            U, lik, cour, g = cache
        Pinv = lambda v: irf(rf(v) / P).astype(DT)
        q = g
        al = []
        for (sv, yv, rho_) in reversed(hist):
            a_ = rho_ * jnp.sum(sv * q); al.append(a_); q = q - a_ * yv
        r_ = Pinv(q)
        if hist:
            sv, yv, _ = hist[-1]; r_ = r_ * (jnp.sum(sv * yv) / jnp.sum(yv * Pinv(yv)))
        for (sv, yv, rho_), a_ in zip(hist, reversed(al)):
            b_ = rho_ * jnp.sum(yv * r_); r_ = r_ + sv * (a_ - b_)
        dirn = -r_
        lr, gd_ = 1.0, float(jnp.sum(g * dirn))
        if gd_ >= 0:
            dirn = -Pinv(g); gd_ = float(jnp.sum(g * dirn)); hist = []
        for _ in range(12):                                                  # Armijo from lr0 = 1
            xn = (x + lr * dirn).astype(DT)
            Un = float(U_only(xn, xi, W))
            if math.isfinite(Un) and Un <= float(U) + 1e-4 * lr * gd_:
                break
            lr *= 0.5
        (Un2, (likn, courn)), gn = vg(xn, xi, W)
        sv, yv = xn - x, gn - g
        sy = float(jnp.sum(sv * yv))
        if sy > 0:
            hist.append((sv, yv, 1.0 / sy)); hist = hist[-m_hist:]
        x = xn
        cache = (Un2, likn, courn, gn)
        if float(courn) > 0.9:                                               # keep the Godunov step stable as the ICs move
            resolve_at(x); fwd, vg, U_only = make_fns(); cache = None; hist = []
        meta["it"] = it + 1
        meta["history"].append(dict(it=it, U=float(U), lik=float(lik), lr=lr, courant=float(cour), stop=s))
        onp.savez(st_path + ".tmp.npz", x=onp.asarray(x), xi=onp.asarray(xi))
        os.replace(st_path + ".tmp.npz", st_path)
        json.dump(meta, open(meta_path + ".tmp", "w")); os.replace(meta_path + ".tmp", meta_path)
        dt = time.time() - t0; t_max = max(t_max, dt)
        log(f"it {it:4d} stop {s:2d} k_max {k_of_stop(s):.3f} U {float(U):.6e} lik {float(lik):.4e} lr {lr:.3g} courant {float(cour):.2f} ({dt:.0f} s)")
        refresh_next = any(meta["it"] == int(fr * n_it) for fr in (0.3, 0.6))
        if time.time() + 2.5 * t_max + 180 + (len(fedges) * 0.6 * t_max if refresh_next else 0) > end_time:
            log("[chunk] stopping before the job's end time; resume with the same TAG"); return
    meta["diag"].append(dict(it=meta["it"], **diag(x, "final")))
    json.dump(meta, open(meta_path, "w"))
    log("[done]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
