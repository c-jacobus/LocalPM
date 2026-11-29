"""Posterior of the hydro sub-grid parameters by HMC at FIXED initial phases (FLUID_RESULTS sec 20): the CAMELS CV_0 runs of TNG / SIMBA /
Astrid share one set of ICs, our forward uses those same phases, so the only free quantities are the 9 sub-grid parameters theta.

Two likelihoods per code ("the full catalogue" of what each code's z = 0 snapshot gives us):
  summary  the sub-grid fit's statistics (camels_fit_subgrid.py): S(k) = P_tot / P_DMO, gas and pressure power (our measured N-body
           deficit T_N divided out), mean pressure, stellar and BH mass densities; Gaussian in log with the fit's floors (5% per band,
           0.3 dex for the scalars), 6 log bands 2 k_f .. 4 h/Mpc.
  field    the code's total-matter, gas-density and pressure FIELDS mode by mode at the fixed phases (exact Fourier truncation of its
           256^3 deposits to our mesh): 0.5 sum_f sum_{k <= k_max} |m_k - d_k|^2 / N_k^f, N_k^f the inter-code disagreement per k shell
           (mean over the three code pairs of |D_a - D_b|^2 / 2, floored at 1% of the code's power) -- the hydro model-error scale
           hydro_map.py uses, not built from our model.
Prior (broad, NOT the sec 17 SubgridPrior, which was built from these same fits): independent Gaussians in the sampling coordinates q,
centred on the fiducial (camels_fit_subgrid.fiducial): 1 dex for the positive parameters (q = ln theta), 1 dex for log10_m_kin,
q = logit(sn_kin_frac) with sigma 2.
Sampler: start at the code's s96 fit, HT_NEWTON Newton steps (finite-difference Hessian of the gradient) to the MAP, mass matrix = that
Hessian (made positive definite, floored at the prior precision); HMC with L leapfrog steps (step jittered +-20%), step size adapted to
an acceptance of ~0.75 during the warm-up, fixed after. One Strang-pair schedule for the whole chain (resolved at the MAP with cfl HT_CFL = 0.6, the fits' value (0.45 needs 119 GiB for SIMBA):
a fixed target); a proposal whose max Courant number exceeds 0.9 is rejected. Resumes by itself; stops before SLURM_JOB_END_TIME.

usage: python hydro_theta_hmc.py SUITE {summary|field} [TAG]
env: HT_N (256), HT_STEPS (96), HT_NSAMP (200), HT_WARM (20), HT_L (5), HT_EPS (0.6), HT_NEWTON (5), HT_KMAX (3.0), HT_FD_H (0.05)
-> results/gate_hydro_theta_hmc.json (key TAG), samples RUNDIR/theta_hmc/<TAG>/state.npz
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
import camels_fit_subgrid as cf  # noqa: E402
import camels_tng_bench as cb  # noqa: E402
from hyppm.fluid import subgrid_model as sm, cosmo_gas as _cg  # noqa: E402

_cg.MONO_SCHED = os.environ.get("HT_MONO", "1") == "1"    # sec 20.8: non-decreasing pair schedule (SIMBA's MAP: 110 -> 49 GiB)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_hydro_theta_hmc.json")
CODES = ("TNG", "SIMBA", "Astrid")
FIT = cf.FIT
LOGIT = "sn_kin_frac"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prior_spec():
    fid = cf.fiducial()
    mu, sd = [], []
    for k in FIT:
        v = getattr(fid, k)
        if k == LOGIT:
            mu.append(math.log(v / (1 - v))); sd.append(2.0)
        elif k in sm.LOG_PARAMS:
            mu.append(math.log(v)); sd.append(math.log(10.0))
        else:
            mu.append(float(v)); sd.append(1.0)
    return onp.array(mu), onp.array(sd)


# sec 20.11 (user: "Sample energy"): the wind / jet heating temperatures are BOUNDED coordinates -- uniform in log10 dT on [lo, hi], sampled
# through a logit -- while eps_kin (the kinetic ENERGY efficiency) keeps its 1-dex prior. With an unbounded Gaussian in ln dT_kin, the
# funnel eps_kin -> 0 (dT_kin then unconstrained) let the chain run to 4e9 K, past the fixed schedule's Courant limit (20.10).
BOUND = {"dT_kin": (5.0, 9.0), "dT_kin_sn": (5.0, 9.0)} if os.environ.get("HT_BOUND", "1") == "1" else {}
_LN10 = math.log(10.0)


def _logit(x):
    x = min(max(x, 1e-4), 1 - 1e-4)
    return math.log(x / (1 - x))


def _scale(k):
    """u = scale * display value: ln theta = ln10 * log10 theta for positive parameters, identity for f_kin,SN and log10 M_kin."""
    return _LN10 if k in sm.LOG_PARAMS else 1.0


def set_box(suite):
    """sec 20.14 (user: "CAMELS-like +-0.6 dex"): EVERY parameter bounded, uniform in its display coordinate -- the efficiencies over
    +-0.6 dex (a factor 4) about THIS code's s96 fit (each CAMELS suite varies about its own fiducial), heating temperatures 1e5-1e9 K,
    f_kin,SN 0-1, log10 M_kin 11-14."""
    u = json.load(open(cf.OUT))[f"{suite}_s96"]["best_u"]
    for k in FIT:
        if k in ("dT_kin", "dT_kin_sn"):
            BOUND[k] = (5.0, 9.0)
        elif k == LOGIT:
            BOUND[k] = (0.0, 1.0)
        elif k == "log10_m_kin":
            BOUND[k] = (11.0, 14.0)
        else:
            c = u[k] / _LN10
            BOUND[k] = (c - 0.6, c + 0.6)


def q_from_u(u):
    out = []
    for k in FIT:
        if k in BOUND:
            lo, hi = BOUND[k]
            out.append(_logit((u[k] / _scale(k) - lo) / (hi - lo)))
        elif k == LOGIT:
            out.append(_logit(u[k]))
        else:
            out.append(u[k])
    return onp.array(out)


def u_from_q(q):
    def one(i, k):
        if k in BOUND:
            lo, hi = BOUND[k]
            return _scale(k) * (lo + (hi - lo) * jax.nn.sigmoid(q[i]))
        if k == LOGIT:
            return jax.nn.sigmoid(q[i])
        return q[i]
    return {k: one(i, k) for i, k in enumerate(FIT)}


def q_corner():
    """the box's most energetic corner (every efficiency / temperature / kinetic fraction at its top, the AGN mass threshold at its bottom)."""
    return onp.array([(-9.2 if k == "log10_m_kin" else 9.2) for k in FIT])


def theta_phys(q):
    return {k: float(v) for k, v in sm.to_theta({k: float(v) for k, v in u_from_q(jnp.asarray(q)).items()}).items()}


def shell_index(n, dx, kmax):
    kx = 2 * math.pi * onp.fft.fftfreq(n, dx)
    kz = 2 * math.pi * onp.fft.rfftfreq(n, dx)
    K = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.ones(kz.size); w[1:] = 2.0
    if n % 2 == 0:
        w[-1] = 1.0
    W = onp.broadcast_to(w[None, None, :], K.shape).copy()
    kf = 2 * math.pi / (n * dx)
    edges = onp.arange(0.5 * kf, kmax + kf, kf)
    sh = onp.clip(onp.digitize(K, edges) - 1, 0, len(edges) - 2)
    mask = (K > 0) & (K <= kmax)
    return K, W, sh, mask, edges


def field_data(suite, n, dx, kmax, dm_ours=None):
    """per field: data rfft (code), per-mode noise N_k (inter-code + our gravity model error), mask/weights.
    dm_ours = our NO-FEEDBACK N-body density (1 + delta) at the same phases: |D_ours - D_DMO(code)|^2 per shell is the dark-matter-only
    model error (theta-independent, uses no baryon physics); it is added to every field's noise, scaled by that field's power relative to
    the total matter (the inter-code spread alone floors at 1% for total matter: the codes agree with each other far better than our
    N-body agrees with any of them)."""
    K, W, sh, mask, edges = shell_index(n, dx, kmax)
    flds = {}
    for c in CODES:
        t = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[c][2]))
        tot = t["gas"] + t["dm"] + t["stars"]
        pr = t["Pu"]
        flds[c] = {name: onp.fft.rfftn(sm.fourier_truncate(f / f.mean(), n) - 1.0)
                   for name, f in (("tot", tot), ("gas", t["gas"]), ("press", pr))}
    out = {}
    nsh = len(edges) - 1
    for name in ("tot", "gas", "press"):
        D = flds[suite][name]
        P_d = onp.bincount(sh[mask], (W * abs(D) ** 2)[mask], nsh) / onp.maximum(onp.bincount(sh[mask], W[mask], nsh), 1)
        Ns = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            Dd = flds[CODES[a]][name] - flds[CODES[b]][name]
            Ns.append(onp.bincount(sh[mask], (W * abs(Dd) ** 2)[mask], nsh) / onp.maximum(onp.bincount(sh[mask], W[mask], nsh), 1) / 2)
        Nic = onp.mean(Ns, 0)
        out[name] = dict(D=D, Nic=Nic, Psh=P_d)
    Ngrav = onp.zeros(nsh)
    if dm_ours is not None:
        t = onp.load(os.path.join(cb.RUNDIR, cb.SUITES[suite][2]))
        Do = onp.fft.rfftn(dm_ours / dm_ours.mean() - 1.0)
        Dm = onp.fft.rfftn(sm.fourier_truncate(t["dmo"] / t["dmo"].mean(), n) - 1.0)
        Ngrav = onp.bincount(sh[mask], (W * abs(Do - Dm) ** 2)[mask], nsh) / onp.maximum(onp.bincount(sh[mask], W[mask], nsh), 1)
    Ptot = out["tot"]["Psh"]
    for name, d in out.items():
        Ng = Ngrav * d["Psh"] / onp.maximum(Ptot, 1e-30)
        Nsh = onp.maximum(d["Nic"] + Ng, 0.01 * d["Psh"])
        d.update(N=onp.where(mask, Nsh[sh], 1.0), Nsh=Nsh, Ngrav_over_P=(Ng / onp.maximum(d["Psh"], 1e-30)).tolist(),
                 Nic_over_P=(d["Nic"] / onp.maximum(d["Psh"], 1e-30)).tolist())
    return out, dict(W=W, mask=mask, edges=edges, n_modes=int((W * mask).sum()))


def build(suite, lik, n, steps, q0, cfl):
    fp = cf.fiducial()
    m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=jnp.float32, cfl=cfl, theta0=sm.to_theta({k: float(v) for k, v in u_from_q(jnp.asarray(q0)).items()}))
    info = {}
    ns = list(map(int, m.sched.n_sub))
    log(f"[schedule] cfl {cfl}: Strang pairs per drift max {max(ns)}, sum {sum(ns)}, steps with > 8: {sum(x > 8 for x in ns)}")
    if lik == "summary":
        base = sm.Model(n=n, n_steps=steps, fp=None, dtype=jnp.float32)
        ob = base.forward()
        e = base.band_edges(kmax=4.0)
        P_tot0 = onp.asarray(base.band_power((1 - base.fbar) * ob["dm"] + base.fbar * ob["gas"], e))
        P_dm0 = onp.asarray(base.band_power(ob["dm"], e))
        T = cf.targets(suite, base)
        TN = P_dm0 / T["P_dmo"]
        del base, ob
        sig, sig_s = 0.05, 0.3 * math.log(10)

        def resid(out):
            tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
            pr = out["P"] / jnp.mean(out["P"])
            return dict(S=(jnp.log(m.band_power(tot, e) / P_tot0) - jnp.log(T["P_tot"] / T["P_dmo"])) / sig,
                        gas=(jnp.log(m.band_power(out["gas"], e) / T["P_gas"]) - jnp.log(TN)) / sig,
                        press=(jnp.log(m.band_power(pr, e) / T["P_press"]) - jnp.log(TN)) / sig,
                        mean_p=jnp.log(jnp.mean(out["P"]) / T["mean_p"]) / sig_s,
                        star=jnp.log(out["m_star"] / cf.VOL / T["rho_star"]) / sig_s,
                        bh=jnp.log(out["m_bh"] / cf.VOL / T["rho_bh"]) / sig_s)
        info = dict(bands=onp.sqrt(e[:-1] * e[1:]).tolist(), n_data=6 * 3 + 3)
    else:
        kmax = float(os.environ.get("HT_KMAX", 3.0))
        base = sm.Model(n=n, n_steps=steps, fp=None, dtype=jnp.float32)
        dm0 = onp.asarray(base.forward()["dm"], onp.float64)
        del base
        dat, geo = field_data(suite, n, m.dx, kmax, dm_ours=dm0)
        Wm = jnp.asarray(geo["W"] * geo["mask"], jnp.float32)
        Dj = {f: jnp.asarray(d["D"], jnp.complex64) for f, d in dat.items()}
        iN = {f: jnp.asarray(1.0 / d["N"], jnp.float32) for f, d in dat.items()}

        def resid(out):
            tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
            mods = dict(tot=tot / jnp.mean(tot), gas=out["gas"] / jnp.mean(out["gas"]), press=out["P"] / jnp.mean(out["P"]))
            r = {}
            for f, x in mods.items():
                M = jnp.fft.rfftn(x - 1.0)
                r[f] = jnp.sqrt(jnp.sum(Wm * jnp.abs(M - Dj[f]) ** 2 * iN[f]))        # sqrt(chi^2_f): chi^2_f = r^2
            return r
        info = dict(kmax=kmax, n_modes=geo["n_modes"], n_data=3 * geo["n_modes"],
                    noise_over_power={f: (d["Nsh"] / onp.maximum(d["Psh"], 1e-30)).tolist() for f, d in dat.items()},
                    intercode_over_power={f: d["Nic_over_P"] for f, d in dat.items()},
                    gravity_over_power={f: d["Ngrav_over_P"] for f, d in dat.items()},
                    shell_k=(0.5 * (geo["edges"][:-1] + geo["edges"][1:])).tolist())
    mu, sd = prior_spec()
    mu_j, isd2 = jnp.asarray(mu, jnp.float32), jnp.asarray(1.0 / sd ** 2, jnp.float32)
    bmask = jnp.asarray([k in BOUND for k in FIT])

    def U(q):
        out = m.forward(sm.to_theta(u_from_q(q)))
        r = resid(out)
        chi2 = {k: jnp.sum(v ** 2) for k, v in r.items()}
        nll = 0.5 * sum(chi2.values())
        npr = 0.5 * jnp.sum(jnp.where(bmask, 0.0, (q - mu_j) ** 2 * isd2))
        npr = npr - jnp.sum(jnp.where(bmask, jax.nn.log_sigmoid(q) + jax.nn.log_sigmoid(-q), 0.0))   # uniform in log10 dT on its range
        return nll + npr, (chi2, out["courant"])
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    return m, vg, info


def fd_hessian(vg, q, h, g0):
    d = len(q)
    H = onp.zeros((d, d))
    g0 = onp.asarray(g0, float)
    for j in range(d):                                                        # one-sided: 9 gradients (a mass matrix, not a gate)
        col = None
        for sgn in (1.0, -1.0):                                               # a step across the Courant limit returns NaN: try the other side
            e = onp.zeros(d); e[j] = sgn * h
            (_, (_, cj)), gp = vg(jnp.asarray(q + e, jnp.float32))
            gp = onp.asarray(gp, float)
            if onp.all(onp.isfinite(gp)) and float(cj) <= 0.9:
                col = (gp - g0) / (sgn * h); break
        if col is None:
            log(f"[hessian] column {j} ({FIT[j]}): both one-sided steps non-finite / Courant > 0.9 -> prior precision only")
            col = onp.zeros(d)
        H[:, j] = col
    H = 0.5 * (H + H.T)
    return onp.where(onp.isfinite(H), H, 0.0)


def make_pd(H, floor):
    w, V = onp.linalg.eigh(H)
    w = onp.maximum(onp.abs(w), floor)                                        # saddle-free: |lambda| (a negative direction is NOT prior-wide)
    return (V * w) @ V.T, w


def main(suite, lik, tag):
    n, steps = int(os.environ.get("HT_N", 256)), int(os.environ.get("HT_STEPS", 96))
    nsamp, nwarm = int(os.environ.get("HT_NSAMP", 200)), int(os.environ.get("HT_WARM", 20))
    Lf, h = int(os.environ.get("HT_L", 5)), float(os.environ.get("HT_FD_H", 0.05))
    rundir = os.path.join(cb.RUNDIR, "theta_hmc", tag)
    os.makedirs(rundir, exist_ok=True)
    stf = os.path.join(rundir, "state.npz")
    t_end = float(os.environ.get("SLURM_JOB_END_TIME", "0") or 0)
    mu, sd = prior_spec()
    if os.environ.get("HT_BOX") == "1":
        set_box(suite)
        log("[box] " + " ".join(f"{k} [{lo:.2f}, {hi:.2f}]" for k, (lo, hi) in BOUND.items()))
    H = None
    fresh_box = os.environ.get("HT_BOX") == "1" and not os.path.exists(stf)   # a fresh box run already built the corner schedule
    if not os.path.exists(stf) and os.environ.get("HT_INIT_REC"):            # start from a recorded MAP + mass (sec 20.10): skips Newton / Hessian
        r0 = json.load(open(OUT))[os.environ["HT_INIT_REC"]]
        assert r0["suite"] == suite and r0["lik"] == lik and r0["n"] == n and r0["steps"] == steps, "HT_INIT_REC is another configuration"
        qm = onp.asarray(r0["q_map"], float)
        onp.savez(stf + ".tmp.npz", q=qm, M=onp.asarray(r0["mass"], float), eps=float(os.environ.get("HT_EPS", 0.6)),
                  samples=onp.zeros((0, len(qm))), U=onp.zeros(0), acc=onp.zeros(0, bool), dH=onp.zeros(0), q_map=qm)
        os.replace(stf + ".tmp.npz", stf)
        log(f"[start] from record {os.environ['HT_INIT_REC']} (MAP + mass)")
    if os.path.exists(stf):
        S = dict(onp.load(stf, allow_pickle=True))
        q, Mmat, eps = S["q"], S["M"], float(S["eps"])
        samples, Us, acc, dHs = list(S["samples"]), list(S["U"]), list(S["acc"]), list(S["dH"])
        q_map = S["q_map"]
        log(f"[resume] {tag}: {len(samples)} samples, eps {eps:.3f}")
        m, vg, info = build(suite, lik, n, steps, q_corner() if os.environ.get("HT_BOX") == "1" else q_map, float(os.environ.get("HT_CFL", 0.6)))
        if nsamp == 0:                                                        # MAP-only on an existing state: re-record its MAP + mass, say so
            (Uq, (chi2q, cq)), _ = vg(jnp.asarray(q_map, jnp.float32))
            summarise(tag, suite, lik, n, steps, [q_map], [True], [0.0], q_map, Mmat, info, chi2q, 0)
            log(f"[map-only] resumed state re-recorded under {tag} (U {float(Uq):.2f}); move {rundir} aside to re-fit from scratch")
            return
    else:
        fits = json.load(open(cf.OUT))
        if os.environ.get("HT_START_REC"):                                    # start at another record's MAP (physical theta), in THIS parametrisation
            q = q_from_u(sm.to_u(json.load(open(OUT))[os.environ["HT_START_REC"]]["map"]))
        else:
            q = q_from_u(fits[os.environ.get("HT_START_FIT", f"{suite}_s96")]["best_u"])   # sec 21: 1P runs start from their code's CV_0 fit
        log(f"[start] {suite} {lik}: n {n} steps {steps}; start = {suite}_s96 fit: " + " ".join(f"{k}={v:.3g}" for k, v in theta_phys(q).items()))
        m, vg, info = build(suite, lik, n, steps, q_corner() if os.environ.get("HT_BOX") == "1" else q,
                            float(os.environ.get("HT_CFL", 0.6)))                 # box: the corner schedule from the start (it is the model)
        log(f"[data] {json.dumps({k: v for k, v in info.items() if 'over_power' not in k and k != 'shell_k'})}")
        if "noise_over_power" in info:
            for f, v in info["noise_over_power"].items():
                log(f"[noise] {f}: N/P by shell " + " ".join(f"{k:.2f}:{x:.3f}" for k, x in list(zip(info["shell_k"], v))[::2])
                    + " | inter-code " + " ".join(f"{x:.3f}" for x in info["intercode_over_power"][f][::2])
                    + " | gravity " + " ".join(f"{x:.3f}" for x in info["gravity_over_power"][f][::2]))
        # Newton to the MAP with a finite-difference Hessian
        for it in range(int(os.environ.get("HT_NEWTON", 5)) + 1):
            t0 = time.time()
            (U0, (chi2, cour)), g = vg(jnp.asarray(q, jnp.float32))
            g = onp.asarray(g, float)
            log(f"[newton {it}] U {float(U0):.2f} |g| {onp.linalg.norm(g):.3g} chi2 " + " ".join(f"{k} {float(v):.1f}" for k, v in chi2.items())
                + f" courant {float(cour):.2f} ({time.time() - t0:.0f} s)")
            if it % 3 == 0 or it == int(os.environ.get("HT_NEWTON", 5)):       # at the start, every 3 Newton steps, and at the MAP
                H = fd_hessian(vg, q, h, g)
                Hpd, w = make_pd(H, 1.0 / sd.max() ** 2)
                log(f"[hessian] eigenvalues {onp.array2string(onp.linalg.eigvalsh(H), precision=3)}")
            if it == int(os.environ.get("HT_NEWTON", 5)):
                break
            step = -onp.linalg.solve(Hpd, g)
            tr = float(os.environ.get("HT_TRUST", 1.0))                      # trust region: nearly flat (prior-dominated) directions make the
            if onp.max(onp.abs(step)) > tr:                                   # full step huge, and the hydro forward goes NaN far from the fit
                step = step * (tr / onp.max(onp.abs(step)))
            lam = 1.0
            for _ in range(6):
                qn = q + lam * step
                (Un, (_, cn)), _ = vg(jnp.asarray(qn, jnp.float32))
                log(f"[newton] line search lam {lam:.4f}: U {float(Un):.3f} (from {float(U0):.3f}) courant {float(cn):.2f}")
                if onp.isfinite(float(Un)) and float(Un) < float(U0) and float(cn) < 0.9:
                    break
                lam *= 0.5
            else:
                log("[newton] no descent; stopping the polish"); break
            q = qn
        q_map, Mmat = q.copy(), Hpd
        log("[map] " + " ".join(f"{k}={v:.4g}" for k, v in theta_phys(q_map).items()))
        log("[laplace] sigma(q) " + " ".join(f"{k} {v:.3f}" for k, v in zip(FIT, onp.sqrt(onp.diag(onp.linalg.inv(Mmat))))))
        eps, samples, Us, acc, dHs = float(os.environ.get("HT_EPS", 0.6)), [], [], [], []
        # record the MAP + Fisher BEFORE any schedule rebuild (a rebuild at a hotter theta can need more memory: twice a record was lost)
        (Uq, (chi2q, cq)), _ = vg(jnp.asarray(q_map, jnp.float32))
        summarise(tag, suite, lik, n, steps, [q_map], [True], [0.0], q_map, Mmat, info, chi2q, 0, H_raw=H)
        onp.savez(stf + ".tmp.npz", q=q, M=Mmat, eps=eps, samples=onp.zeros((0, len(q))), U=onp.zeros(0), acc=onp.zeros(0, bool),
                  dH=onp.zeros(0), q_map=q_map)
        os.replace(stf + ".tmp.npz", stf)                                      # a crash after this resumes without redoing Newton / Hessian
        log(f"[map-only] U {float(Uq):.2f} (max Courant {float(cq):.2f}) recorded under {tag}")
        if nsamp == 0:
            return
        if os.environ.get("HT_BOX") != "1" and int(os.environ.get("HT_NEWTON", 5)) > 0 and float(cq) > float(os.environ.get("HT_REBUILD_COURANT", 0.7)):
            m, vg, info = build(suite, lik, n, steps, q_map, float(os.environ.get("HT_CFL", 0.6)))   # schedule follows the MAP
    if os.environ.get("HT_REMASS") == "1" and len(samples):                   # sec 20.12: ONE mass refresh at the chain's current point
        (_, _), g_r = vg(jnp.asarray(q, jnp.float32))                         # (the earlier samples become burn-in: set HT_WARM past them)
        H_r = fd_hessian(vg, q, h, g_r)
        Mmat, _ = make_pd(H_r, 1.0 / sd.max() ** 2)
        log(f"[remass] Hessian at sample {len(samples)}: eigenvalues {onp.array2string(onp.linalg.eigvalsh(H_r), precision=3)}")
        onp.savez(stf + ".tmp.npz", q=q, M=Mmat, eps=eps, samples=onp.array(samples), U=onp.array(Us), acc=onp.array(acc),
                  dH=onp.array(dHs), q_map=q_map)
        os.replace(stf + ".tmp.npz", stf)
    env = float(os.environ.get("HT_ENVELOPE", 0))
    if os.environ.get("HT_BOX") == "1":                                       # sec 20.14: ONE schedule valid for the whole box (built above)
        log("[corner] schedule at " + " ".join(f"{k}={v:.3g}" for k, v in theta_phys(q_corner()).items()))
    elif env > 0:                                                               # sec 20.12: ENVELOPE schedule -- resolved at the most energetic
        sig = onp.sqrt(onp.diag(onp.linalg.inv(Mmat)))                        # point of the q_map +- env sigma box (feedback up, AGN threshold
        sgn = onp.array([-1.0 if k == "log10_m_kin" else 1.0 for k in FIT])   # down), so a proposal inside the box is Courant-safe
        q_env = q_map + env * sig * sgn
        log("[envelope] schedule at " + " ".join(f"{k}={v:.3g}" for k, v in theta_phys(q_env).items()))
        m, vg, info = build(suite, lik, n, steps, q_env, float(os.environ.get("HT_CFL", 0.6)))
    Minv = onp.linalg.inv(Mmat)
    Lc = onp.linalg.cholesky(Mmat)
    rng = onp.random.default_rng(1000 + len(samples))
    (Uq, (chi2q, _)), gq = vg(jnp.asarray(q, jnp.float32))
    Uq, gq = float(Uq), onp.asarray(gq, float)
    t_it = None
    while len(samples) < nsamp:
        if t_end and t_it and time.time() + 2 * t_it > t_end - 60:
            log("[time] stopping before the job end"); break
        t0 = time.time()
        p = Lc @ rng.standard_normal(len(q))
        e_ = eps * rng.uniform(0.8, 1.2)
        K0 = 0.5 * p @ Minv @ p
        qn, pn, gn, Un, ok = q.copy(), p - 0.5 * e_ * gq, gq, Uq, True
        for l in range(Lf):
            qn = qn + e_ * (Minv @ pn)
            (Un, (chi2n, cn)), gn = vg(jnp.asarray(qn, jnp.float32))
            Un, gn = float(Un), onp.asarray(gn, float)
            if not (onp.isfinite(Un) and onp.all(onp.isfinite(gn))) or float(cn) > 0.9:
                ok = False; break
            pn = pn - (e_ if l < Lf - 1 else 0.5 * e_) * gn
        dH = (Un + 0.5 * pn @ Minv @ pn) - (Uq + K0) if ok else float("inf")
        a = ok and (dH < 0 or rng.random() < math.exp(-dH))
        if a:
            q, Uq, gq, chi2q = qn, Un, gn, chi2n
        acc.append(bool(a)); dHs.append(float(dH)); samples.append(q.copy()); Us.append(Uq)
        if len(samples) <= nwarm:                                             # warm-up step-size adaptation
            ra = onp.mean(acc[-5:])
            eps *= 1.15 if ra > 0.85 else (0.8 if ra < 0.6 else 1.0)
        t_it = time.time() - t0
        th = theta_phys(q)
        log(f"[hmc {len(samples):4d}] {'acc' if a else 'rej'} dH {dH:+.3f} U {Uq:.2f} eps {eps:.3f} acc(20) {onp.mean(acc[-20:]):.2f} | "
            + " ".join(f"{k}={v:.3g}" for k, v in th.items()) + f" | {t_it:.0f} s")
        onp.savez(stf + ".tmp.npz", q=q, M=Mmat, eps=eps, samples=onp.array(samples), U=onp.array(Us), acc=onp.array(acc),
                  dH=onp.array(dHs), q_map=q_map)
        os.replace(stf + ".tmp.npz", stf)
        summarise(tag, suite, lik, n, steps, samples, acc, dHs, q_map, Mmat, info, chi2q, nwarm)


def summarise(tag, suite, lik, n, steps, samples, acc, dHs, q_map, Mmat, info, chi2, nwarm, H_raw=None):
    Q = onp.array(samples)
    post = Q[nwarm:] if len(Q) > nwarm + 5 else Q
    TH = onp.array([[theta_phys(q)[k] for k in FIT] for q in post])
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    lp = [k for k in FIT]
    rec[tag] = dict(suite=suite, lik=lik, n=n, steps=steps, n_samples=len(Q), n_warm=nwarm, acc=float(onp.mean(acc[nwarm:] or acc)),
                    map=theta_phys(q_map), laplace_sigma_q=dict(zip(lp, onp.sqrt(onp.diag(onp.linalg.inv(Mmat))).tolist())),
                    post_mean_q=dict(zip(lp, post.mean(0).tolist())), post_sd_q=dict(zip(lp, post.std(0).tolist())),
                    post_median_theta=dict(zip(lp, onp.median(TH, 0).tolist())),
                    post_p16_theta=dict(zip(lp, onp.percentile(TH, 16, 0).tolist())),
                    post_p84_theta=dict(zip(lp, onp.percentile(TH, 84, 0).tolist())),
                    chi2_last={k: float(v) for k, v in chi2.items()}, info=info, params=lp, q_map=list(map(float, q_map)),
                    mass=onp.asarray(Mmat).tolist(), hessian_raw=None if H_raw is None else onp.asarray(H_raw).tolist(),
                    prior_mu=prior_spec()[0].tolist(), prior_sd=prior_spec()[1].tolist(),
                    samples_q=onp.asarray(samples).tolist(), bound=BOUND)
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2] if len(a) > 2 else f"{a[0]}_{a[1]}")
