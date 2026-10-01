"""GRAVITY_SPLIT_SOLVER.md G0 -- audit of the production damped-wave solver W. No changes to W.

Production configuration (the N3 benchmark / `investigations/fftfree_ic_production_bench.py`, i.e.
`hyppm.chunked.run_chunk` at 1 Gpc/h core, 512^3, buffer 26 cells): a_ini = 0.01 -> 1, N_P = 8,
cs = 1, dx = 1.953125, tau = 2 cs k_min with k_min = sqrt(3) pi / ((NL + 1) dx) the chunk's own
lowest Dirichlet mode (Option A), per-step substeps m_n = min(m_CFL, ceil(3.5 / (tau deta / 2)))
(3.5 e-folds), warm start carried across steps and rescaled by D(a_{n+1})/D(a_n)
("growth_scaled", run_chunk's default).

1. Plane-wave response <R_W(k)> -- EXACT, no grid: on a periodic mesh a plane wave is an eigenmode
   of W's translation-invariant update, so the response is the damped-leapfrog recursion for one
   mode with eigenvalue lambda = sum_i (4/dx^2) sin^2(k_i dx / 2) (the 7-point Laplacian of
   `operators.apply_laplacian`), steady state -s/lambda. Directions: 400 Fibonacci points (no
   sub-cell offset dependence: translation invariant). Reported per step, for
     * cold start (phi = phi_prev = 0 each step),
     * the production warm start: exact solve at a_ini, the step-n source proportional to
       D_n + ddrift1_n (the drift midpoint: x_mid = x + ddrift1 pi, pi = dx/dD in the linear regime),
       carry rescaled by D(a_{n+1})/D(a_n) (run_chunk) or unmodified (run_no_split).
   Coherent error = mean over directions of R/T - 1; incoherent = RMS over directions of the rest.
   T here is the converged discrete operator (-1/lambda): this isolates the RELAXATION error. The
   discretisation error of the 7-point operator itself (lambda vs k^2) is reported separately.
2. Growth amplification of a coherent error (spec sec 2.5), with the ACTUAL LambdaCDM growth ODE:
   delta'' + (2 + dlnH/dlna) delta' = 1.5 Om(a) (1 + eps) delta in ln a, eps applied over
   a_ini -> 1; dP/P = 2 dD/D. Per unit eps, and for the measured step-weighted eps(k).
3. c_solve: forward and adjoint wall time of one BullFrog step's field solve (driver.field_subcycle,
   m = the production mean) at the production chunk size NL = 564, float32, A100.
4. Buffer factor of the production chunk, and of the 4.1x configuration the spec quotes.
5. History dependence (report, do not fix): answered from the code (see the results file).

    CUDA_VISIBLE_DEVICES=0 python investigations/gravity_split_g0.py
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from hyppm import driver  # noqa: E402
from hyppm.ic import gauss_fit as gf  # noqa: E402
from hyppm.inference import heft_common as hc  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
BOX, RES, BUF = 1000.0, 512, 26
DX = BOX / RES
NL = RES + 2 * BUF
A_INI, A_END, CS, N_P = 0.01, 1.0, 1.0, 8
EFOLDS = 3.5
WARM_STEP0 = 500          # the bench's run_chunk(warmstart_step0=500): extra substeps on step 0 only


def schedule():
    cosmo = hc.build_cosmo()
    sched = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    tau = float(2.0 * CS * k_min)
    m_cfl, deta = driver.subcycle_counts(cosmo, sched["all_a"], DX, CS)
    m = [min(int(mf), max(4, int(onp.ceil(EFOLDS / (tau * float(dv) / 2.0))))) for mf, dv in zip(m_cfl, deta)]
    # subcycle_counts returns the SUBSTEP length (the CFL deta, ~dx/(sqrt 3 cs) x safety) and the
    # CFL count m_cfl = Delta eta_step / deta; Option A runs m <= m_cfl substeps of that same length,
    # i.e. it truncates the elapsed field time per step to a fixed damping budget
    dsub = [float(dv) for dv in deta]
    step_eta = [float(dv) * mf for dv, mf in zip(deta, m_cfl)]
    return cosmo, sched, tau, [int(v) for v in m_cfl], m, dsub, step_eta


def lam_disc(kvec):
    return (4.0 / DX ** 2) * onp.sum(onp.sin(kvec * DX / 2) ** 2, axis=-1)


def recursion(lam, s, phi, phi_prev, dsub, tau, m):
    """m damped-leapfrog substeps for one mode (vectorised over lam), hyperbolic.step_no_projection."""
    a = 1.0 + 0.5 * tau * dsub
    b = 1.0 - 0.5 * tau * dsub
    c2 = CS ** 2 * dsub ** 2
    for _ in range(m):
        nxt = (2.0 * phi - b * phi_prev + c2 * (-lam * phi - s)) / a
        phi_prev, phi = phi, nxt
    return phi, phi_prev


def response(sched, tau, m, dsub, cosmo, kmag, dirs):
    kv = kmag[:, None, None] * dirs[None]
    lam = lam_disc(kv)                                             # (nk, ndir)
    D = sched["all_D"]
    src = onp.array([D[n] + sched["ddrift1"][n] for n in range(N_P)])   # linear source per step
    out = {}
    for mode in ("cold", "warm_growth_scaled", "warm_unmodified"):
        R = []
        phi = -src[0] / lam * (D[0] / src[0])       # exact solve of the a_ini field (FFT init)
        phi_prev = phi.copy()
        for n in range(N_P):
            s = src[n]
            if mode == "cold":
                p0, pp0 = onp.zeros_like(lam), onp.zeros_like(lam)
            else:
                p0, pp0 = phi, phi_prev
                if mode == "warm_growth_scaled":
                    g = float(cosmo.Dplus(sched["all_a"][n + 1]) / cosmo.Dplus(sched["all_a"][n]))
                    p0, pp0 = p0 * g, pp0 * g
            phi, phi_prev = recursion(lam, s, p0, pp0, dsub[n], tau, m[n] + (WARM_STEP0 if n == 0 else 0))
            R.append(phi / (-s / lam))
        R = onp.array(R)                                           # (N_P, nk, ndir)
        out[mode] = dict(coherent=(R.mean(-1) - 1), incoherent=R.std(-1))
    return out, lam


def growth_amp(cosmo, eps):
    """dD/D at a = 1 for a coherent fractional force error eps (applied a_ini -> 1), LambdaCDM."""
    from scipy.integrate import solve_ivp
    Om0 = float(hc.QUIJOTE_COSMO_KWARGS.get("Omega_c", 0.2685) + hc.QUIJOTE_COSMO_KWARGS.get("Omega_b", 0.049))

    def rhs(lna, y, e):
        a = onp.exp(lna)
        E2 = Om0 / a ** 3 + (1 - Om0)
        Om = Om0 / a ** 3 / E2
        dlnH = -1.5 * Om0 / a ** 3 / E2
        d, dd = y
        return [dd, -(2 + dlnH) * dd + 1.5 * Om * (1 + e) * d]
    a0 = A_INI
    y0 = [a0, a0]                                   # growing mode, EdS-like at a_ini
    sol = lambda e: solve_ivp(rhs, [onp.log(a0), 0.0], y0, args=(e,), rtol=1e-10, atol=1e-12).y[0, -1]
    base = sol(0.0)
    return float((sol(eps) - base) / base), Om0


def growth_piecewise(eps_steps, a_nodes):
    """dD/D at a = 1 with the force error eps_n applied during step n (a_nodes[n] -> a_nodes[n+1])."""
    from scipy.integrate import solve_ivp
    Om0 = float(hc.QUIJOTE_COSMO_KWARGS["Omega_c"] + hc.QUIJOTE_COSMO_KWARGS["Omega_b"])

    def rhs(lna, y, eps):
        a = onp.exp(lna)
        E2 = Om0 / a ** 3 + (1 - Om0)
        Om, dlnH = Om0 / a ** 3 / E2, -1.5 * Om0 / a ** 3 / E2
        n = min(int(onp.searchsorted(a_nodes, a, side="right")) - 1, len(eps) - 1)
        return [y[1], -(2 + dlnH) * y[1] + 1.5 * Om * (1 + eps[max(n, 0)]) * y[0]]

    def run(eps):
        return solve_ivp(rhs, [onp.log(a_nodes[0]), 0.0], [a_nodes[0], a_nodes[0]], args=(eps,),
                         rtol=1e-10, atol=1e-13, max_step=0.05).y[0, -1]
    return float(run(onp.asarray(eps_steps)) / run(onp.zeros(len(eps_steps))) - 1)


def c_solve():
    """Forward and adjoint wall time of one production field solve at NL^3, float32."""
    rng = jax.random.PRNGKey(0)
    d = jax.random.normal(rng, (NL,) * 3, jnp.float32)
    phi = jnp.zeros_like(d)
    cosmo, sched, tau, m_cfl, m, dsub, deta = schedule()
    mm = int(round(onp.mean(m)))
    ds = float(onp.mean(dsub))
    f = jax.jit(lambda s, p: driver.field_subcycle(p, p, s, DX, ds, CS, tau, mm)[0])
    g = jax.jit(jax.grad(lambda s, p: jnp.sum(f(s, p) * s)))

    def t(fn):
        jax.block_until_ready(fn(d, phi))
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(d, phi))
            ts.append(time.perf_counter() - t0)
        return float(onp.median(ts))
    return dict(m_per_step=mm, forward_s=t(f), grad_s=t(g), NL=NL, dtype="f32")


def main():
    cosmo, sched, tau, m_cfl, m, dsub, deta = schedule()
    print(f"W production: tau = {tau:.3e} (2 cs k_min, k_min = {tau / 2:.3e}), N_P {N_P}, substeps "
          f"{sum(m)} (CFL {sum(m_cfl)})", flush=True)
    for n in range(N_P):
        print(f"  step {n}: a {sched['all_a'][n]:.4f}->{sched['all_a'][n + 1]:.4f}, step Delta eta {deta[n]:.0f}, "
              f"substep {dsub[n]:.3f}, m {m[n]} (CFL {m_cfl[n]}), damping e-folds {tau * dsub[n] * m[n] / 2:.2f}",
              flush=True)
    kmag = onp.geomspace(2 * onp.pi / 1000, onp.pi / DX, 60)
    dirs = gf.fibonacci_dirs(400)
    resp, lam = response(sched, tau, m, dsub, cosmo, kmag, dirs)
    disc = (lam / kmag[:, None] ** 2)                                # 7-pt symbol vs k^2
    rows = []
    for i, k in enumerate(kmag):
        row = dict(k=float(k), disc_coherent=float(disc[i].mean() - 1), disc_incoherent=float(disc[i].std()))
        for mode, r in resp.items():
            row[mode] = dict(coherent=[float(v) for v in r["coherent"][:, i]],
                             incoherent=[float(v) for v in r["incoherent"][:, i]])
        rows.append(row)
    print("\n<R_W(k)>/T - 1 (relaxation only; T = converged 7-point operator), per step, coherent:")
    for mode in resp:
        print(f"  {mode}:")
        for i in range(0, len(kmag), 6):
            c = resp[mode]["coherent"][:, i]
            print(f"    k {kmag[i]:.4f}: " + " ".join(f"{v:+.1e}" for v in c) +
                  f" | incoherent max {resp[mode]['incoherent'][:, i].max():.1e}", flush=True)
    # growth amplification
    amp, Om0 = growth_amp(cosmo, 1e-3)
    dPP_per_eps = 2 * amp / 1e-3
    print(f"\ngrowth amplification (LambdaCDM, Om0 {Om0:.4f}, a_ini {A_INI}): dP/P = {dPP_per_eps:.2f} eps "
          f"(spec sec 2.5 EdS estimate: 4.7)", flush=True)
    # step-weighted eps: each step's kick carries the force of that step; weight by the fraction of
    # the growth each step contributes (Delta D)
    wD = onp.diff(sched["all_D"])
    wD = wD / wD.sum()
    pred = {}
    for mode in resp:
        eps_k = (wD[:, None] * resp[mode]["coherent"]).sum(0)
        pred[mode] = dict(eps_weighted=[float(v) for v in eps_k],
                          dP_over_P=[float(dPP_per_eps * v) for v in eps_k])
        sel = kmag < 0.1
        print(f"  {mode}: step-weighted coherent eps at k < 0.1: min {eps_k[sel].min():+.2e} max "
              f"{eps_k[sel].max():+.2e} -> predicted dP/P {dPP_per_eps * eps_k[sel].min():+.2e} .. "
              f"{dPP_per_eps * eps_k[sel].max():+.2e}", flush=True)
    # exact piecewise-in-time amplification (P8 attribution): the ODE with eps_n during step n
    print("  piecewise growth ODE (eps_n during step n), predicted dP/P at k < 0.1:", flush=True)
    for mode in resp:
        dpp = [2 * growth_piecewise(resp[mode]["coherent"][:, i], sched["all_a"]) for i in range(len(kmag))]
        pred[mode]["dP_over_P_piecewise"] = dpp
        sel = onp.where(kmag < 0.1)[0]
        print(f"    {mode}: " + " ".join(f"k {kmag[i]:.3f}:{dpp[i]:+.1e}" for i in sel[::4]), flush=True)
    cs_ = c_solve()
    print(f"\nc_solve (one step's field solve, NL = {NL}^3 f32, m = {cs_['m_per_step']}): forward "
          f"{cs_['forward_s']:.3f} s, forward+adjoint {cs_['grad_s']:.3f} s", flush=True)
    buf = dict(production=dict(core=RES, buffer_cells=BUF, factor=(NL / RES) ** 3),
               spec_quoted_4p1=dict(core_mpc=500.0, buffer_mpc=150.0, factor=((500 + 300) / 500) ** 3))
    print(f"buffer factor: production {(NL / RES) ** 3:.2f} (1 Gpc/h core, 50.8 Mpc/h buffer); the spec's "
          f"4.1 = (800/500)^3 (500 Mpc/h core, 150 Mpc/h buffer)", flush=True)
    out = dict(config=dict(box=BOX, res=RES, buffer=BUF, NL=NL, a_ini=A_INI, N_P=N_P, cs=CS, tau=tau,
                           efolds=EFOLDS, m=m, m_cfl=m_cfl, deta=deta),
               response=rows, growth=dict(dP_over_P_per_eps=dPP_per_eps, Om0=Om0), prediction=pred,
               c_solve=cs_, buffer=buf)
    os.makedirs(f"{REPO}/results", exist_ok=True)
    with open(f"{REPO}/results/g0_audit.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
