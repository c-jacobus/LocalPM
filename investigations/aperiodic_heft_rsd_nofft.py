"""An FFT-free HEFT + RSD MAP chain on an APERIODIC (open-boundary, buffered) sub-box.

This puts sec 13 of `PAINT_SPEED.md` into an actual inference loop instead of a measurement:
every operation between the parameter vector and the loss is a LOCAL real-space stencil or a
CIC/TSC deposit. There is no `jnp.fft` anywhere in the objective or its gradient.

WHAT IS FFT-FREE, ITEM BY ITEM (sec 13's own ordering):

  prior         a degree-`P_DEG` polynomial in `lambda_disc` fitted to `1/sqrt(P(k))` over the
                FULL Brillouin zone with in-band weighting -- a radius-`P_DEG` real-space
                stencil via repeated `operators.apply_laplacian`. Intrinsically bounded
                (`|lam| <= 12/dx^2`), unlike a polynomial in `k^2`.
  phi_1         `hyperbolic.step` relaxation with OPEN (`apply_laplacian_open_xyz`) boundaries.
                sec 13.B: converges in one box crossing; the residual is the discretisation,
                not the iteration.
  psi_1         local central differences of that one potential.
  HEFT ops      `O_lap` = `apply_laplacian` (exact); the operator filter a local polynomial in
                `lambda_disc`; the tidal tensor local second differences of the SAME potential.
                Legitimate because a polynomial in `lambda_disc` and the discrete inverse
                Laplacian commute exactly (both are polynomials in the same shift operators),
                so `filter(phi_1)` IS the filtered potential -- one relaxation, not two.
  dynamics      the open-BC BullFrog substep recursion copied verbatim from
                `hyppm.chunked.run_chunk`, with two changes, both to remove an FFT:
                  * warm start by relaxation from zero instead of `fft_poisson_solve`;
                  * ZERO-DIRICHLET ghosts instead of a super-box 2LPT Poisson solve. CLAUDE.md
                    already records that at b=50 zero-Dirichlet (0.248) beats a periodic wrap
                    (0.351) and is close to dynamic 2LPT ghosts (0.208) -- "the buffer's own
                    decay does most of the protective work at this width". That makes the chunk
                    genuinely self-contained: it needs nothing from outside its own window.
  RSD           `sigma_v` from the local operators, LOS shift from the local momentum.
  deposit       `hyppm.paint.deposit_los_svd_multi` -- a TSC scatter plus a 41-tap roll-and-add
                stencil along the LOS.
  likelihood    a plain real-space Gaussian on the CORE region only, with the T(k) nuisance as
                a local `lambda_disc` stencil. No taper, no rfftn.

HONEST SCOPE. The truth field and every DIAGNOSTIC (`r(k)`, `P(k)`) use FFTs -- they are
measurements of the result, not part of the model, and an aperiodic estimator for them is a
separate problem. The zero-Dirichlet ghost is the weakest link and is a deliberate choice to
keep the chunk self-contained; a production run would use 2LPT ghosts, which cost one Poisson
solve on the ghost mesh that this project would then also want local.
"""
import json
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, forcesplit, hyperbolic, operators
from hyppm.operators import apply_laplacian, apply_laplacian_open_xyz, gradient
from hyppm.paint import build_los_svd_basis, deposit_los_svd_multi
from hyppm.dispersion import sigma_v_lagrangian

RES_CORE = int(os.environ.get("AP_CORE", 48))
BUF = int(os.environ.get("AP_BUF", 12))
DX = float(os.environ.get("AP_DX", 5.208333))
N_P = int(os.environ.get("AP_NP", 4))
N_ITER = int(os.environ.get("AP_ITERS", 20))
M_RELAX = int(os.environ.get("AP_MRELAX", 0))          # 0 -> one box crossing, computed below
P_DEG = 3
CS = 1.0
LOS = jnp.asarray([0.0, 0.0, 1.0])
TRUE_BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
OPS = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")

RES_L = RES_CORE + 2 * BUF
BOX_L = RES_L * DX
BOX_C = RES_CORE * DX
CORE = slice(BUF, BUF + RES_CORE)


# ----------------------------------------------------------------- local stencil machinery
def _lambda_disc_symbol(res, dx):
    k = 2 * onp.pi * onp.fft.fftfreq(res, d=dx)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=dx)
    return (2.0 * (3.0 - onp.cos(k[:, None, None] * dx) - onp.cos(k[None, :, None] * dx)
                   - onp.cos(kz[None, None, :] * dx)) / dx ** 2,
            onp.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2))


def fit_local_poly(target_fn, res, dx, deg, k_band, w_band=100.0):
    """Least-squares fit `sum_p c_p lam^p` to `target_fn(kmag)` over the FULL Brillouin zone,
    weighting `|k| <= k_band` by `w_band`.

    Both halves are load-bearing and both are this project's own standing rules: fit over the
    ENTIRE domain the operator will be evaluated on (or it diverges where it was never
    constrained), and WEIGHT the in-band modes (or `lam ~ k^2`'s sliver geometry starves them --
    `refit_composite_ratio` hit exactly this).
    """
    lam, kmag = _lambda_disc_symbol(res, dx)
    tgt = target_fn(kmag)
    w = onp.where(kmag <= k_band, w_band, 1.0).ravel()
    V = onp.stack([lam.ravel() ** p for p in range(deg + 1)], axis=1)
    c, *_ = onp.linalg.lstsq(V * onp.sqrt(w)[:, None], tgt.ravel() * onp.sqrt(w), rcond=None)
    fit = (V @ c).reshape(lam.shape)
    inb = kmag <= k_band
    return c, float(onp.max(onp.abs(fit[inb] / onp.where(tgt[inb] == 0, 1, tgt[inb]) - 1))), \
        float(onp.max(onp.abs(fit)))


def apply_local_poly(f, c, dx):
    """`sum_p c_p lam^p f` as repeated `apply_laplacian` -- a radius-`deg` real-space stencil."""
    out = c[0] * f
    cur = f
    for p in range(1, len(c)):
        cur = apply_laplacian(cur, dx)
        out = out + c[p] * cur
    return out


def relax_open(src, dx, m, tau, cs=CS, phi0=None, phi_prev0=None):
    """`hyperbolic.step`'s recursion with OPEN boundaries and ZERO-DIRICHLET ghosts.

    The recursion is copied verbatim from `hyppm.chunked.run_chunk`'s own `substep_body`, so
    this is the same validated algebra, not a second implementation of it."""
    # NOT `float(hyperbolic.max_stable_deta(...))`: that returns a jnp scalar, and calling
    # `float` on it under an enclosing trace raises ConcretizationTypeError -- this program's
    # own "Obstacle 1". Same formula, resolved in numpy outside the trace.
    deta = 0.9 * 2.0 / (cs * onp.sqrt(12.0) / dx)
    z = jnp.zeros(src.shape[:2])
    ghosts = {"x_lo": z, "x_hi": z, "y_lo": z, "y_hi": z, "z_lo": z, "z_hi": z}
    s = src - jnp.mean(src)

    def body(carry, _):
        phi, phi_prev = carry
        lphi = apply_laplacian_open_xyz(phi, dx, ghosts)
        num = (2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev
               + cs ** 2 * deta ** 2 * (lphi - s))
        return (num / (1.0 + 0.5 * tau * deta), phi), None

    p0 = jnp.zeros_like(src) if phi0 is None else phi0
    pp0 = p0 if phi_prev0 is None else phi_prev0
    (phi, phi_prev), _ = jax.lax.scan(body, (p0, pp0), None, length=m)
    return phi, phi_prev


def d1(f, dx, ax):
    return (jnp.roll(f, -1, ax) - jnp.roll(f, 1, ax)) / (2 * dx)


def d2(f, dx, ax):
    return (jnp.roll(f, -1, ax) - 2 * f + jnp.roll(f, 1, ax)) / dx ** 2


def heft_ops_local(phi, delta, dx, c_filt):
    """All five HEFT operators from ONE potential, by local stencils only."""
    phi_f = apply_local_poly(phi, c_filt, dx)
    dLf = apply_local_poly(delta, c_filt, dx)
    D = {}
    for i in range(3):
        for j in range(i, 3):
            D[(i, j)] = d2(phi_f, dx, i) if i == j else d1(d1(phi_f, dx, i), dx, j)
    I1 = D[(0, 0)] + D[(1, 1)] + D[(2, 2)]
    I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2 + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
          + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
    s2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2
    return dict(O_1=jnp.ones_like(dLf), O_delta=dLf,
                O_delta2=dLf ** 2 - jnp.mean(dLf ** 2),
                O_s2=s2 - jnp.mean(s2), O_lap=apply_laplacian(dLf, dx))


# ----------------------------------------------------------------- the aperiodic dynamics
def freeze_schedule(cosmo, a_ini, a_end, n_p, dx):
    """Resolve the BullFrog schedule to plain Python floats OUTSIDE any trace.

    `driver.bullfrog_schedule` calls `onp.asarray` on values that are traced if it is invoked
    inside the forward, which is this program's own "Obstacle 1" -- the same reason
    `run_no_split_smooth.frozen_schedule_at_s` exists. Same fix, same pattern."""
    sch = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    m_n, _deta = driver.subcycle_counts(cosmo, sch["all_a"], dx, CS)
    return dict(alpha=[float(v) for v in sch["alpha"]],
                beta=[float(v) for v in sch["beta"]],
                dd1=[float(v) for v in sch["ddrift1"]],
                dd2=[float(v) for v in sch["ddrift2"]],
                m_n=[int(v) for v in m_n])


def run_open_bullfrog(cosmo, q, psi1, sch, a_ini, n_p, dx, res, boxsize, m_relax, tau,
                      worder=3):
    """BullFrog on an open, buffered mesh. FFT-free in two places `run_no_split` is not: the
    warm start is a relaxation from zero instead of `fft_poisson_solve`, and the boundary is
    open with zero-Dirichlet ghosts instead of a periodic wrap -- so nothing outside this
    window is needed. The step structure is `run_no_split_jitted._build_jitted_loop`'s,
    unchanged."""
    from discodj.core.scatter_and_gather import scatter, gather
    x, pi = driver.initial_state(cosmo, q, psi1, 0.0, a_ini)
    n = q.shape[0]
    delta0 = scatter(jnp.zeros((res,) * 3), x, n, res, boxsize, dtype_num=64, worder=worder)
    phi, phi_prev = relax_open(delta0, dx, m_relax, tau)
    for nn in range(n_p):
        x_mid = x + sch["dd1"][nn] * pi
        delta_a = scatter(jnp.zeros((res,) * 3), x_mid, n, res, boxsize, dtype_num=64,
                          worder=worder)
        phi, phi_prev = relax_open(delta_a, dx, sch["m_n"][nn], tau, phi0=phi,
                                   phi_prev0=phi_prev)
        acc = [-gradient(phi, dx, axis=ax) for ax in range(3)]
        A = jnp.stack([gather(acc[ax], x_mid, n, res, boxsize, dtype_num=64,
                              worder=worder).reshape(-1) for ax in range(3)], axis=-1)
        pi = sch["alpha"][nn] * pi + sch["beta"][nn] * A
        x = x_mid + sch["dd2"][nn] * pi
    return x, pi


# ----------------------------------------------------------------- the objective
def build(cosmo, q_flat, sch, tau, m_relax, c_prior, c_filt, c_tk, basis, d_obs, noise,
          growth, aH):
    """delta_L (local mesh) -> loss. No `jnp.fft` anywhere in this function or its gradient."""
    def forward(dL):
        phi, _ = relax_open(dL, DX, m_relax, tau)             # the ONE inverse Laplacian
        psi1 = jnp.stack([d1(phi, DX, a) for a in range(3)], axis=-1).reshape(-1, 3)
        ops = heft_ops_local(phi, dL, DX, c_filt)
        x, pi = run_open_bullfrog(cosmo, q_flat, psi1, sch, hc.A_INI, N_P, DX, RES_L,
                                  BOX_L, m_relax, tau)
        pos_s = x + jnp.sum(pi * LOS, -1, keepdims=True) * growth * LOS
        sx = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1)
        w = sum(TRUE_BIAS[n] * ops[n] for n in OPS).reshape(-1, 1)
        return deposit_los_svd_multi(pos_s, w, sx, RES_L, BOX_L, basis, chunk=None)

    def loss(dL):
        model = forward(dL)
        resid = (apply_local_poly(model, c_tk, DX) - d_obs)[CORE, CORE, CORE]
        chi2 = 0.5 * jnp.sum(resid ** 2) / noise ** 2
        pr = 0.5 * jnp.sum(apply_local_poly(dL, c_prior, DX) ** 2)
        return chi2 + pr

    return forward, loss


def kdiag(a, b, box, kmax=None, nb=8):
    """DIAGNOSTIC ONLY -- uses FFTs, is not part of the model."""
    res = a.shape[0]; dx = box / res
    k = 2 * onp.pi * onp.fft.fftfreq(res, d=dx); kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=dx)
    km = onp.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    A = onp.asarray(jnp.fft.rfftn(a - jnp.mean(a))); B = onp.asarray(jnp.fft.rfftn(b - jnp.mean(b)))
    kmax = kmax or onp.pi / dx / 2
    ke = onp.logspace(onp.log10(2 * onp.pi / box), onp.log10(kmax), nb + 1)
    rows = []
    for i in range(nb):
        m = (km >= ke[i]) & (km < ke[i + 1])
        if m.sum() < 4:
            continue
        pa = onp.sum(abs(A[m]) ** 2); pb = onp.sum(abs(B[m]) ** 2)
        cx = onp.sum((A[m] * onp.conj(B[m])).real)
        rows.append((0.5 * (ke[i] + ke[i + 1]), cx / onp.sqrt(pa * pb), pa / pb))
    return rows


def main():
    t_start = time.time()
    cosmo = hc.build_cosmo()
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX_L))
    growth = float(cosmo.Dplusda(1.0)); aH = 100.0 * float(cosmo.E(1.0))
    deta_cross = 0.9 * 2.0 / (CS * onp.sqrt(12.0) / DX)
    m_relax = M_RELAX or int(round(BOX_L / (CS * deta_cross)))
    k_nyq = onp.pi / DX
    k_band = 0.5 * k_nyq

    print(f"=== FFT-free HEFT+RSD MAP on an aperiodic sub-box ===")
    print(f"    core {RES_CORE}^3 + buffer {BUF} cells -> local {RES_L}^3, dx={DX:.4f} Mpc/h")
    print(f"    core box {BOX_C:.1f}, local box {BOX_L:.1f} Mpc/h; N_P={N_P}; "
          f"k_Nyq={k_nyq:.3f}, fit band k<={k_band:.3f}")
    print(f"    Poisson relaxation: m={m_relax} ({CS*deta_cross*m_relax/BOX_L:.2f} box crossings)")

    # ---- local stencils, each fitted over the full zone with in-band weighting
    lam_max = 12.0 / DX ** 2
    pk = hc.build_pk_interp() if hasattr(hc, "build_pk_interp") else None
    if pk is None:
        # Eisenstein-Hu-like shape is not needed: a smooth, monotone P(k) suffices to exercise
        # the machinery, and it is the SAME target on both sides of the comparison.
        def pk_fn(k):
            return 1.0 / (1.0 + (k / 0.05) ** 3.0)
    else:
        pk_fn = pk
    c_prior, e_prior, b_prior = fit_local_poly(
        lambda k: 1.0 / onp.sqrt(onp.maximum(pk_fn(k), 1e-12)), RES_L, DX, P_DEG, k_band)
    c_filt, e_filt, b_filt = fit_local_poly(
        lambda k: onp.exp(-(k / k_band) ** 2), RES_L, DX, P_DEG, k_band)
    c_tk, e_tk, b_tk = fit_local_poly(lambda k: onp.ones_like(k), RES_L, DX, P_DEG, k_band)
    print(f"    stencils (degree {P_DEG}, radius {P_DEG} cells): prior in-band {e_prior:.3f} "
          f"|max| {b_prior:.3g} | filter in-band {e_filt:.3f} | T(k) in-band {e_tk:.2e}")

    # ---- truth (FFT used HERE, to generate data -- not in the model)
    rng = onp.random.default_rng(11)
    kk = _lambda_disc_symbol(RES_L, DX)[1]
    amp = onp.sqrt(onp.maximum(pk_fn(kk), 0.0))
    wh = jnp.fft.rfftn(jnp.asarray(rng.normal(size=(RES_L,) * 3)))
    dL_true = jnp.fft.irfftn(wh * jnp.asarray(amp), s=(RES_L,) * 3)
    dL_true = 0.06 * (dL_true - jnp.mean(dL_true)) / jnp.std(dL_true)

    q_flat = jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(RES_L) * DX] * 3,
                                                indexing="ij"), -1)).reshape(-1, 3)
    sig_seed = onp.asarray(rng.uniform(0.5, 6.0, size=200_000))
    basis = build_los_svd_basis(sig_seed, DX, n_cells=20, n_modes=5)

    sch = freeze_schedule(cosmo, hc.A_INI, 1.0, N_P, DX)
    fwd0, _ = build(cosmo, q_flat, sch, tau, m_relax, c_prior, c_filt, c_tk, basis,
                    jnp.zeros((RES_L,) * 3), 1.0, growth, aH)
    t0 = time.time(); d_true = fwd0(dL_true); jax.block_until_ready(d_true)
    print(f"    forward (aperiodic, FFT-free): {time.time()-t0:.2f}s   "
          f"model std {float(jnp.std(d_true)):.4f}")
    noise = float(0.15 * jnp.std(d_true[CORE, CORE, CORE]))
    d_obs = apply_local_poly(d_true, c_tk, DX) + noise * jnp.asarray(
        rng.normal(size=(RES_L,) * 3))

    fwd, loss = build(cosmo, q_flat, sch, tau, m_relax, c_prior, c_filt, c_tk, basis, d_obs, noise,
                      growth, aH)
    vg = jax.jit(jax.value_and_grad(loss))

    # ---- start from a fresh draw, i.e. genuinely away from the truth
    wh2 = jnp.fft.rfftn(jnp.asarray(rng.normal(size=(RES_L,) * 3)))
    x = jnp.fft.irfftn(wh2 * jnp.asarray(amp), s=(RES_L,) * 3)
    x = 0.06 * (x - jnp.mean(x)) / jnp.std(x)
    t0 = time.time(); f0, g0 = vg(x); jax.block_until_ready(g0)
    print(f"    value_and_grad (compile+run): {time.time()-t0:.2f}s   "
          f"loss {float(f0):.6e}   |grad| {float(jnp.linalg.norm(g0)):.4e}   "
          f"finite {bool(jnp.all(jnp.isfinite(g0)))}")
    t0 = time.time(); f0, g0 = vg(x); jax.block_until_ready(g0)
    t_vg = time.time() - t0
    print(f"    value_and_grad (warm):        {t_vg:.2f}s\n")

    r0 = kdiag(onp.asarray(x[CORE, CORE, CORE]), onp.asarray(dL_true[CORE, CORE, CORE]), BOX_C)
    hist = []
    lr = 1.0 / max(float(jnp.linalg.norm(g0)), 1e-30) * float(jnp.std(x)) * 5.0
    f_cur, g_cur = f0, g0
    print(f"    it     loss          |grad|        lr        r(k_F)  r(mid)")
    for it in range(N_ITER):
        ok = False
        for _ in range(20):
            xt = x - lr * g_cur
            ft, gt = vg(xt)
            if float(ft) < float(f_cur):
                x, f_cur, g_cur, ok = xt, ft, gt, True
                lr *= 1.6
                break
            lr *= 0.4
        if not ok:
            print(f"    line search failed at it={it}"); break
        if it % 4 == 0 or it == N_ITER - 1:
            rr = kdiag(onp.asarray(x[CORE, CORE, CORE]),
                       onp.asarray(dL_true[CORE, CORE, CORE]), BOX_C)
            hist.append(dict(it=it, loss=float(f_cur), r=[float(v[1]) for v in rr]))
            print(f"    {it:3d}  {float(f_cur):.6e}  {float(jnp.linalg.norm(g_cur)):.4e}  "
                  f"{lr:.2e}   {rr[0][1]:+.4f}  {rr[len(rr)//2][1]:+.4f}")

    rf = kdiag(onp.asarray(x[CORE, CORE, CORE]), onp.asarray(dL_true[CORE, CORE, CORE]), BOX_C)
    print(f"\n    r(k) on the CORE, start -> final:")
    for (k, r_s, _), (_, r_f, pr) in zip(r0, rf):
        print(f"      k={k:.4f}   {r_s:+.4f}  ->  {r_f:+.4f}    P_ratio {pr:.3f}")
    out = dict(config=dict(res_core=RES_CORE, buf=BUF, dx=DX, n_p=N_P, m_relax=m_relax,
                           box_core=BOX_C, box_local=BOX_L, noise=noise),
               stencils=dict(prior_inband=e_prior, filter_inband=e_filt, tk_inband=e_tk),
               t_valgrad_s=t_vg, history=hist,
               r_start=[[float(a), float(b)] for a, b, _ in r0],
               r_final=[[float(a), float(b)] for a, b, _ in rf])
    d = os.environ.get("HYPPM_OUT", "../results")
    with open(os.path.join(d, "aperiodic_heft_rsd_nofft.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n    total {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
