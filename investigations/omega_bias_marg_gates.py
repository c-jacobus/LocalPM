"""SAMPLING_RESULTS 9.28: gates for the analytic HEFT bias marginalisation of omega_hmc_open.py (OM_BIAS_MARG=1).

Run with the chain's environment plus OM_BIAS_MARG=1 (split forward, HEFT, level-2 pyramid, exact FoG, float64):
    python omega_bias_marg_gates.py results/gate_omega_bias_marg_<tag>.json
Gates (each against an INDEPENDENT code path or identity, never the implementation against itself):
  J0  sum_i c_i G_i (the channels at the truth's coefficients) == galaxy() (the held-coefficient forward), roundoff
  J1a U_marg (jitted) == the marginal recomputed in numpy from (A, B, C) with slogdet / solve (algebra)
  J1b the Gaussian identity  -ln L_marg = min_c [ chi2(c)/2 + prior(c) ] + 0.5 ln det(I + S A), with chi2 evaluated by the ORIGINAL
      held-coefficient likelihood code (gpyr_proj_quad of sum_i c_i G_i - d) at the posterior mean -- a second code path
  J1c tight-prior limit at mu = truth: (numpy) marginal -> the held-coefficient chi2/2 at the truth's c, at rate O(sd^2)
  J1d flat-prior limit: marginal - 0.5 ln det S -> 0.5 (C - B^T A^-1 B) + 0.5 ln det A (Elsner 2.11), posterior mean -> profile
  G   dU/ds . v and dU/dOm (autodiff through the marginal) vs central differences
  J2  the c posterior at the TRUE phases and Omega_m contains the truth (n sigma per coefficient)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OM_BIAS_MARG"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv, OUT = sys.argv[:1], sys.argv[1]
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import omega_hmc_open as M  # noqa: E402

log = M.log
res = dict(config=dict(RES=M.RES, BOX=M.BOX, GPYR=M.GPYR, TRACER=M.TRACER, sd=M.BM_SD.tolist()))
t0 = time.time()
PO = M.Posterior()
res["config"].update(c_all=list(map(float, M.BM_C_ALL)), mu=list(map(float, M.BM_MU)))
om = M.OM_TRUE
s = PO.s_true
p = M.pack(om)
log(f"[gate] setup {time.time() - t0:.0f}s")
filt = p["sqrt_var"]               # at the truth's Omega_m the partial filter is S_fid itself (R = 1)
ninv = M.N_BAR * M.DX ** 3
c_all = onp.asarray(M.BM_C_ALL)              # the tracer's coefficients in channel order (HEFT 5 / S3 7)
FREE, FIX = M.BM_FREE, M.BM_FIX          # 9.29: held coefficients (OM_BM_FIX, default the constant) sit on the data side
c_true = c_all[FREE]; MU, SD = M.BM_MU[FREE], M.BM_SD[FREE]; K = len(FREE)
res["config"]["fixed"] = FIX

# ---- J0: channels reproduce the held forward
G = M.GALAXY_CH(s, filt, p["vfac"], p["tab"])
g_held = PO.galaxy(s, filt, p["vfac"], p["tab"])
g_ch = jnp.einsum("i,i...->...", jnp.asarray(c_all), G)
j0 = float(jnp.max(jnp.abs(g_ch - g_held)) / jnp.max(jnp.abs(g_held)))
log(f"[J0] max|sum c_i G_i - galaxy()| / max|galaxy()| = {j0:.2e}")
res["J0"] = dict(rel=j0, pass_=j0 < 1e-12)

# ---- normal equations (A, B, C) at the truth, and the held-coefficient chi2 through the ORIGINAL code path
A, B, C = (onp.asarray(v, onp.float64) for v in M.BIAS_NORMAL(G, PO.data))
def _full(cf):
    return jnp.asarray(c_all).at[jnp.asarray(FREE)].set(cf)
quad_orig = jax.jit(lambda cf: 0.5 * ninv * M.gpyr_proj_quad(jnp.einsum("i,i...->...", _full(cf), G) - PO.data, M.GPYR)[0])
log(f"[gate] A diag {onp.diag(A)}; cond {onp.linalg.cond(A):.2e}")


def marg_np(A, B, C, mu, sd):
    """the marginal in numpy (slogdet / solve), independent of the jitted Cholesky implementation."""
    Si = onp.diag(1.0 / sd ** 2)
    Ap, Bp = A + Si, B + Si @ mu
    return 0.5 * (C + mu @ Si @ mu - Bp @ onp.linalg.solve(Ap, Bp)) + 0.5 * onp.linalg.slogdet(onp.eye(len(mu)) + onp.diag(sd ** 2) @ A)[1]


U_marg = PO.U(s, om)
# the prior term of U at the truth's Omega_m (partial coordinates, R = 1): 0.5 |s|^2
u_prior = 0.5 * float(jnp.sum(s * s))
nll_jit = U_marg - u_prior
nll_np = marg_np(A, B, C, MU, SD)
j1a = abs(nll_jit - nll_np) / abs(nll_np)
log(f"[J1a] jitted marginal {nll_jit:.6f} vs numpy {nll_np:.6f}: rel {j1a:.2e}")
res["J1a"] = dict(jit=nll_jit, numpy=nll_np, rel=j1a, pass_=j1a < 1e-10)

# ---- J1b: the Gaussian identity through the original likelihood code
Si = onp.diag(1.0 / SD ** 2)
c_post = onp.linalg.solve(A + Si, B + Si @ MU)
min_obj = float(quad_orig(jnp.asarray(c_post))) + 0.5 * (c_post - MU) @ Si @ (c_post - MU)
ident = min_obj + 0.5 * onp.linalg.slogdet(onp.eye(K) + onp.diag(SD ** 2) @ A)[1]
j1b = abs(ident - nll_jit) / abs(nll_jit)
log(f"[J1b] min_c[chi2/2 + prior] + 0.5 ln det(I + S A) = {ident:.6f} vs marginal {nll_jit:.6f}: rel {j1b:.2e}")
res["J1b"] = dict(identity=ident, marginal=nll_jit, rel=j1b, pass_=j1b < 1e-8)

# ---- J1c: tight prior at the truth -> the held-coefficient chi2/2 at the truth, O(sd^2)
held = float(quad_orig(jnp.asarray(c_true)))
rows = []
for sd in (1e-2, 1e-3, 1e-4, 1e-5):
    d = marg_np(A, B, C, c_true, onp.full(K, sd)) - held
    rows.append(dict(sd=sd, diff=float(d)))
    log(f"[J1c] sd {sd:.0e}: marginal - held chi2/2 = {d:+.3e}")
rates = [rows[i]["diff"] / rows[i + 1]["diff"] for i in range(len(rows) - 1)]
# the O(sd^2) regime starts once sd^2 tr(A) << 1 (tr A ~ 2e5 here: sd <~ 1e-3); the ASYMPTOTIC decades must fall by ~100
# at sd = 1e-5 the formula cancels terms ~ mu^2 / sd^2 ~ 1e10 down to ~1e-5: float64 roundoff floors the last decade (seen 2026-10-28:
# 64x there after 82x above it). Pass = the decade 1e-3 -> 1e-4 (asymptotic, above the floor) falls 70-130x AND the smallest |diff| < 1e-4
res["J1c"] = dict(rows=rows, ratio_per_decade=rates, pass_=(70 < rates[1] < 130) and abs(rows[-1]["diff"]) < 1e-4)
log(f"[J1c] ratio per decade of sd (O(sd^2) -> 100): {[round(r, 1) for r in rates]}")

# ---- J1d: flat-prior limit -> Elsner 2.11 (+ 0.5 ln det S), posterior mean -> the profile
c_prof = onp.linalg.solve(A, B)
elsner = 0.5 * (C - B @ c_prof) + 0.5 * onp.linalg.slogdet(A)[1]
rows = []
for sd in (1e1, 1e2, 1e3, 1e4):
    sdv = onp.full(K, sd)
    d = marg_np(A, B, C, MU, sdv) - 0.5 * onp.sum(onp.log(sdv ** 2)) - elsner
    cp = onp.linalg.solve(A + onp.diag(1 / sdv ** 2), B + MU / sdv ** 2)
    rows.append(dict(sd=sd, diff=float(d), dc=float(onp.max(onp.abs(cp - c_prof)))))
    log(f"[J1d] sd {sd:.0e}: marginal - 0.5 ln det S - Elsner(2.11) = {d:+.3e}; max|c_post - c_profile| {rows[-1]['dc']:.2e}")
res["J1d"] = dict(rows=rows, pass_=abs(rows[-1]["diff"]) < 1e-5 and rows[-1]["dc"] < 1e-5)

# ---- G: gradients through the marginal (s and Omega_m), at a perturbed state (not a stationary point)
s1 = s + 0.05 * jnp.asarray(onp.random.default_rng(11).standard_normal(M.SHAPE))
om1 = om + 0.004
u1, gs, gw = PO.grad(s1, om1)
v = jnp.asarray(onp.random.default_rng(7).standard_normal(M.SHAPE))
ad = float(jnp.vdot(gs, v))
g_rows = []
for h in (1e-4, 1e-5):
    fd = (PO.U(s1 + h * v, om1) - PO.U(s1 - h * v, om1)) / (2 * h)
    g_rows.append(dict(kind="ds", h=h, autodiff=ad, fd=fd, rel=abs(fd / ad - 1)))
for h in (1e-3, 3e-4):
    fd = (PO.U(s1, om1 + h) - PO.U(s1, om1 - h)) / (2 * h)
    g_rows.append(dict(kind="dOm", h=h, autodiff=gw, fd=fd, rel=abs(fd / gw - 1)))
for r in g_rows:
    log(f"[G] {r['kind']} h {r['h']:.0e}: autodiff {r['autodiff']:.6f} FD {r['fd']:.6f} rel {r['rel']:.2e}")
res["G"] = dict(rows=g_rows, pass_=min(r["rel"] for r in g_rows if r["kind"] == "ds") < 1e-6
                and min(r["rel"] for r in g_rows if r["kind"] == "dOm") < 1e-3)

# ---- J2: the c posterior at the truth contains the truth
mean, cov = (onp.asarray(v) for v in M.BIAS_POST(s, p["sqrt_var"], p["vfac"], p["tab"], PO.data))
sd_post = onp.sqrt(onp.diag(cov))
nsig = (mean - c_true) / sd_post
corr = cov / onp.outer(sd_post, sd_post)
names = [(["cen_h0", "cen_h1", "cen_h2", "sat_h0", "sat_h1", "sat_h2", "O_1"] if M.TRACER == "s3" else ["1", "delta", "delta^2", "s^2", "lap delta"])[i] for i in FREE]
for i, nme in enumerate(names):
    log(f"[J2] c_{nme:9s}: {mean[i]:+.5f} +- {sd_post[i]:.5f}  true {c_true[i]:+.3f}  {nsig[i]:+.2f} sigma")
log("[J2] posterior correlation:\n" + "\n".join("   " + " ".join(f"{v:+.2f}" for v in row) for row in corr))
res["J2"] = dict(mean=mean.tolist(), sd=sd_post.tolist(), nsigma=nsig.tolist(), corr=corr.tolist(), pass_=bool(onp.all(onp.abs(nsig) < 3)))

# ---- timing: the marginal's (U, dU/ds, dU/dOm) vs the held-coefficient one (measured separately, OM_BIAS_MARG=0)
jax.block_until_ready(PO.vgo_(s1, om1, PO.data))
ts = []
for _ in range(3):
    t = time.time(); jax.block_until_ready(PO.vgo_(s1, om1, PO.data)); ts.append(time.time() - t)
res["time_grad_s"] = min(ts)
res["peak_GiB"] = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30   # None under the platform allocator
log(f"[time] (U, dU/ds, dU/dOm) with the marginal: {min(ts):.3f}s; peak {res['peak_GiB']:.1f} GiB")
res["all_pass"] = all(v["pass_"] for k, v in res.items() if isinstance(v, dict) and "pass_" in v)
log(f"[gate] ALL PASS: {res['all_pass']}  " + " ".join(f"{k}:{'PASS' if v['pass_'] else 'FAIL'}" for k, v in res.items() if isinstance(v, dict) and "pass_" in v))
Path(OUT).write_text(json.dumps(res, indent=1, default=float))
