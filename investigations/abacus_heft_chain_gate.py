"""SAMPLING_RESULTS 9.45 gate for OM_BM_MEAN1 + OM_DATA_FILE: at the true phases, (1) the marginal's quadratic at x = prior mean equals the direct residual of the held galaxy field at the same x (the mean-1 split is the
galaxy), (2) the marginal against its definition, (3) the coefficient posterior at the true phases against the calibration, (4) the marginal's Omega_m and phase gradients by finite differences."""
import os, sys, numpy as onp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); os.environ["OM_PARAM"] = "whitened"
import jax, jax.numpy as jnp
import omega_hmc_open as M
PO = M.Posterior(); OMT = M.OM_TRUE; p = M.pack(OMT); s = PO.s_true; ninv = M.N_BAR * M.DX ** 3
G = M.GALAXY_CH(s, p["sqrt_var"], p["vfac"], p["tab"]); m = onp.asarray(jnp.mean(G, axis=(1, 2, 3)))
x0 = jnp.asarray(M.BM_MU[M.BM_FREE]); c_abs = jnp.r_[1.0 - jnp.asarray(m[1:] / m[0]) @ x0, x0]
A, B, C = M.BIAS_NORMAL(G, PO.data)
quad = float(C - 2 * x0 @ B + x0 @ A @ x0)
r = jnp.einsum("i,i...->...", c_abs, G) - PO.data
direct = float(ninv * M.gpyr_proj_quad(r, M.GPYR)[0])
print(f"[gate] (1) quadratic {quad:.4f} direct {direct:.4f} (diff {quad - direct:+.2e}); dof at level {M.GPYR} ~ {(M.RES // 2 ** M.GPYR) ** 3}: chi^2 / dof {direct / (M.RES // 2 ** M.GPYR) ** 3:.3f}; channel means {onp.round(m, 4)}")
S = jnp.asarray(1.0 / M.BM_SD[M.BM_FREE] ** 2); Ap = A + jnp.diag(S); Bp = B + S * x0; xh = jnp.linalg.solve(Ap, Bp)
nll = 0.5 * float(C + (S * x0 ** 2).sum() - Bp @ xh) + 0.5 * float(jnp.linalg.slogdet(Ap)[1] + jnp.log(M.BM_SD[M.BM_FREE] ** 2).sum())
U = float(PO.Uo_(s, OMT, PO.data)); prior = 0.5 * float(jnp.sum(s * s))
print(f"[gate] (2) U - prior {U - prior:.4f} vs the definition {nll:.4f} (diff {U - prior - nll:+.2e})")
mean, cov = M.BIAS_POST(s, p["sqrt_var"], p["vfac"], p["tab"], PO.data)
print(f"[gate] (3) x | data, true phases: {onp.round(onp.asarray(mean), 3)} +- {onp.round(onp.sqrt(onp.diag(onp.asarray(cov))), 3)}; prior {onp.round(onp.asarray(x0), 3)} +- {M.BM_SD[M.BM_FREE]}")
u0, (gs, gw) = PO.vgo_(s, OMT, PO.data)
v = jnp.asarray(onp.random.default_rng(7).standard_normal(M.SHAPE)); an = float(jnp.vdot(gs, v))
for h in (1e-2, 3e-3):
    fd = (float(PO.Uo_(s + h * v, OMT, PO.data)) - float(PO.Uo_(s - h * v, OMT, PO.data))) / (2 * h); print(f"[gate] (4) dU/ds along v, h {h}: FD {fd:.3f} analytic {an:.3f} rel {abs(fd / an - 1):.1e}")
for h in (1e-3, 3e-4):
    fd = (float(PO.Uo_(s, OMT + h, PO.data)) - float(PO.Uo_(s, OMT - h, PO.data))) / (2 * h); print(f"[gate] (4) dU/dOm, h {h}: FD {fd:.3f} analytic {float(gw):.3f} rel {abs(fd / float(gw) - 1):.1e}")
oms = OMT + onp.linspace(-0.03, 0.03, 13); Us = onp.array([float(PO.Uo_(s, o, PO.data)) for o in oms]); cf = onp.polyfit(oms - OMT, Us, 2)
print(f"[gate] (5) U(Om) at the true phases, marginal, level {M.GPYR}: minimum {OMT - cf[1] / (2 * cf[0]):.4f}, conditional sigma {1 / onp.sqrt(2 * cf[0]):.4f} (truth {OMT})")
