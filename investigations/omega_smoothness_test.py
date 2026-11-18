"""SAMPLING_RESULTS.md 9.14: is the target SMOOTH, and does the leapfrog behave like it? All at the TRUE phases s_true and
Omega_m true -- in a self-consistent mock the truth is an exact posterior draw (prior -> truth -> data), so this is an
EQUILIBRIUM state for each model with its own mock (unlike chain states relaxed under another model).
  1. Lipschitz: for N_DIR random unit directions v, L(h) = |grad U(s + h v) - grad U(s - h v)| / (2 h) at h = 1e-2 ... 1e-5.
     A C^1 target with a bounded Hessian gives L(h) -> |H v| (flat in h); kinks give L(h) growing / scattering as h -> 0.
  2. Symmetry of the finite-difference Hessian product: |u.Hv - v.Hu| / |u.Hv| at h = 1e-3 and 1e-5 (8-38% for CIC, 7.27).
  3. Leapfrog at equilibrium: N_MOM momenta ~ N(0, M) (M = Mk, the chain's own k-diagonal mass), fixed trajectory TIME
     T_TRAJ (L = T / eps), steps EPS. Per eps: mean, sd of dH and the Metropolis rate E[min(1, exp(-dH))]. For a smooth
     target, sd(dH) ~ eps^2 and mean(dH) ~ eps^4 (Beskos et al. 2013); fitted log-log exponents are reported.
    OM_... python omega_smoothness_test.py LABEL [N_DIR=4] [N_MOM=8] [T_TRAJ=0.3] [EPS=0.005,0.01,0.02,0.04,0.08]
        -> results/omega_smoothness_<LABEL>.json"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
lab = sys.argv[1]
n_dir = int(sys.argv[2]) if len(sys.argv) > 2 else 4
n_mom = int(sys.argv[3]) if len(sys.argv) > 3 else 8
T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
EPS = [float(e) for e in (sys.argv[5] if len(sys.argv) > 5 else "0.005,0.01,0.02,0.04,0.08").split(",")]
t0 = time.time()
PO = OH.Posterior()
SH = OH.SHAPE; om = OH.OM_TRUE; p = OH.pack(om)
s0 = PO.s_true
Mk = jnp.asarray(1.0 + onp.load(OH.FISHER_FILE))
vg = jax.jit(lambda x: PO.vg_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data))
g = lambda x: vg(x)[1]
log = lambda *a: print(*a, flush=True)
rec = dict(label=lab, res=OH.RES, nc=OH.NC, worder_nb=OH.WO_NB, worder_paint=OH.WO_P, T=T, eps=EPS)

# 1. Lipschitz along random directions
H = [1e-2, 1e-3, 1e-4, 1e-5]
lip = []
for i in range(n_dir):
    v = jax.random.normal(jax.random.PRNGKey(100 + i), SH); v = v / jnp.linalg.norm(v)
    row = [float(jnp.linalg.norm(g(s0 + h * v) - g(s0 - h * v)) / (2 * h)) for h in H]
    lip.append(row)
    log(f"[lip {lab}] dir {i}: |dg|/2h at h = " + " ".join(f"{h:.0e}:{x:.4e}" for h, x in zip(H, row))
        + f"  spread max/min {max(row) / min(row):.3f}  ({time.time() - t0:.0f}s)")
rec["lipschitz_h"] = H; rec["lipschitz"] = lip
rec["lipschitz_spread"] = [max(r_) / min(r_) for r_ in lip]

# 2. symmetry of the FD Hessian product
u = jax.random.normal(jax.random.PRNGKey(201), SH); w = jax.random.normal(jax.random.PRNGKey(202), SH)
sym = {}
for h in (1e-3, 1e-5):
    Hw = (g(s0 + h * w) - g(s0 - h * w)) / (2 * h); Hu = (g(s0 + h * u) - g(s0 - h * u)) / (2 * h)
    a, b = float(jnp.vdot(u, Hw)), float(jnp.vdot(w, Hu))
    sym[str(h)] = abs(a - b) / abs(a)
    log(f"[sym {lab}] h {h:.0e}: u.Hw {a:.6e} w.Hu {b:.6e} rel asym {sym[str(h)]:.2e}")
rec["hessian_asymmetry"] = sym

# 3. leapfrog energy error at equilibrium
Minv = lambda x: jnp.fft.irfftn(jnp.fft.rfftn(x) / Mk, s=SH)
Kin = lambda q: 0.5 * float(jnp.vdot(q, Minv(q)))
u0, g0 = vg(s0); u0 = float(u0)
moms = [jnp.fft.irfftn(jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(300 + j), SH)) * jnp.sqrt(Mk), s=SH) for j in range(n_mom)]
lf = []
for eps in EPS:
    L = max(1, int(round(T / eps)))
    dHs = []
    for q0 in moms:
        s, q, gg = s0, q0, g0
        for _ in range(L):
            q = q - 0.5 * eps * gg; s = s + eps * Minv(q); uu, gg = vg(s); q = q - 0.5 * eps * gg
        dH = float(uu) + Kin(q) - u0 - Kin(q0)
        dHs.append(dH if onp.isfinite(dH) else 1e30)
    d = onp.array(dHs)
    acc = float(onp.mean(onp.minimum(1.0, onp.exp(-onp.clip(d, -50, 50)))))
    lf.append(dict(eps=eps, L=L, mean=float(d.mean()), sd=float(d.std(ddof=1)), acc=acc, dH=dHs))
    log(f"[lf {lab}] eps {eps:.4f} L {L:3d}: mean dH {d.mean():+.3e} sd {d.std(ddof=1):.3e} acc {acc:.3f}  ({time.time() - t0:.0f}s)")
fin = [r_ for r_ in lf if r_["sd"] < 1e6 and r_["sd"] > 0]
if len(fin) >= 2:
    le = onp.log([r_["eps"] for r_ in fin])
    rec["sd_exponent"] = float(onp.polyfit(le, onp.log([r_["sd"] for r_ in fin]), 1)[0])
    pos = [r_ for r_ in fin if r_["mean"] > 0]
    rec["mean_exponent"] = float(onp.polyfit(onp.log([r_["eps"] for r_ in pos]), onp.log([r_["mean"] for r_ in pos]), 1)[0]) if len(pos) >= 2 else None
    log(f"[lf {lab}] fitted exponents: sd(dH) ~ eps^{rec['sd_exponent']:.2f} (smooth: 2); mean(dH) ~ eps^"
        f"{rec['mean_exponent'] if rec['mean_exponent'] is None else round(rec['mean_exponent'], 2)} (smooth: 4)")
rec["leapfrog"] = lf
(RES / f"omega_smoothness_{lab}.json").write_text(json.dumps(rec, indent=1))
log(f"-> {RES / f'omega_smoothness_{lab}.json'}  ({time.time() - t0:.0f}s)")
