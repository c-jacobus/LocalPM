"""SAMPLING_RESULTS.md 9.12: is U itself noisy? Evaluates U (and the likelihood part) N_REP times at the SAME phases
and Omega_m (GPU scatter order, float precision, the pyramid projector's CG), and along a tiny line s + t v
(t = 0, 1e-9, 2e-9, ...: a smooth U changes by ~t |grad|). A jitter of order the leapfrog dH floor means the energy
evaluation, not the integrator, sets the step.
    OM_... python omega_u_jitter.py TAG CHAIN [N_REP=6]  -> printed"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
tag, c = sys.argv[1], int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
PO = OH.Posterior()
z = onp.load(R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)
s = jnp.asarray(onp.asarray(z["s"], onp.float64)); om = float(z["om"])
p = OH.pack(om)
vg = lambda x: PO.vg_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data)
us = [float(vg(s)[0]) for _ in range(n)]
print(f"[jitter {tag}] U at the same state, {n} evaluations: mean {onp.mean(us):.6f}, spread (max - min) {max(us) - min(us):.3e}, "
      f"sd {onp.std(us):.3e}")
g = vg(s)[1]; v = jax.random.normal(jax.random.PRNGKey(3), s.shape); v = v / jnp.linalg.norm(v)
slope = float(jnp.vdot(g, v))
line = [float(vg(s + t * v)[0]) for t in (0.0, 1e-6, 2e-6, 3e-6)]
print(f"[jitter {tag}] along a unit direction: U(t) - U(0) at t = 1e-6, 2e-6, 3e-6: "
      + " ".join(f"{u - line[0]:+.3e}" for u in line[1:]) + f"  (smooth expectation {slope * 1e-6:+.3e} per 1e-6)")
g2 = vg(s)[1]
print(f"[jitter {tag}] gradient reproducibility |g1 - g2| / |g1| = {float(jnp.linalg.norm(g - g2) / jnp.linalg.norm(g)):.3e}")
# precision of the painted galaxy field
gal = PO.galaxy(s, PO.fe(om), p["vfac"], p["tab"])
print(f"[jitter {tag}] galaxy field dtype {gal.dtype}, s dtype {s.dtype}, U magnitude {onp.mean(us):.3e}")
