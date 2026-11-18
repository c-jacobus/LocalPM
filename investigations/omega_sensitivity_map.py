"""SAMPLING_RESULTS.md 9.8: WHERE does the likelihood act on the phases? The per-cell Gauss-Newton information density
w(x) = E[(J^T xi)(x)^2], xi ~ N(0, N^-1) white on the footprint, J = d galaxy / d s at a chain state (whitened s) --
the diagonal of J^T N^-1 J estimated with N_PROBE adjoint probes. Reported as a profile in the distance (in cells, Chebyshev)
from the footprint cube, so the regional mass's window W can be set from the measurement instead of a guessed buffer.
    OM_PARAM=whitened ... python omega_sensitivity_map.py TAG CHAIN [N_PROBE=8]  -> results/omega_sensitivity_map.json"""
import json, sys
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
tag, c = sys.argv[1], int(sys.argv[2]); n_pr = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PO = OH.Posterior()
z = onp.load(sorted((R / f"omega_hmc_{tag}" / f"chain{c}").glob("snap_*.npz"))[-1])
s = jnp.asarray(z["s"], jnp.float64); om = float(z["om"])
p = OH.pack(om); fe = PO.fe(om)
g, vjp = jax.vjp(lambda x: PO.galaxy(x, fe, p["vfac"], p["tab"]), s)
ninv = OH.N_BAR * OH.DX ** 3
w = jnp.zeros(OH.SHAPE)
for i in range(n_pr):
    xi = jax.random.normal(jax.random.PRNGKey(77 + i), g.shape) * onp.sqrt(ninv)
    w = w + vjp(xi)[0] ** 2
w = onp.asarray(w / n_pr)
N, O, NC = OH.RES, OH.ORIGIN, OH.NC
ax = onp.arange(N)
d1 = onp.maximum(onp.maximum(O - ax, ax - (O + NC - 1)), 0)               # per-axis distance outside the cube
dist = onp.maximum(onp.maximum(d1[:, None, None], d1[None, :, None]), d1[None, None, :])
prof = [float(w[dist == d].mean()) for d in range(0, 25)]
tot = w.sum(); cum = [float(w[dist <= d].sum() / tot) for d in range(0, 25)]
print(f"state {tag}/c{c} Om {om:.4f}; mean w inside {prof[0]:.3e}")
for d in range(0, 25):
    print(f"  distance {d:2d} cells ({d * OH.DX:5.1f} Mpc/h): w / w_inside {prof[d] / prof[0]:.3e}   cumulative share {cum[d]:.4f}")
(RES / ("omega_sensitivity_map.json" if tag == "wh_rm" else f"omega_sensitivity_map_{tag}.json")).write_text(json.dumps(dict(tag=tag, chain=c, om=om, profile=prof, cumulative=cum,
                                                               dx=OH.DX, n_probe=n_pr), indent=1))
onp.save(R / ("omega_sensitivity_w.npy" if tag == "wh_rm" else f"omega_sensitivity_w_{tag}.npy"), w)
