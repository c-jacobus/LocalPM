"""Is the multilevel open convolution self-adjoint (so its VJP is the operator itself), and does jax.vjp agree? (2026-10-23)
Dot-product test <g, A r> = <A g, r> and |vjp(g) - A g| on random fields; CPU, float64.
    JAX_PLATFORMS=cpu python gate_multilevel_adjoint.py   -> results/gate_multilevel_adjoint.json
"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import multilevel_conv as MLC, short_range_gsum as sg
out = {}
n = 48
S, W = MLC.tail_gaussians(1.73, n * 1.0)
A, info = MLC.make(n, 1.0, S, W)
r = jnp.asarray(onp.random.default_rng(0).standard_normal((n,) * 3)); g = jnp.asarray(onp.random.default_rng(1).standard_normal((n,) * 3))
Ar, Ag = A(r), A(g)
lhs, rhs = float(jnp.sum(g * Ar)), float(jnp.sum(Ag * r))
vj = jax.vjp(A, r)[1](g)[0]
out["far"] = dict(levels=info["levels"], dot_rel=abs(lhs - rhs) / abs(lhs), vjp_vs_A_rel=float(jnp.abs(vj - Ag).max() / jnp.abs(Ag).max()))
print("far operator:", out["far"], flush=True)
sd, _ = sg.fit_kernel_potential(1.8, 1000 / 512)
F, _ = sg.make_open_multilevel(sd, 64)
r = jnp.asarray(onp.random.default_rng(2).standard_normal((64,) * 3)); g3 = jnp.asarray(onp.random.default_rng(3).standard_normal((3, 64, 64, 64)))
Fr = F(r)
vj = jax.vjp(F, r)[1](g3)[0]
lhs, rhs = float(jnp.sum(g3 * Fr)), float(jnp.sum(vj * r))
out["near_force"] = dict(dot_rel_vjp=abs(lhs - rhs) / abs(lhs))
print("near multilevel force: <g, F r> vs <F^T g, r> via vjp:", out["near_force"], flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "gate_multilevel_adjoint.json", "w"), indent=1)
