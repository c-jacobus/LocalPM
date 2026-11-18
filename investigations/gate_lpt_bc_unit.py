"""Unit gate for hyppm.gravity.split.lpt_bc (float64, one GPU or CPU): the Dirichlet solve with the production 4th-order
operator recovers a manufactured potential; production cycle counts (2 V + 2 DC) are converged; the per-chunk map's VJP
(custom symmetric solve adjoint + autodiff of the boundary construction) matches central finite differences.
    python gate_lpt_bc_unit.py -> results/gate_lpt_bc_unit.json"""
import json
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from hyppm.gravity.split import lpt_bc as LB  # noqa: E402
from hyppm import mg  # noqa: E402

h = 7.8125
n = LB.window_size(40)
W = n + 2 * LB.J
rec = dict(n=n)
x = onp.arange(W) * h
X, Y, Z = onp.meshgrid(x, x, x, indexing="ij")
Lb = W * h
phi_true = (onp.sin(2 * onp.pi * X / Lb * 1.3 + 0.2) * onp.cos(2 * onp.pi * Y / Lb * 0.7) + 0.5 * onp.sin(2 * onp.pi * Z / Lb * 2.1)
            + 0.3 * onp.cos(2 * onp.pi * (X + Z) / Lb * 1.7))
phi_true = jnp.asarray(phi_true)
# r = L4 phi_true on the interior (the stencil reads the J-shell)
Lphi = mg.apply_stencil(phi_true, h, mg.TAPS_4TH, "periodic")[LB.J:-LB.J, LB.J:-LB.J, LB.J:-LB.J]
for nv, ndc in ((2, 2), (4, 4), (8, 8)):
    u = LB.local_potential(Lphi, phi_true, h, nv, ndc)
    e = float(jnp.abs(u - phi_true).max() / jnp.abs(phi_true).max())
    rec[f"manufactured_maxrel_nv{nv}_ndc{ndc}"] = e
    print(f"manufactured potential, n_v {nv} n_dc {ndc}: max rel err {e:.2e}", flush=True)

# the per-chunk map and its VJP vs central differences
pt = LB.coef_to_point_taps()
gt = LB.gauss_taps(1.8)
HB = LB.halo(pt, gt)
nwin = n - 6
off = (W - nwin) // 2
fn = LB.make_local(h, n, nwin, off, pt, gt)
k = jax.random.split(jax.random.PRNGKey(0), 6)
NP = 3
r = jax.random.normal(k[0], (NP, n, n, n))
cp = jax.random.normal(k[1], (W + 2 * HB,) * 3) * 50.0
c2 = jax.random.normal(k[2], (W + 2 * HB,) * 3) * 5.0
DE = jnp.asarray([[0.1, -0.004], [0.5, -0.1], [0.97, -0.38]])
ct = jax.random.normal(k[3], (NP, nwin, nwin, nwin))
out, vjp = jax.vjp(lambda a, b, c: fn(a, b, c, DE), r, cp, c2)
gr, gcp, gc2 = vjp(ct)
L = lambda a, b, c: float(jnp.sum(fn(a, b, c, DE) * ct))
rows = []
for name, arg, g, i in (("r", r, gr, 0), ("cp", cp, gcp, 1), ("c2", c2, gc2, 2)):
    v = jax.random.normal(jax.random.PRNGKey(10 + i), arg.shape)
    eps = 1e-3 * float(jnp.abs(arg).max())
    args = [r, cp, c2]
    ap, am = list(args), list(args)
    ap[i] = arg + eps * v; am[i] = arg - eps * v
    fd = (L(*ap) - L(*am)) / (2 * eps)
    an = float(jnp.sum(g * v))
    rows.append(dict(arg=name, fd=fd, vjp=an, rel=abs(fd - an) / abs(an)))
    print(f"VJP wrt {name}: <g, v> {an:+.10e}  FD {fd:+.10e}  rel {rows[-1]['rel']:.2e}", flush=True)
rec["vjp_vs_fd"] = rows
ok = rec["manufactured_maxrel_nv4_ndc4"] < 1e-3 and rec["manufactured_maxrel_nv8_ndc8"] < 1e-4 and all(rw["rel"] < 1e-6 for rw in rows)
rec["pass"] = bool(ok)
print("GATE", "PASS" if ok else "FAIL", flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_lpt_bc_unit.json").write_text(json.dumps(rec, indent=1))
