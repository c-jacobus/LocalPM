"""How smooth are the chunk-local long-range potential windows across the 12 source epochs? If a few epochs + interpolation in D
reproduce them, the per-epoch source deposits + Dirichlet solves (f.lp + b.lp + f.solve: ~15% of a local-mode iteration) can be
cut. One forward of the 2 x 2 x 2 C = 256 open + lptbc mosaic, keep=True -> PHI[1] = per-group (NP, nwin^3) potential windows; then,
offline, interpolate from every-2nd / every-3rd epoch (linear and quadratic in D, D^2 basis) and report the worst relative rms error
of the FORCE (4th-order gradient of the window) per epoch. (2026-10-22)"""
import os, sys, json
import numpy as onp
os.environ.setdefault("LH_NCH", "2"); os.environ.setdefault("LH_NZ", "2")
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax, jax.numpy as jnp
C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 24))
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
g, m, cache = Mdl["forward"](eps, keep=True)
PHI = cache[0]
wins = [onp.asarray(w) for w in PHI[1]]                         # per group: (NDEV, NP, nwin, nwin, nwin)
D = onp.asarray(Mdl["G"]["src"], onp.float64)[:, 0]            # the source epochs' D
NP = len(D)
print("epochs D:", onp.round(D, 3).tolist(), flush=True)
def grad4(p, h):
    out = []
    for a in range(3):
        out.append((onp.roll(p, -2, a) - 8*onp.roll(p, -1, a) + 8*onp.roll(p, 1, a) - onp.roll(p, 2, a)) / (12*h))
    return onp.stack(out)[:, 4:-4, 4:-4, 4:-4]
h = 4 * LH.DX
rec = {}
for name, nodes in (("every 2nd + ends", list(range(0, NP, 2)) + ([NP-1] if (NP-1) % 2 else [])),
                    ("every 3rd + ends", list(range(0, NP, 3)) + ([NP-1] if (NP-1) % 3 else [])),
                    ("4 nodes", [0, 4, 8, NP-1]), ("3 nodes", [0, 6, NP-1])):
    nodes = sorted(set(nodes)); Dn = D[nodes]
    worst_lin = worst_quad = 0.0
    for w in wins:
        for d_ in range(w.shape[0]):
            P = w[d_].astype(onp.float64)                       # (NP, n, n, n)
            F = onp.stack([grad4(P[k], h) for k in range(NP)])
            Fn = F[nodes]
            for k in range(NP):
                if k in nodes: continue
                # linear in D between bracketing nodes
                j = onp.searchsorted(Dn, D[k]); a, b = j-1, j
                t = (D[k]-Dn[a])/(Dn[b]-Dn[a]); Fl = (1-t)*Fn[a] + t*Fn[b]
                # quadratic in (1, D, D^2) through the 3 nearest nodes
                near = onp.argsort(onp.abs(Dn - D[k]))[:3]
                V = onp.vander(Dn[near], 3); cq = onp.linalg.solve(V, onp.eye(3))   # coefficients per node
                Fq = sum(float(onp.polyval(cq[:, i_], D[k])) * Fn[near[i_]] for i_ in range(3))
                ref = onp.sqrt((F[k]**2).mean())
                worst_lin = max(worst_lin, onp.sqrt(((Fl-F[k])**2).mean())/ref)
                worst_quad = max(worst_quad, onp.sqrt(((Fq-F[k])**2).mean())/ref)
    rec[name] = dict(nodes=nodes, worst_rel_rms_force_linear=float(worst_lin), worst_rel_rms_force_quadratic=float(worst_quad))
    print(f"{name:18s} nodes {nodes}: worst force rel rms  linear {worst_lin:.2e}  quadratic {worst_quad:.2e}", flush=True)
json.dump(dict(D=D.tolist(), C=C, B=B, interp=rec), open("../results/lptbc_epoch_interp_probe.json", "w"), indent=1)
