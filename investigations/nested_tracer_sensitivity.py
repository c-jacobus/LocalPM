"""Is the localised nested-vs-reference tracer difference (DIFFPM_DESIGN.md 14.3: a few cells where the redshift-space tracer differs by
O(10) while the matter agrees) the forward's own SENSITIVITY? The same nested model run twice: parameters P, and P with the detail
coefficients perturbed by NS_EPS x unit noise (default 1e-5: the size of the nested box's long-band IC error). Reported per distance to
the observer, matter and tracer: rel rms and 1 - r of the two runs, and the worst tracer cells. A smooth map gives rel rms ~ NS_EPS."""
import json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.lightcone import nested as NS
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic")
n = 512
_env = json.loads(os.environ.get("NM_ENV", "{}"))
M = NS.Nested([NS.TierSpec(256, 256, 2, buffer=8, ghost=8, env=_env), NS.TierSpec(512, 256, 2, buffer=16, ghost=16, offset=(128, 128, 128), env=_env)],
              tracer="heft", park=True if os.environ.get("NS_PARK", "1") == "1" else None)
eps_c = onp.load(D / f"xt_eps_c_n{n}.npy")
k = jax.random.split(jax.random.PRNGKey(11), 2)
d = onp.asarray(jax.random.normal(k[1], (7, n, n, n), jnp.float32)[:, 128:384, 128:384, 128:384])
EPS = float(os.environ.get("NS_EPS", 1e-5))
pert = onp.random.default_rng(5).standard_normal(d.shape, dtype=onp.float32)
outs = []
for P1 in (d, d, d + EPS * pert):                       # the second run repeats the first: the run-to-run floor
    o = M.forward([eps_c, P1])[1]
    outs.append((onp.asarray(o[0], onp.float64), onp.asarray(o[1], onp.float64)))
N, dx = 512, 1.953125
c = (onp.arange(N) + 0.5 - N / 2) * dx
face = N / 2 * dx - onp.maximum.reduce(onp.meshgrid(abs(c), abs(c), abs(c), indexing="ij"))
r = onp.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
sel0 = face >= 200.0
ed = [0, 10, 20, 30, 45, 60, 80, 100, 150, 200, 250]
rec = dict(eps=EPS)
for tag, j in (("repeat", 1), (f"perturbed {EPS:g}", 2)):
    for name, fi in (("tracer", 0), ("matter", 1)):
        a, b = outs[j][fi], outs[0][fi]
        row = []
        for lo, hi in zip(ed[:-1], ed[1:]):
            q = (r >= lo) & (r < hi) & sel0
            row.append((lo, hi, float(onp.sqrt(((a[q] - b[q]) ** 2).mean() / b[q].var())), float(1 - onp.corrcoef(a[q], b[q])[0, 1])))
        rec[f"{tag}_{name}"] = row
        print(f"[ns] {tag}, {name} by distance to the observer (Mpc/h: rel rms | 1 - r): " + "  ".join(f"{lo}-{hi}: {e:.1e} | {q:.1e}" for lo, hi, e, q in row), flush=True)
    a, b = outs[j][0], outs[0][0]
    dd = onp.where(sel0, abs(a - b), 0)
    for i in onp.argsort(dd.ravel())[-3:][::-1]:
        jx = onp.unravel_index(i, dd.shape)
        print(f"[ns] {tag}: worst tracer cell {tuple(int(v) for v in jx)}: r_obs {r[jx]:.1f}, tracer {a[jx]:.2f} vs {b[jx]:.2f}; matter {outs[j][1][jx]:.2f} vs {outs[0][1][jx]:.2f}", flush=True)
(REPO / "results" / "gate_nested_tracer_sensitivity.json").write_text(json.dumps(rec, indent=1))
