"""Gate G11, arm d ONLY, re-run for a VARIANT of the FFT-free fine synthesis (2026-11-15: the cascade form, IC_CASCADE=1): the arm-d
psi_1 is re-synthesised exactly as g11.prep builds it (same noise PRNGKey(7), same fits, same two-level call) with whatever
sepconv.CASCADE selects, evolved with g11.run (6 and 10 steps, the gate's periodic 512^3 float64 harness, z = 0.5), and compared with
arm a (spectral ICs, same steps) by g11.compare -- next to the RECORDED original arm-d comparison. The shared inputs (delta, psi1_a,
psi2, arm a's evolved fields) are symlinked from the original G11 scratch directory; nothing there is written.
    IC_CASCADE=1 IC_LEDGER_SUFFIX=_cascade python tests/gates/g11_d_variant.py"""
import json
import os
import sys
import time
from pathlib import Path

OLD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/ic_gates/g11")
NEW_ROOT = Path(os.environ.get("G11V_SCRATCH", "/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/g11_variant"))
os.environ["SCRATCH"] = str(NEW_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import g11  # noqa: E402
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

SCR = g11.SCR
for f in ("delta.npy", "psi1_a.npy", "psi2.npy", "psi_a_n6.npy", "psi_a_n10.npy"):
    if not (SCR / f).exists():
        os.symlink(OLD / f, SCR / f)
print(f"[g11v] sepconv.CASCADE = {sc.CASCADE!r}; scratch {SCR}", flush=True)
if not (SCR / "psi1_d.npy").exists():
    eps = onp.asarray(jax.random.normal(jax.random.PRNGKey(7), (g11.RES,) * 3, jnp.float64))
    pk = gf.load_pk()
    fdf, fpf = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fdf, fpf)
    kw = dict(rmax=200.0, dr=6.0, k_max=onp.pi / (4 * spec.h), screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
    cd, cp = ml.fit_coarse("delta", fdf, fpf, pk, **kw), ml.fit_coarse("phi", fdf, fpf, pk, **kw)
    t = time.time()
    _, p_d, _ = sy.synthesize_two_level(jnp.asarray(eps), spec, cd, cp, nc=2, n_cycles=16)
    onp.save(SCR / "psi1_d.npy", onp.moveaxis(onp.asarray(p_d), 0, -1))
    print(f"[g11v] arm d psi_1 synthesised ({time.time() - t:.0f} s)", flush=True)
    del eps, p_d
old_ic = onp.load(OLD / "psi1_d.npy", mmap_mode="r")
new_ic = onp.load(SCR / "psi1_d.npy", mmap_mode="r")
ic_rel = float(onp.sqrt(((onp.asarray(new_ic[::4]) - onp.asarray(old_ic[::4])) ** 2).mean() / (onp.asarray(old_ic[::4]) ** 2).mean()))
print(f"[g11v] arm d psi_1, variant vs recorded original: rms rel {ic_rel:.2e}", flush=True)
out = dict(cascade=sc.CASCADE, ic_psi1_rms_rel_vs_original=ic_rel, runs={})
for n in (6, 10):
    g11.run("d", n)
    r = g11.compare(f"d_n{n}", f"a_n{n}", {})
    o = json.load(open(OLD / f"cmp_d_n{n}__vs_a_n{n}.json"))
    out["runs"][f"n{n}"] = {b: dict(variant=r[b], original=o[b]) for b in ("k<0.7", "k<=0.3")}
    for b in ("k<0.7", "k<=0.3"):
        print(f"[g11v] d_n{n} vs a_n{n} [{b}] density max|P-1| {r[b]['density']['maxdP']:.3e} (original {o[b]['density']['maxdP']:.3e}), "
              f"max(1-r) {r[b]['density']['max_1mr']:.3e} (original {o[b]['density']['max_1mr']:.3e})", flush=True)
# the gate's own bound for arm d vs arm a at the same steps (g11.P10_TEXT: |dP| <= 5e-4 and 1 - r <= 1e-6 at k <= 0.3), on the density;
# the comparison with the recorded original arm d is reported next to it (not a threshold: G11's main table is a measurement)
out["passed"] = bool(all(out["runs"][k]["k<=0.3"]["variant"]["density"]["maxdP"] <= 5e-4 and
                         out["runs"][k]["k<=0.3"]["variant"]["density"]["max_1mr"] <= 1e-6 for k in out["runs"]))
out["criterion"] = "arm d vs arm a (same steps), density at z = 0.5: |dP| <= 5e-4 and 1 - r <= 1e-6 at k <= 0.3 (G11's P10 bound); k < 0.7 and the recorded original arm d reported"
record("G11_d", out)
