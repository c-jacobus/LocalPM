"""OM_F32 check for the joint (Omega_m, phases) sampler (2026-10-27; SAMPLING_RESULTS 9.26): the split forward's N-body + tracer in
float32 with float64 sums, against the float64 forward, at the chain settings of slurm/omega_periodic_partial_chain.sh (128^3 / 250 Mpc/h,
partial coordinates, level-2 pyramid, TSC/TSC, exact FoG). Run once per precision (the module reads OM_F32 at import):
    OM_F32=0 python omega_f32_check.py out64.npz ; OM_F32=1 python omega_f32_check.py out32.npz ; python omega_f32_check.py --compare out64.npz out32.npz
Each run: compiled time of U and of (U, dU/ds, dU/dOm); at the truth and at a perturbed state: U, the galaxy field, the gradients;
FD checks of dU/ds . v (h 1e-5) and dU/dOm (h 3e-4) in the run's own precision."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

if sys.argv[1] == "--compare":
    a, b = onp.load(sys.argv[2]), onp.load(sys.argv[3])
    rel = lambda x, y: float(onp.abs(x - y).max() / onp.abs(y).max())
    out = {}
    for k in ("g_true", "g_pert", "gs_true", "gs_pert"):
        out[k + "_maxrel"] = rel(b[k], a[k])
        out[k + "_rmsrel"] = float(onp.sqrt(((b[k] - a[k]) ** 2).mean() / (a[k] ** 2).mean()))
    for k in ("U_true", "U_pert", "gw_true", "gw_pert"):
        out[k + "_diff"] = float(b[k] - a[k])
    out["dU_pert_minus_true_64"] = float(a["U_pert"] - a["U_true"]); out["dU_pert_minus_true_32"] = float(b["U_pert"] - b["U_true"])
    out["t_U"] = (float(a["t_U"]), float(b["t_U"])); out["t_grad"] = (float(a["t_grad"]), float(b["t_grad"]))
    out["fd"] = (json.loads(str(a["fd"])), json.loads(str(b["fd"])))
    print(json.dumps(out, indent=1))
    Path(__file__).resolve().parents[1].joinpath("results", "omega_f32_check.json").write_text(json.dumps(out, indent=1))
    sys.exit(0)

for k, v in dict(OM_FORWARD="split", OM_SEED="1", OM_NOISE_SEED="12346", OM_RES="128", OM_BOX="250.0", OM_NC="128", OM_BUF="16",
                 OM_PARAM="partial", OM_FOG_KERNEL="exact", OM_WORDER_NB="3", OM_WORDER_PAINT="3", OM_PAINT_CHUNK="1048576",
                 OM_LIK_GPYR="2", OM_FISHER="/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_nb3p3_g2.npy",
                 OM_LO="0.1", OM_HI="0.7", OM_TAG="f32check").items():
    os.environ.setdefault(k, v)
sys.argv = [sys.argv[0], "run"] + sys.argv[1:]
import omega_hmc_open as OH                                            # noqa: E402
import jax                                                              # noqa: E402
import jax.numpy as jnp                                                 # noqa: E402

out_f = sys.argv[2]
PO = OH.Posterior()
om0 = OH.OM_TRUE
s0 = PO.s_true
v = jnp.asarray(onp.random.default_rng(5).standard_normal(s0.shape))
s1 = s0 + 0.3 * v / float(jnp.sqrt(jnp.mean(v * v)))                  # a perturbed state (0.3 sigma per mode)
rec = {}


def tm(f, n=3):
    f(); b = 1e9
    for _ in range(n):
        t0 = time.time(); r = f(); b = min(b, time.time() - t0)
    return b, r


rec["t_U"], _ = tm(lambda: PO.U(s0, om0))
rec["t_grad"], (u, gs, gw) = tm(lambda: jax.block_until_ready(PO.grad(s0, om0)))
ev = OH.split_table()["ev"]
g_true = onp.asarray(PO.galaxy(s0, *ev(om0)[:3]))
g_pert = onp.asarray(PO.galaxy(s1, *ev(om0)[:3]))
u1, gs1, gw1 = PO.grad(s1, om0)
rec.update(U_true=u, U_pert=u1, gw_true=gw, gw_pert=gw1, g_true=g_true, g_pert=g_pert, gs_true=onp.asarray(gs), gs_pert=onp.asarray(gs1))
# FD checks in this precision
fd = {}
for h in (1e-4, 1e-5):
    up, um = PO.U(s1 + h * v, om0), PO.U(s1 - h * v, om0)
    fd[f"ds_h{h}"] = dict(fd=(up - um) / (2 * h), ad=float(jnp.sum(gs1 * v)))
for h in (1e-3, 3e-4):
    up, um = PO.U(s1, om0 + h), PO.U(s1, om0 - h)
    fd[f"dom_h{h}"] = dict(fd=(up - um) / (2 * h), ad=gw1)
for k_, r_ in fd.items():
    r_["rel"] = abs(r_["fd"] - r_["ad"]) / abs(r_["ad"])
print(f"[f32check] OM_F32={os.environ.get('OM_F32', '0')}: U {rec['t_U']:.3f} s, (U, dU/ds, dU/dOm) {rec['t_grad']:.3f} s; U(truth) {u:.4f} "
      f"dU/dOm {gw:.3f}; FD " + ", ".join(f"{k_} rel {r_['rel']:.1e}" for k_, r_ in fd.items()), flush=True)
onp.savez(out_f, fd=json.dumps(fd), **{k: onp.asarray(v_) for k, v_ in rec.items()})
