"""OM_REVERSIBLE gate (2026-10-27): the joint gradient by the reversible adjoint vs the checkpointed scan, same precision; finite-
difference checks of dU/ds . v and dU/dOm.
    OM_REVERSIBLE=0|1 OM_F32=0|1 python omega_rev_check.py OUT.npz ; python omega_rev_check.py --compare A.npz B.npz"""
import json
import os
import sys
import time

import numpy as onp

if sys.argv[1] == "--compare":
    a, b = onp.load(sys.argv[2]), onp.load(sys.argv[3])
    rel = lambda x, y: float(onp.abs(x - y).max() / onp.abs(y).max())
    print(json.dumps(dict(U_diff=float(b["u"] - a["u"]), gw=(float(a["gw"]), float(b["gw"])),
                          gw_rel=abs(float(b["gw"] - a["gw"])) / abs(float(a["gw"])), gs_maxrel=rel(b["gs"], a["gs"]),
                          gs_rmsrel=float(onp.sqrt(((b["gs"] - a["gs"]) ** 2).mean() / (a["gs"] ** 2).mean())),
                          t=(float(a["t"]), float(b["t"])), peak=(float(a["peak"]), float(b["peak"])),
                          checks=(json.loads(str(a["checks"])), json.loads(str(b["checks"])))), indent=1))
    sys.exit(0)
R = "/pscratch/sd/c/cjacobus/hyppm_runs"
RES = int(os.environ.get("OM_RES", 128))
for k, v in dict(OM_FORWARD="split", OM_SEED="1", OM_BOX=str(RES * 1000.0 / 512), OM_NC=str(RES), OM_BUF="16",
                 OM_PARAM=os.environ.get("OM_PARAM", "partial" if RES == 128 else "whitened"), OM_TRACER="heft", OM_FOG_KERNEL="exact",
                 OM_WORDER_NB="3", OM_WORDER_PAINT="3", OM_PAINT_CHUNK="1048576", OM_LIK_GPYR="2",
                 OM_FISHER=f"{R}/omega_fisher_per128_nb3p3_g2.npy", OM_LO="0.1", OM_HI="0.7", OM_TAG=f"revcheck{RES}").items():
    os.environ.setdefault(k, v)
out = sys.argv[1]
sys.argv = [sys.argv[0], "run"]
import omega_hmc_open as OH                                            # noqa: E402
import jax                                                              # noqa: E402
import jax.numpy as jnp                                                 # noqa: E402

PO = OH.Posterior()
om = OH.OM_TRUE
v = jnp.asarray(onp.random.default_rng(5).standard_normal(PO.s_true.shape))
s = PO.s_true + 0.3 * v / float(jnp.sqrt(jnp.mean(v * v)))
jax.block_until_ready(PO.grad(s, om))
t0 = time.time()
u, gs, gw = PO.grad(s, om)
jax.block_until_ready(gs)
t = time.time() - t0
checks = {}
for h in [float(x) for x in os.environ.get("RC_HS", "1e-4,1e-5").split(",")]:
    num = (PO.U(s + h * v, om) - PO.U(s - h * v, om)) / (2 * h)
    ad = float(jnp.sum(gs * v))
    checks[f"ds_h{h}"] = abs(num - ad) / abs(ad)
for h in (1e-3, 3e-4):
    num = (PO.U(s, om + h) - PO.U(s, om - h)) / (2 * h)
    checks[f"dom_h{h}"] = abs(num - gw) / abs(gw)
peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
print(f"[revcheck] RES {RES} REV {os.environ.get('OM_REVERSIBLE', '0')} F32 {os.environ.get('OM_F32', '0')}: grad {t:.2f} s, U {u:.4f}, "
      f"dU/dOm {gw:.3f}, peak {peak:.1f} GiB; finite-difference rel " + ", ".join(f"{k} {v_:.1e}" for k, v_ in checks.items()), flush=True)
onp.savez(out, u=u, gs=onp.asarray(gs), gw=gw, t=t, checks=json.dumps(checks), peak=peak)
