"""FlowPM (Modi, Lanusse & Seljak 2021, arXiv:2010.11847; TensorFlow) on the matched-IC benchmark of bench_codes_matched_ic.py
(2026-11-09, user: "how do we stand against other GPU codes like pmwd, JaxPM, FlowPM? Show these alone on T(k) r(k) plot with times
forward/grad"). Quijote fiducial #0, 1 Gpc/h, 512^3 particles, z = 0, one A100-80GB; the SAME shared linear field (dL_quijote_512.npy:
Quijote's own phases at unit growth) as every other code. FlowPM does its own 2LPT (lpt_init) at a = PB_A0 (0.1) and its FastPM KDK
steps (nbody), PM mesh = pm_nc_factor x 512 (1x here); positions in grid units, lattice order (np.indices -> q = i dx, the same order
bench_codes_matched_ic.py `pos` expects).

TRAP handled: flowpm.tfpm's kick / drift / lpt_init read the module-GLOBAL Planck-2015 `cosmo` dict whatever `cosmology=` is passed, so
the Quijote parameters are written INTO that dict (in place), and the force's 1.5 Omega_m uses the same dict.

Times are WARM (the first call traces / compiles and is reported separately); forward = lpt_init + nbody; gradient = d/d(linear field) of
L = <ct, CIC paint of the final positions> by tf.GradientTape (TF's default reverse mode: the whole tape of every step is kept).

Runs with the NERSC TF module (not the JAX env):
    module load tensorflow/2.15.0
    PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site_flowpm python bench_flowpm_matched_ic.py NSTEP [PM_FACTOR]
      -> $OUT/pos_flowpm_*.npy + meta_flowpm_*.json; then (JAX env)
    python bench_codes_matched_ic.py pos flowpm_m1_n{NSTEP} $OUT/pos_flowpm_m1_n{NSTEP}.npy $OUT/metain_flowpm_m1_n{NSTEP}.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import flowpm
from flowpm import tfpm, tfbackground

NSTEP = int(sys.argv[1])
PMF = int(sys.argv[2]) if len(sys.argv) > 2 else 1
A0 = float(os.environ.get("PB_A0", 0.1))
BOX, RES = 1000.0, 512
OUT = Path(os.environ.get("BENCH_OUT", "/global/cfs/cdirs/nyx/cjacobus_bench_codes"))
DL = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/dL_quijote_512.npy")
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
TAG = f"flowpm_m{PMF}_n{NSTEP}"

# Quijote fiducial cosmology INTO FlowPM's global dict (see TRAP above)
c = tfbackground.cosmo
c.update(h=META["h"], Omega0_b=META["Omega_b"], Omega0_c=META["Omega_m"] - META["Omega_b"], Omega0_m=META["Omega_m"],
         Omega0_de=META["Omega_l"], Omega0_k=0.0, n_s=META["n_s"], sigma8=META["sigma_8"])
assert tfpm.cosmo is c
print(f"[flowpm] cosmology {c}", flush=True)
print(f"[flowpm] D1(a={A0}) = {float(tfbackground.D1(c, A0)):.5f}, D1(1) = {float(tfbackground.D1(c, 1.0)):.5f}", flush=True)

dL = np.load(DL).astype(np.float32)
assert dL.shape == (RES,) * 3
print(f"[flowpm] ABSOLUTE CHECK linear field: std {dL.std():.4f} (unit growth, z = 0)", flush=True)
lin = tf.constant(dL[None])
stages = np.linspace(A0, 1.0, NSTEP + 1).astype(np.float32)
ct = tf.constant(np.random.default_rng(1).standard_normal((1, RES, RES, RES)).astype(np.float32) * 1e-3)


@tf.function(jit_compile=False)
def fwd(lin):
    st = tfpm.lpt_init(lin, a=A0, order=2)
    st = tfpm.nbody(st, stages, RES, pm_nc_factor=PMF)
    return st[0]                                                      # final positions (1, N, 3), grid units


@tf.function(jit_compile=False)
def loss_grad(lin):
    with tf.GradientTape() as tape:
        tape.watch(lin)
        x = fwd(lin)
        rho = flowpm.cic_paint(tf.zeros([1, RES, RES, RES]), x)
        L = tf.reduce_sum(rho * ct)
    return L, tape.gradient(L, lin)


rec = dict(code="flowpm", version="0.1.1 (TF 2.15.0)", mesh=f"{PMF}x ({PMF * RES}^3)", nstep=NSTEP, a_start=A0, lpt="2LPT",
           integrator="FastPM KDK (FlowPM nbody, stages linear in a)", gpu=tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0]).get("device_name", "GPU"))
t0 = time.time(); x = fwd(lin).numpy(); rec["t_forward_first"] = time.time() - t0
t0 = time.time(); x = fwd(lin).numpy(); rec["t_forward"] = time.time() - t0
t0 = time.time(); st0 = tfpm.lpt_init(lin, a=A0, order=2).numpy(); rec["t_lpt"] = time.time() - t0
del st0
print(f"[flowpm] {TAG}: forward {rec['t_forward']:.2f} s warm (first {rec['t_forward_first']:.1f} s; LPT alone {rec['t_lpt']:.2f} s)", flush=True)
try:
    tf.config.experimental.reset_memory_stats("GPU:0")
    rec["gpu_peak_forward_gib"] = None
    t0 = time.time(); L, g = loss_grad(lin); _ = g.numpy(); rec["t_grad_first"] = time.time() - t0
    t0 = time.time(); L, g = loss_grad(lin); _ = g.numpy(); rec["t_grad"] = time.time() - t0
    rec["gpu_peak_grad_gib"] = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 30
    print(f"[flowpm] {TAG}: gradient {rec['t_grad']:.2f} s warm (first {rec['t_grad_first']:.1f} s), peak {rec['gpu_peak_grad_gib']:.1f} GiB", flush=True)
except (tf.errors.ResourceExhaustedError, tf.errors.InternalError) as e:      # an honest "does not fit" rather than a missing row
    rec["t_grad"] = None
    rec["grad_error"] = repr(e)[:300]
    print(f"[flowpm] {TAG}: gradient FAILED on one A100-80GB: {repr(e)[:200]}", flush=True)
pos = (np.mod(x[0].astype(np.float64), RES) * (BOX / RES)).astype(np.float32)
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / f"pos_{TAG}.npy", pos)
json.dump(rec, open(OUT / f"metain_{TAG}.json", "w"), indent=1)
print(f"[flowpm] wrote {OUT / f'pos_{TAG}.npy'}", flush=True)
