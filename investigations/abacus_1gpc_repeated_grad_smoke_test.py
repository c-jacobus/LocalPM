"""Targeted test for the OOM diagnosed in ATLAS_WIENER_WARMSTART.md sec 9.5: does GPU memory
accumulate across REPEATED jax.grad calls to `forward()` in one process (the actual failure mode
observed in production), now that `forward` is wrapped in one persistent `jax.jit`
(`abacus_1gpc_config.py`)? Runs 8 sequential grad calls (more than any single OOM needed to
occur) and reports GPU memory after each -- should stay flat, not grow."""
import subprocess
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg


def gpu_mem_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return [int(x) for x in out]


t0 = time.time()
m = cfg.build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
print(f"setup done, {time.time()-t0:.1f}s, gpu_mem={gpu_mem_mib()}", flush=True)

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)


def loss(delta_bare):
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    return jnp.sum(jnp.where(core_mask_3d, delta_final, 0.0) ** 2)


for i in range(8):
    t1 = time.time()
    val, g = jax.value_and_grad(loss)(delta_ini_true_bare)
    g.block_until_ready()
    print(f"[call {i+1}/8] loss={float(val):.6e}  |grad|={float(jnp.linalg.norm(g)):.6e}  "
         f"gpu_mem={gpu_mem_mib()}  ({time.time()-t1:.1f}s)", flush=True)

print("DONE", flush=True)
