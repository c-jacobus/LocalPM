"""Resume-checklist item 4 (ATLAS_WIENER_WARMSTART.md sec 9): a single jax.grad smoke test at
RES_LOCAL=348 (1 Gpc/h core + 30-cell buffer, ghost-mesh-decoupled to res_ghost=288), N_P=2 --
catch an OOM early and cheaply before committing to the full HMC chain, which needs this same
gradient every iteration."""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg

t0 = time.time()
m = cfg.build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
print(f"setup done, {time.time()-t0:.1f}s", flush=True)

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)


def loss(delta_bare):
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    return jnp.sum(jnp.where(core_mask_3d, delta_final, 0.0) ** 2)


print("--- running jax.value_and_grad(loss)(delta_ini_true_bare) ---", flush=True)
t0 = time.time()
val, g = jax.value_and_grad(loss)(delta_ini_true_bare)
g.block_until_ready()
dt = time.time() - t0
print(f"grad OK: loss={float(val):.6e}  |grad|={float(jnp.linalg.norm(g)):.6e}  "
     f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({dt:.1f}s)", flush=True)
print("DONE", flush=True)
