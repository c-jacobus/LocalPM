"""Builds a proper `chain_final.npz` (with the cached truth/observation fields the per-iteration
checkpoint deliberately omits) from the last checkpoint reached before the session ended (18/20
main-chain iterations, 94.4% accept, a smooth/small logp drift -- a real, valid result, just cut
short). No re-sampling: this is bookkeeping, not a continuation of the chain."""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import (build_forward_model, RES_LOCAL, RES_CORE, BUF_CELLS, DX, N_P,
                                 A_INI, A_END_CHAIN)
from whitened_fourier_coords import build_whitening

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias")

ckpt = dict(onp.load(CACHE_DIR / "chain_checkpoint.npz"))
print(f"checkpoint: it={ckpt['it']} (i.e. {int(ckpt['it'])+1} iterations completed), "
     f"accept_rate={float(onp.mean(ckpt['accs'])):.3f}, step_size={float(ckpt['step_size']):.3e}",
     flush=True)

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)

s_final = jnp.asarray(ckpt["s"])

onp.savez(CACHE_DIR / "chain_final.npz",
         s_final=onp.asarray(s_final), s_true=onp.asarray(s_true), s0=onp.asarray(s_true),
         delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
         delta_final_obs=onp.asarray(delta_final_obs),
         core_mask_3d=onp.asarray(core_mask_3d),
         logps=ckpt["logps"], accs=ckpt["accs"],
         step_size=float(ckpt["step_size"]), noise_std=noise_std, D_i=m["D_i"],
         RES_LOCAL=RES_LOCAL, RES_CORE=RES_CORE, BUF_CELLS=BUF_CELLS, DX=DX, N_P=N_P,
         A_INI=A_INI, A_END_CHAIN=A_END_CHAIN,
         it=int(ckpt["it"]), n_iters_completed=int(ckpt["it"]) + 1, n_iters_planned=20,
         cut_short=True)

with open(CACHE_DIR / "chain_meta.json", "w") as f:
    json.dump({"accept_rate": float(onp.mean(ckpt["accs"])), "step_size": float(ckpt["step_size"]),
              "noise_std": noise_std, "n_iters_completed": int(ckpt["it"]) + 1,
              "n_iters_planned": 20, "cut_short": True,
              "note": "session ended after iteration 18/20; this is the last checkpoint, not a "
                      "continued/resumed chain"},
             f, indent=2)

print("wrote chain_final.npz and chain_meta.json", flush=True)
print("DONE", flush=True)
