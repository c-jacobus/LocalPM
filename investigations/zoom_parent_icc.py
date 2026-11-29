"""The PARENT tier's IC coarse cache for the zoom gates' universe (zoom_small_gate.py: parent 256 per Gpc/h, 1 Gpc/h, white noise eps_c from
PRNGKey(ZS_SEED)): one C = 256 tile, its ic_stage -> glo, g2 (its F = 4 grid), m_d, m_p. Used by zoom_icext_gate.py ZI_EXT=parent
(DIFFPM_DESIGN.md 21.5: the zoom's outside IC contributions from the parent tier).
    python zoom_parent_icc.py -> <ZS_DIR>/parent256_icc.npz"""
import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
env = dict(HYPPM_PHYSICS="diffpm", CH_DX=repr(1000.0 / 256), LH_LR="lptbc", LH_IC="fftfree", LH_NCH="1", LH_NZ="1", LH_NDEV="1",
           LH_TRACER="none", CH_GHOST="8", HYPPM_IC_IR_EXT="0")
for k_, v_ in env.items():
    os.environ[k_] = v_
import numpy as onp  # noqa: E402
import jax, jax.numpy as jnp  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
D = Path(os.environ.get("ZS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_small"))
k = jax.random.split(jax.random.PRNGKey(int(os.environ.get("ZS_SEED", 5))), 2)
eps_c = jnp.asarray(jax.random.normal(k[0], (256,) * 3, jnp.float32), LH.DT)
M = LH.build(256, 8)
_w, icc = M["ic_stage"](eps_c)
onp.savez(D / "parent256_icc.npz", glo=onp.asarray(icc["glo"]), g2=onp.asarray(icc["g2"]), m_d=float(icc["m_d"]), m_p=onp.asarray(icc["m_p"], onp.float64))
print("[parent] glo", onp.asarray(icc["glo"]).shape, "g2", onp.asarray(icc["g2"]).shape, "m_d", float(icc["m_d"]), flush=True)
