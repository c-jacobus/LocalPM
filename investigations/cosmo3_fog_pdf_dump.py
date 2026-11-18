"""Per-particle HEFT operators, FoG width (alpha = 1) and coherent LOS displacement at an Abacus box's TRUE phases (SAMPLING_RESULTS 9.147).
    source cosmo3_sbi_env.sh (RES=128); export OM_VIR_RCELLS=.. OM_VIR_D0=..; SB_N=0 SB_RUN=x python cosmo3_fog_pdf_dump.py TAG [box=3001]"""
import sys
from pathlib import Path
import numpy as onp
TAG = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 3001; sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); s = jnp.asarray(onp.load(R / f"cosmo3_sbi_aba128/strue_{B:05d}.npy").astype(float)); Sv, vf, tb = S.T3.pack(jnp.asarray(S.P0[:3]))
ops, sig1, vlos, dep = [onp.asarray(v) for v in M.PART_DIAG(s, Sv, vf, tb)]
onp.savez(R / f"jh128_logs/pkc/fogpdf_{TAG}.npz", ops=ops.astype(onp.float32), sig1=sig1.astype(onp.float32), vlos=vlos.astype(onp.float32), depth=dep.astype(onp.float32))
print(f"[{TAG}] box {B}: {ops.shape[1]} particles; operators mean {onp.round(ops.mean(1), 3)} sd {onp.round(ops.std(1), 3)}; width at alpha 1: mean {sig1.mean():.3f} median {onp.median(sig1):.3f} max {sig1.max():.2f} Mpc/h, "
      f"fraction > 0.5 Mpc/h {onp.mean(sig1 > 0.5):.3f}; coherent LOS displacement rms {vlos.std():.3f} Mpc/h")
