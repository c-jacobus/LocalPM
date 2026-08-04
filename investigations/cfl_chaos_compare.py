import numpy as onp

posA = onp.load("/scratch/users/jacobus/hyppm_runs/cfl_chaos_check_runA.npy")
posB = onp.load("/scratch/users/jacobus/hyppm_runs/cfl_chaos_check_runB.npy")
diff = posA - posB
max_diff = onp.max(onp.abs(diff))
rel = max_diff / onp.max(onp.abs(posA))
rms_diff = onp.linalg.norm(diff) / onp.sqrt(diff.size)
print(f"max|posA - posB| = {max_diff:.6e}  (relative: {rel:.6e})")
print(f"rms|posA - posB| per-component = {rms_diff:.6e}")
print(f"posA std = {posA.std():.6f}, max = {onp.max(onp.abs(posA)):.6f}")
