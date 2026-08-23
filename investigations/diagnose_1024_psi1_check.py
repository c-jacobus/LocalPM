"""Does `zeldovich_psi1` at res=1280 (the res_core=1024 sweep's own "overall window" computation,
CPU-routed) agree with the SAME computation at a much smaller, already-validated resolution, in
their shared low-k range? Downsamples BOTH the input density and the resulting psi_1 field via the
already-validated `fourier_downsample`, and compares directly (not just via r(k), which requires a
mesh -- here a simple relative-error/correlation check on the vector field itself)."""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from resolution_sweep_1gpc import zeldovich_psi1_maybe_cpu, DX_NATIVE
from abacus_chunked_highres_compare import fourier_downsample

CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/resolution_sweep_1gpc"
RES_SMALL = 320  # matches RES_CORE=256's own already-validated res_local

master = onp.load(f"{CACHE_DIR}/master_density_n2048_crop.npy").astype(onp.float64)
n1 = master.shape[0]
boxsize = n1 * DX_NATIVE
print(f"master shape={master.shape}, boxsize={boxsize:.4f}", flush=True)

t0 = time.time()
psi1_big = onp.asarray(zeldovich_psi1_maybe_cpu(master, boxsize, n1))
print(f"psi1 at res={n1} done, {time.time() - t0:.1f}s, shape={psi1_big.shape}", flush=True)

master_small = fourier_downsample(jnp.asarray(master), RES_SMALL)
master_small = onp.asarray(master_small)
t0 = time.time()
psi1_small = onp.asarray(zeldovich_psi1_maybe_cpu(master_small, boxsize, RES_SMALL))
print(f"psi1 at res={RES_SMALL} (direct, downsample-then-2LPT) done, {time.time() - t0:.1f}s",
     flush=True)

# downsample psi1_big's own 3 components to RES_SMALL for a like-for-like comparison
psi1_big_ds = onp.stack([onp.asarray(fourier_downsample(jnp.asarray(psi1_big[..., c]), RES_SMALL))
                         for c in range(3)], axis=-1)
print(f"psi1_big downsampled to {RES_SMALL}, shape={psi1_big_ds.shape}", flush=True)

for c in range(3):
    a, b = psi1_big_ds[..., c], psi1_small[..., c]
    rel_err = onp.linalg.norm(a - b) / onp.linalg.norm(b)
    corr = onp.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(f"component {c}: rel_err(downsampled-big vs small)={rel_err:.4e}  corr={corr:.6f}  "
         f"std_a={a.std():.4e} std_b={b.std():.4e}", flush=True)

print("DONE", flush=True)
