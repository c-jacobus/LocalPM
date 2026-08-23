"""Does a MIDDLE chunk (away from the master crop's own edge) reproduce the truth much better
than the corner chunk (0,0,0) did? Tests the hypothesis that res_core=1024's own low-r(k) anomaly
is Gibbs-ringing from treating a non-periodic crop of the real Abacus box as periodic for the FFT-
based 2LPT (a genuine density discontinuity at the crop's own boundary, [384:1664] out of a
2048-periodic box) -- suppressed at 128/256/512 by the subsequent fourier_downsample (a low-pass
filter that removes the ringing's high-k content) but NOT suppressed at 1024, which uses the raw
crop directly. Chunk (2,2,2) is in the middle of the 4x4x4 grid, its own core spanning global fine
index [512+2*256, 512+3*256)=[1024,1280) on each axis -- comfortably >64 cells from BOTH crop
edges (0 and 1279)."""
import glob
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog

from hyppm.diagnostics import power_spectrum, cross_correlation_coefficient

CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/resolution_sweep_1gpc"
BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"
BOXSIZE_TOTAL = 2000.0
CHUNK_CORE = 256
DX_1024 = 1000.0 / 1024
CI, CJ, CK = 2, 2, 2
CHUNK_LO_MPC = 500.0 + CI * CHUNK_CORE * DX_1024  # 500+2*250=1000
CHUNK_HI_MPC = CHUNK_LO_MPC + CHUNK_CORE * DX_1024  # 1250
print(f"chunk ({CI},{CJ},{CK}) global range: [{CHUNK_LO_MPC},{CHUNK_HI_MPC}) Mpc/h", flush=True)

d = onp.load(f"{CACHE_DIR}/chunk_1024_{CI}{CJ}{CK}_pos.npz")
pos = d["pos"].astype(onp.float64)
pos_local = pos - CHUNK_LO_MPC
mesh0 = jnp.zeros((CHUNK_CORE,) * 3, dtype=jnp.float64)
w = jnp.ones((pos_local.shape[0], 1), dtype=jnp.float64)
mesh = scatter(mesh0, jnp.asarray(pos_local), pos_local.shape[0], CHUNK_CORE,
              CHUNK_HI_MPC - CHUNK_LO_MPC, dtype_num=64, worder=2, weight=w)
rho_bar = pos_local.shape[0] / CHUNK_CORE ** 3
delta_chunk = onp.asarray(mesh) / rho_bar - 1.0
print(f"delta_chunk: min={delta_chunk.min():.3f} max={delta_chunk.max():.3f} "
     f"mean={delta_chunk.mean():.3e}", flush=True)

mesh_gt = jnp.zeros((CHUNK_CORE,) * 3, dtype=jnp.float64)
n_sample_total = 0
field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
for i, fn in enumerate(field_files):
    tab = read_asdf(fn, load=["pos"], verbose=False)
    p = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
    mask = onp.all((p >= CHUNK_LO_MPC) & (p < CHUNK_HI_MPC), axis=-1)
    p = p[mask] - CHUNK_LO_MPC
    n = p.shape[0]
    n_sample_total += n
    if n == 0:
        continue
    wv = jnp.full((n, 1), 1.0 / 0.03, dtype=jnp.float64)
    mesh_gt = scatter(mesh_gt, jnp.asarray(p), n, CHUNK_CORE, CHUNK_HI_MPC - CHUNK_LO_MPC,
                     dtype_num=64, worder=2, weight=wv)

halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
n_halo_total = 0.0
for i, fn in enumerate(halo_files):
    cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
    x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
    N = onp.asarray(cat.halos["N"], dtype=onp.float64)
    mask = onp.all((x >= CHUNK_LO_MPC) & (x < CHUNK_HI_MPC), axis=-1)
    x, N = x[mask] - CHUNK_LO_MPC, N[mask]
    n_halo_total += float(N.sum())
    if x.shape[0] > 0:
        wv = jnp.asarray(N.reshape(-1, 1))
        mesh_gt = scatter(mesh_gt, jnp.asarray(x), x.shape[0], CHUNK_CORE,
                         CHUNK_HI_MPC - CHUNK_LO_MPC, dtype_num=64, worder=2, weight=wv)

n_true_total = n_sample_total / 0.03 + n_halo_total
rho_bar_gt = n_true_total / CHUNK_CORE ** 3
delta_gt = onp.asarray(mesh_gt) / rho_bar_gt - 1.0
print(f"delta_gt: min={delta_gt.min():.3f} max={delta_gt.max():.3f} mean={delta_gt.mean():.3e}",
     flush=True)

boxsize = CHUNK_HI_MPC - CHUNK_LO_MPC
k, r_k, _ = cross_correlation_coefficient(jnp.asarray(delta_chunk), jnp.asarray(delta_gt),
                                          boxsize, n_bins=32)
_, p_a, _ = power_spectrum(jnp.asarray(delta_chunk), boxsize, n_bins=32)
_, p_gt, _ = power_spectrum(jnp.asarray(delta_gt), boxsize, n_bins=32)
for i in range(len(k)):
    print(f"k={k[i]:.4f}  r={r_k[i]:.4f}  p_a={p_a[i]:.3e}  p_gt={p_gt[i]:.3e}  "
         f"p_ratio={p_a[i]/p_gt[i]:.4f}", flush=True)
print("DONE", flush=True)
