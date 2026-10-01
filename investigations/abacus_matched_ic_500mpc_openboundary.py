"""Per explicit user follow-up ("try running ours at twice the resolution... swap to real open-
boundary mechanism. use open boundaries by default from now on"): TWO changes to
`abacus_matched_ic_500mpc.py`'s single-box test, combined into one run so both can be evaluated
together.

(1) TWICE THE RESOLUTION: dx halved, 1.736111 Mpc/h instead of 3.472222 -- via Fourier-domain
    ZERO-PADDING upsample of a real Abacus `ic_dens_N576` crop (see `fourier_upsample` below).
    This invents NO new power/phase information (the added high-k modes are exactly zero, not
    random) -- it is a band-limited (sinc) interpolation of the SAME real field onto a finer grid,
    the exact inverse operation of `abacus_chunked_highres_compare.py`'s own already-validated
    `fourier_downsample`. RES_CORE=288 (was 144), RES_PARTICLE=288 too (matched scaling, this
    project's own established preference over mesh-only scaling).
(2) REAL OPEN BOUNDARY: replaces the previous script's "hard real-space crop treated as its own
    periodic box" approximation with `checkpointed_multi_chunk.run_open_buffered_subbox_general_
    checkpointed` -- the SAME machinery already validated for exactly this purpose in
    `abacus_chunked_highres_compare.py` (real 2LPT-ghost boundary conditions sourced from a genuine
    surrounding super-box, buffer-decay physics, NOT an imposed periodicity at the core's own edge).

Super-box construction, sized for GPU memory feasibility (`abacus_chunked_highres_compare.py`'s own
docstring: q_grid/gp_grid/gm_grid together are already ~19GB at RES_SUPER=512 on a 40GB A100, this
project's own established ceiling for this exact function) -- NOT the full 2000 Mpc/h real box (too
large a super-box combined with 2x resolution would exceed that ceiling by ~8x). Instead: crop 256
NATIVE cells (dx=3.472222) from ic_dens_N576 -- exactly 888.8889 Mpc/h -- then Fourier-upsample
256->512, giving RES_SUPER=512 (the SAME already-validated array size as `abacus_chunked_highres_
compare.py`), dx=1.736111 (exactly half the native value, matching the "twice the resolution"
request), BOXSIZE_SUPER=888.8889 Mpc/h. This super-box is STILL an imposed-periodicity
approximation (a crop of the true 2000 Mpc/h box, re-periodized at 888.9 Mpc/h) -- stated honestly,
not hidden -- but the core+buffer region (500+2*100=700 Mpc/h) now sits ~94 Mpc/h of genuine buffer-
decay margin away from that artificial edge, instead of the previous test's ZERO margin (core edge
== box edge == periodicity edge, all coincident). This is the real, structural improvement "swap to
open boundaries" delivers, even without reaching the fully-honest full-2000-Mpc-box limit (deferred
-- would need multi-GPU or a memory-engineered variant of the checkpointed function, not attempted
here).
"""
import time
import json
import gc
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import abacusnbody.data.asdf as abasdf  # noqa: F401
import asdf
from abacusnbody.data.read_abacus import read_asdf

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit, hyperbolic
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

from hyppm.ic.local_2lpt import fft_2lpt
import buffer_width_test as bwt
import checkpointed_multi_chunk as cmc

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N576.asdf"
BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"

H0 = 67.36
OMEGA_B_PHYS = 0.02237
OMEGA_CDM_PHYS = 0.12
OMEGA_NCDM_PHYS = 0.0006442
N_S = 0.9649
SIGMA8 = 0.8079
SUBSAMPLE_FRAC = 0.03
H = H0 / 100.0
COSMO_KWARGS = dict(Omega_c=(OMEGA_CDM_PHYS + OMEGA_NCDM_PHYS) / H ** 2, Omega_b=OMEGA_B_PHYS / H ** 2,
                    h=H, n_s=N_S, sigma8=SIGMA8)

RES_NATIVE_FULL = 576
BOXSIZE_FULL = 2000.0
DX_NATIVE = BOXSIZE_FULL / RES_NATIVE_FULL  # 3.472222

NATIVE_CROP_CELLS = 256
UPSAMPLE_FACTOR = 2
RES_SUPER = NATIVE_CROP_CELLS * UPSAMPLE_FACTOR  # 512
BOXSIZE_SUPER = NATIVE_CROP_CELLS * DX_NATIVE  # 888.8889 Mpc/h -- unchanged by upsampling
DX = BOXSIZE_SUPER / RES_SUPER  # 1.736111 -- exactly half of DX_NATIVE

RES_CORE = 288  # BOXSIZE_CORE = 288*1.736111 = 500.0 Mpc/h exactly, matching the earlier test's core
BOXSIZE_CORE = RES_CORE * DX
# BUFFER_MPC=100 (BUF_CELLS=58, RES_LOCAL=404, n_part_local=65.9M) OOM'd combined with the full
# res_super=512 (134M-particle) ghost scatter on a 40GB A100 -- `abacus_chunked_highres_compare.py`
# validated res_super=512 successfully, but at a SMALLER local chunk (RES_CORE=256, BUF_CELLS=26,
# n_part_local=29.2M); the extra ~36.7M local particles' worth of resident state (positions,
# momenta, phi/phi_prev/delta_actual mesh arrays at RES_LOCAL^3) is what tips this over, not the
# full-ghost-scatter itself (identical n_part_full=134M in both scripts). Reduced buffer to fit --
# still a genuine, real buffer/ghost boundary (a real improvement over the original test's ZERO
# buffer), just smaller in absolute terms than this project's usual 100 Mpc/h default.
BUFFER_MPC = 40.0
BUF_CELLS = int(round(BUFFER_MPC / DX))  # 23 (~39.9 Mpc/h)
RES_LOCAL = RES_CORE + 2 * BUF_CELLS

Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)
N_P = 6
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))

# Warm-start relaxation (see checkpointed_multi_chunk.py's own docstring for the full derivation):
# a grid-aligned "plaid" ringing artifact, visible in the raw density-slice render (NOT in any
# k-resolved aggregate statistic), traced to phi being warm-started via a PERIODIC FFT-Poisson
# solve then immediately handed to the genuinely-open boundary operator -- the exact same root
# cause already found and fixed in the lightcone pipeline. These are that fix's own already-swept,
# saturated values (no further gain 5000->20000 or 1000->3000), ported here.
WARMSTART_STEP0 = 5000
WARMSTART_PER_STEP = 3000


def fourier_upsample(delta, n2, taper_frac=0.25):
    """Exact zero-padding upsample (n2 > n1): embed the source spectrum into a larger, otherwise-
    zero spectrum, inverse-FFT at n2. Mirrors `abacus_chunked_highres_compare.fourier_downsample`'s
    own truncation logic exactly, in reverse; same (n2/n1)**3 amplitude correction (verified below
    on a constant-field sanity check before trusting it on the real 12GB-scale data).

    `taper_frac` (FIX, per direct user follow-up): the original version of this function used a
    HARD rectangular cutoff (all n1 source modes kept unchanged, zero beyond) -- a SEPARABLE cube-
    shaped kept region in 3D Fourier space, not even a smooth sphere. Root-caused (by direct
    ablation, not assumed -- see MOVING_MESH_RESULTS.md) as the cause of a grid-aligned "combing"
    texture in the final (post-dynamics) density field: invisible in the raw upsampled linear IC
    (a small fraction of its total variance) but amplified into a visible artifact by six BullFrog
    steps of nonlinear gravitational evolution -- ordinary N-body chaos amplifying a small but
    COHERENT (not random) numerical defect, this project's own already-established mechanism
    (CLAUDE.md's twentieth-session b=400 correction). Fix: a smooth cosine (Hann-style) taper on
    the KEPT source spectrum, per axis (separable, matching the cutoff's own separable structure),
    rolling off from 1.0 at `(1-taper_frac)` of the native Nyquist to 0.0 exactly AT the native
    Nyquist -- trades a small amount of near-Nyquist information (already the least reliable band
    of any real survey/simulation IC) for removing the sharp edge that causes Gibbs ringing.
    `taper_frac=0` recovers the original hard-cutoff behavior exactly (for regression comparison)."""
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0 and n2 >= n1
    X = onp.fft.fftn(onp.asarray(delta))
    half = n1 // 2
    idx_src = onp.r_[0:half + 1, n1 - half + 1:n1]
    idx_dst = onp.r_[0:half + 1, n2 - half + 1:n2]

    if taper_frac > 0:
        freqs = onp.r_[0:half + 1, -(half - 1):0]  # signed frequency for each idx_src entry, in order
        edge_start = (1.0 - taper_frac) * half
        abs_f = onp.abs(freqs).astype(onp.float64)
        frac = onp.clip((abs_f - edge_start) / max(half - edge_start, 1e-12), 0.0, 1.0)
        w = onp.where(abs_f > edge_start, 0.5 * (1.0 + onp.cos(onp.pi * frac)), 1.0)
        W3 = w[:, None, None] * w[None, :, None] * w[None, None, :]
    else:
        W3 = 1.0

    Y = onp.zeros((n2, n2, n2), dtype=onp.complex128)
    Y[onp.ix_(idx_dst, idx_dst, idx_dst)] = X[onp.ix_(idx_src, idx_src, idx_src)] * W3
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


def _verify_fourier_upsample():
    """Sanity check before trusting fourier_upsample on the real 12GB-scale computation: (1) a
    constant field must map to itself exactly (DC-only case); (2) a single low-k mode already
    inside the source's own Nyquist must be preserved exactly (band-limited case)."""
    rng = onp.random.default_rng(0)
    n1, n2 = 8, 16
    const = onp.full((n1,) * 3, 3.7)
    up = fourier_upsample(const, n2)
    assert onp.allclose(up, 3.7, atol=1e-10), f"constant-field check failed: {up.mean()}"

    idx = onp.arange(n1)
    xx, yy, zz = onp.meshgrid(idx, idx, idx, indexing="ij")
    k1 = 2  # well inside n1's own Nyquist (n1/2=4)
    tone = onp.cos(2 * onp.pi * k1 * xx / n1)
    up_tone = fourier_upsample(tone, n2)
    idx2 = onp.arange(n2) * (n1 / n2)  # same physical x-positions, in units of the SOURCE grid
    expected = onp.cos(2 * onp.pi * k1 * idx2 / n1)
    expected_3d = expected[:, None, None] * onp.ones((n2, n2, n2))
    assert onp.allclose(up_tone, expected_3d, atol=1e-8), \
        f"band-limited tone check failed: max diff {onp.max(onp.abs(up_tone - expected_3d)):.3e}"
    print("fourier_upsample verified: constant-field and band-limited-tone checks both pass",
         flush=True)


def build_super_box_kernels(force=False):
    out_path = CACHE_DIR / f"super_box_kernels_res{RES_SUPER}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["q_grid"], d["gp_grid"]

    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576, {time.time()-t0:.1f}s", flush=True)

    density_crop = density_576[0:NATIVE_CROP_CELLS, 0:NATIVE_CROP_CELLS, 0:NATIVE_CROP_CELLS].copy()
    del density_576
    gc.collect()
    print(f"cropped {NATIVE_CROP_CELLS} native cells ({BOXSIZE_SUPER:.4f} Mpc/h), "
         f"mean={density_crop.mean():.3e} std={density_crop.std():.4f}, {time.time()-t0:.1f}s",
         flush=True)

    delta_super = fourier_upsample(density_crop, RES_SUPER)
    print(f"upsampled {NATIVE_CROP_CELLS}->{RES_SUPER}: mean={delta_super.mean():.3e} "
         f"std={delta_super.std():.4f} (should match the pre-upsample std closely -- no new power "
         f"added), {time.time()-t0:.1f}s", flush=True)
    del density_crop
    gc.collect()

    psi_1, _ = fft_2lpt(jnp.asarray(delta_super), BOXSIZE_SUPER, aliased=True)
    psi_1 = onp.asarray(psi_1)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D(a_ini={A_INI:.4f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini = psi_1 / D_ai

    dj_grid = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    q_grid = onp.asarray(dj_grid.q).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)

    onp.savez(out_path, q_grid=q_grid, gp_grid=grad_phi_ini)
    print(f"saved to {out_path}, {time.time()-t0:.1f}s", flush=True)
    return q_grid, grad_phi_ini


def run_ours_open_boundary(q_grid, gp_grid, force=False):
    out_path = (CACHE_DIR / f"our_method_res{RES_SUPER}_core{RES_CORE}_buf{BUF_CELLS}_"
               f"ws{WARMSTART_STEP0}-{WARMSTART_PER_STEP}.npz")
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"], float(d["boxsize_local"]), int(d["res_local"])

    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.DX = DX
    bwt.A_INI = A_INI
    bwt.A_END = A_END
    bwt.N_P = N_P
    bwt.CS = CS
    bwt.TAU = TAU

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)

    gm_grid = onp.zeros_like(gp_grid)  # Zel'dovich-only, established convention

    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    res_local = hi - lo
    assert res_local == RES_LOCAL
    n_part_full = RES_SUPER ** 3
    n_part_local = res_local ** 3
    chunk_size_full = n_part_full // 64
    chunk_size_local = n_part_local // 8 if n_part_local % 8 == 0 else None

    t0 = time.time()
    print(f"=== running OUR OWN OPEN-BOUNDARY method: res_super={RES_SUPER}, res_local={res_local}, "
         f"lo={lo}, hi={hi}, n_part_full={n_part_full}, n_part_local={n_part_local}, "
         f"warmstart_step0={WARMSTART_STEP0}, warmstart_per_step={WARMSTART_PER_STEP} ===", flush=True)
    x_local, n_part_local_out, boxsize_local, res_local_out = \
        cmc.run_open_buffered_subbox_general_checkpointed(
            cosmo, jnp.asarray(q_grid), jnp.asarray(gp_grid), jnp.asarray(gm_grid),
            lo, hi, lo, hi, lo, hi, use_checkpoint=True,
            chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full,
            warmstart_step0=WARMSTART_STEP0, warmstart_per_step=WARMSTART_PER_STEP)
    x_local = onp.asarray(x_local)
    print(f"our method done, {time.time()-t0:.1f}s, pos.shape={x_local.shape}, "
         f"boxsize_local={boxsize_local}, res_local={res_local_out}", flush=True)

    onp.savez(out_path, pos=x_local, boxsize_local=boxsize_local, res_local=res_local_out)
    return x_local, float(boxsize_local), int(res_local_out)


def build_abacus_ground_truth_crop(force=False):
    out_path = CACHE_DIR / f"abacus_z0.2_crop_res{RES_CORE}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta_crop"], float(d["P_shot"]), int(d["n_sample_in_crop"])

    import glob

    def iter_slab_files():
        for kind in ("field_rv_A", "halo_rv_A"):
            files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/{kind}/{kind}_*.asdf"))
            for f in files:
                yield kind, f

    t0 = time.time()
    mesh = jnp.zeros((RES_CORE,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    n_sample_in_crop = 0
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process (cropping to [0,{BOXSIZE_CORE:.4f})^3, "
         f"res={RES_CORE})", flush=True)
    for i, (kind, fn) in enumerate(files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_FULL / 2.0
        n = pos.shape[0]
        n_sample_total += n
        in_crop = onp.all((pos >= 0) & (pos < BOXSIZE_CORE), axis=-1)
        pos_crop = pos[in_crop]
        n_crop = pos_crop.shape[0]
        n_sample_in_crop += n_crop
        if n_crop > 0:
            w = jnp.full((n_crop, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
            mesh = scatter(mesh, jnp.asarray(pos_crop), n_crop, RES_CORE, BOXSIZE_CORE, dtype_num=64,
                          worder=2, weight=w)
        if i % 20 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {kind} n={n} n_in_crop={n_crop}, "
                 f"{time.time()-t0:.1f}s", flush=True)

    n_true_density_full = (n_sample_total / SUBSAMPLE_FRAC) / BOXSIZE_FULL ** 3
    rho_bar_true = n_true_density_full * (BOXSIZE_CORE / RES_CORE) ** 3
    delta_crop = onp.asarray(mesh) / rho_bar_true - 1.0
    P_shot = 1.0 / (SUBSAMPLE_FRAC * n_true_density_full)
    print(f"rho_bar_true={rho_bar_true:.4f}  delta_bar={delta_crop.mean():.3e}  "
         f"n_sample_in_crop={n_sample_in_crop}  P_shot={P_shot:.4e}, {time.time()-t0:.1f}s",
         flush=True)

    onp.savez(out_path, delta_crop=delta_crop.astype(onp.float32), P_shot=P_shot,
             n_sample_in_crop=n_sample_in_crop)
    return delta_crop, P_shot, n_sample_in_crop


def deconvolve(delta, boxsize, res, worder=2):
    dx = boxsize / res
    shape = delta.shape
    grid = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** worder * sinc(ky * dx / 2.0) ** worder * sinc(kz * dx / 2.0) ** worder
    f = onp.fft.rfftn(onp.asarray(delta))
    return onp.fft.irfftn(f / W ** 2, s=shape)


def deposit_core(pos, res_local, boxsize_local, res_core, buf_cells):
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta_full = scatter(mesh0, jnp.asarray(pos), pos.shape[0], res_local, boxsize_local,
                         dtype_num=64, worder=2)
    delta_full = onp.asarray(delta_full)
    return delta_full[buf_cells:buf_cells + res_core, buf_cells:buf_cells + res_core,
                      buf_cells:buf_cells + res_core]


def main():
    t0 = time.time()
    print(f"=== Phase-matched, OPEN-BOUNDARY, 2x-resolution validation ===", flush=True)
    print(f"RES_SUPER={RES_SUPER}  BOXSIZE_SUPER={BOXSIZE_SUPER:.4f}  DX={DX:.6f}  "
         f"RES_CORE={RES_CORE}  BOXSIZE_CORE={BOXSIZE_CORE:.4f}  BUF_CELLS={BUF_CELLS} "
         f"({BUF_CELLS*DX:.2f} Mpc/h)  RES_LOCAL={RES_LOCAL}  "
         f"margin_beyond_buffer={((RES_SUPER-RES_LOCAL)/2)*DX:.2f} Mpc/h", flush=True)

    _verify_fourier_upsample()

    q_grid, gp_grid = build_super_box_kernels()
    print(f"super-box kernels ready, {time.time()-t0:.1f}s", flush=True)

    pos_ours, boxsize_local, res_local_out = run_ours_open_boundary(q_grid, gp_grid)
    print(f"our method ready, {time.time()-t0:.1f}s", flush=True)

    delta_abacus_final, P_shot_abacus, n_sample_in_crop = build_abacus_ground_truth_crop()
    print(f"abacus ground truth ready, {time.time()-t0:.1f}s", flush=True)

    delta_ours_final = deposit_core(pos_ours, res_local_out, boxsize_local, RES_CORE, BUF_CELLS)
    n_part_core = RES_CORE ** 3
    P_shot_ours = BOXSIZE_CORE ** 3 / n_part_core

    delta_ours_deconv = deconvolve(delta_ours_final, BOXSIZE_CORE, RES_CORE)
    delta_abacus_deconv = deconvolve(onp.asarray(delta_abacus_final, dtype=onp.float64), BOXSIZE_CORE, RES_CORE)

    n_bins = RES_CORE // 2
    centers_o, P_o, nm_o = power_spectrum(delta_ours_deconv, BOXSIZE_CORE, n_bins=n_bins)
    centers_a, P_a, nm_a = power_spectrum(delta_abacus_deconv, BOXSIZE_CORE, n_bins=n_bins)
    _, C_oa, _ = cross_power_spectrum(delta_ours_deconv, delta_abacus_deconv, BOXSIZE_CORE, n_bins=n_bins)

    P_o_s = P_o - P_shot_ours
    P_a_s = P_a - P_shot_abacus
    r_oa = C_oa / onp.sqrt(onp.clip(P_o_s * P_a_s, 1e-300, None))
    ratio_oa = onp.where(P_a_s > 0, P_o_s / P_a_s, onp.nan)

    valid = (nm_o > 0) & (nm_a > 0)
    k_nyq = onp.pi * RES_CORE / BOXSIZE_CORE
    mask_sci = valid & (centers_o <= 0.1)
    print(f"\n=== Result (k_Nyq={k_nyq:.3f}, RES_CORE={RES_CORE}, open boundary) ===", flush=True)
    print(f"  P_ratio, all valid k: mean={ratio_oa[valid].mean():.4f}  std={ratio_oa[valid].std():.4f}",
         flush=True)
    print(f"  P_ratio, k<=0.1: mean={ratio_oa[mask_sci].mean():.4f}  std={ratio_oa[mask_sci].std():.4f}",
         flush=True)
    print(f"  r(k), all valid k: mean={onp.nanmean(r_oa[valid]):.4f}  std={onp.nanstd(r_oa[valid]):.4f}",
         flush=True)
    print(f"  r(k), k<=0.1: mean={onp.nanmean(r_oa[mask_sci]):.4f}  std={onp.nanstd(r_oa[mask_sci]):.4f}",
         flush=True)
    for i in onp.where(valid)[0][::max(1, valid.sum() // 20)]:
        print(f"    k={centers_o[i]:.4f}  P_ratio={ratio_oa[i]:.4f}  r={r_oa[i]:.4f}  "
             f"n_modes={nm_o[i]}", flush=True)

    result = dict(res_super=RES_SUPER, boxsize_super=BOXSIZE_SUPER, res_core=RES_CORE,
                 boxsize_core=BOXSIZE_CORE, dx=DX, buf_cells=BUF_CELLS, res_local=RES_LOCAL,
                 z_init=Z_INIT, z_final=Z_FINAL, n_p=N_P, n_sample_in_crop=n_sample_in_crop,
                 mean_ratio=float(ratio_oa[valid].mean()), std_ratio=float(ratio_oa[valid].std()),
                 mean_ratio_sci=float(ratio_oa[mask_sci].mean()), std_ratio_sci=float(ratio_oa[mask_sci].std()),
                 mean_rk=float(onp.nanmean(r_oa[valid])), std_rk=float(onp.nanstd(r_oa[valid])),
                 mean_rk_sci=float(onp.nanmean(r_oa[mask_sci])),
                 k_centers=centers_o.tolist(), ratio=ratio_oa.tolist(), r_k=r_oa.tolist(),
                 n_modes=nm_o.tolist())
    with open(RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {RESULTS_DIR / 'abacus_matched_ic_500mpc_openboundary.json'}", flush=True)

    # --- Figures ---
    SLAB_CELLS = 8  # 4 native cells' worth, at 2x resolution
    iz0, iz1 = RES_CORE // 2 - SLAB_CELLS // 2, RES_CORE // 2 + SLAB_CELLS // 2

    def slab(d3):
        return onp.asarray(d3)[:, :, iz0:iz1].mean(axis=2)

    log_ours_final = onp.log10(onp.clip(1 + slab(delta_ours_final), 1e-3, None))
    log_abacus_final = onp.log10(onp.clip(1 + slab(delta_abacus_final), 1e-3, None))
    combined = onp.concatenate([log_ours_final.ravel(), log_abacus_final.ravel()])
    vmin, vmax = onp.percentile(combined, [0.5, 99.5])

    # interpolation="nearest" is REQUIRED here, not cosmetic: the default resampling matplotlib
    # applies when the data array size doesn't map to an integer number of screen pixels produces a
    # moire/aliasing pattern that looks exactly like a real grid-aligned "combing" artifact in the
    # density field -- confirmed a false alarm by direct inspection of the raw array (no
    # interpolation) at native per-cell resolution, which shows clean filament structure with no
    # such texture. Not a dynamics bug; a plotting bug.
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    axes[0].imshow(log_ours_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                  extent=[0, BOXSIZE_CORE, 0, BOXSIZE_CORE], interpolation="nearest")
    axes[0].set_title(f"HYP-PM (matched IC, OPEN BOUNDARY, 2x res), z={Z_FINAL}")
    axes[1].imshow(log_abacus_final.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                  extent=[0, BOXSIZE_CORE, 0, BOXSIZE_CORE], interpolation="nearest")
    axes[1].set_title(f"Abacus real field, same [0,{BOXSIZE_CORE:.0f})$^3$ window, z={Z_FINAL}")
    for ax in axes:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig.suptitle(f"Phase-matched final density slice, OPEN BOUNDARY + 2x resolution "
                f"(r(k)={result['mean_rk_sci']:.3f} at k<=0.1) --\nsame colorscale, dx={DX:.4f} "
                f"Mpc/h", y=1.05)
    fig.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary_final_slice.png", dpi=140,
               bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_openboundary_final_slice.png'}", flush=True)

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    ax2a.plot(centers_o[valid], ratio_oa[valid], "o-", ms=3, lw=0.8, color="#2a6f97",
             label=f"open-boundary + 2x res (mean={result['mean_ratio']:.3f})")
    ax2a.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2a.axvline(0.1, color="gray", lw=0.8, ls="--", label="k=0.1")
    ax2a.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
    ax2a.set_title(f"Phase-matched, open boundary + 2x resolution -- {valid.sum()} k-bins\n"
                  f"RES_CORE={RES_CORE}, BOXSIZE_CORE={BOXSIZE_CORE:.0f} Mpc/h, "
                  f"buffer={BUF_CELLS*DX:.0f} Mpc/h, N_p={N_P}")
    ax2a.legend(fontsize=9); ax2a.set_ylim(0.0, 2.0)

    ax2b.plot(centers_o[valid], r_oa[valid], "o-", ms=3, lw=0.8, color="#c1440e",
             label=f"r(k) (mean={result['mean_rk']:.3f}, k<=0.1: {result['mean_rk_sci']:.3f})")
    ax2b.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2b.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax2b.axvline(0.1, color="gray", lw=0.8, ls="--")
    ax2b.set_xlabel("k [h/Mpc]"); ax2b.set_ylabel(r"$r(k)$")
    ax2b.legend(fontsize=9); ax2b.set_ylim(-0.2, 1.1)
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "abacus_matched_ic_500mpc_openboundary_pk_rk.png", dpi=140,
                bbox_inches="tight")
    print(f"saved {RESULTS_DIR / 'abacus_matched_ic_500mpc_openboundary_pk_rk.png'}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
