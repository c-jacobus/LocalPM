"""Higher-resolution Abacus forward-model comparison via CHUNKING: res_pm=768 on the FULL 2000
Mpc/h box OOMs (documented, `abacus_forward_model_compare.py`'s own RESULTS.md section) because
`run_no_split_production`'s BullFrog loop is unrolled, materializing 6 copies of every mesh-shaped
temporary. This sidesteps that entirely by running a much smaller region -- a 1 Gpc/h CORE +
100 Mpc/h buffer chunk, at RES_SUPER=512 (dx=3.90625, finer than the res_pm=384 test's dx=5.208,
and ALREADY validated at this exact scale by `checkpointed_multi_chunk.py`, "the res_super=512
seed-variance continuation on this session's 40GB-A100-only node") -- reusing that project's own
established open-boundary/2LPT-ghost buffered-subbox machinery (`run_open_buffered_subbox_general_
checkpointed`), monkey-patched onto THIS config (RES_SUPER/BOXSIZE_SUPER/A_INI/A_END/N_P/CS/TAU are
plain module-level globals in `buffer_width_test`, resolved by bare-name lookup in the DEFINING
module's own namespace at call time -- verified by reading the source -- so patching `bwt.X` from
here propagates correctly into `checkpointed_multi_chunk.py`'s calls, which do `import
buffer_width_test as bwt` and reference `bwt.X` throughout, not a bound-at-import copy).

Three-way comparison, all sharing the SAME real phases (Abacus's own actual `ic_dens_N576`, not an
independent synthetic realization -- this is what makes a genuine r(k) meaningful here, unlike the
res_pm=384/768 P(k)-only comparisons, which used our own independent RNG realization):
  1. OUR method: the open-boundary buffered chunk above (local hyperbolic-relaxation force).
  2. DISCO-DJ's own native reference: the SAME core region (no buffer) evolved as an independent
     periodic box, but with the FORCE computed by `DiscoDJ.evaluate_acceleration(psi, method="pm",
     grad_kernel_order=4, ...)` -- a PURE function of the particle displacement alone (verified in
     `lightcone_512_spectral_reference.py`'s own docstring: no `_ics`/`_lpt` state, no domain
     re-solve), reused via a hand-written BullFrog loop identical in structure to that script's
     own `run_spectral_reference`. Deliberately NOT `with_external_ics(phi=...)` + a fresh
     `with_lpt()` -- that path was tried and found CATASTROPHICALLY wrong for this exact purpose
     (`NOTES_512_pk_comparison_RESUME.md`, task #100: re-solves 2LPT growth as a different
     elliptic problem on the smaller boxsize, `max|diff gp|=772` vs signal `35`).
  3. Abacus's own REAL z=0.2 output (field_rv_A+halo_rv_A, the same 68-slab reduction validated in
     `abacus_density_reduction.py`, rerun at RES_PM=512 to match this chunk's own resolution,
     CIC-deconvolved, then cropped in REAL SPACE to the same [0,1000)^3 corner as the other two).

Zel'dovich-ONLY ICs (psi_2_ex=0) throughout: Abacus's real `ic_dens` is already time-evolved to
their own z_init=99, and `psi_1` computed from it via `fft_2lpt` is ALREADY the correct physical
displacement at that epoch (linear in delta, verified to machine precision against Abacus's own
`ic_disp` earlier this session) -- but `psi_2_ex` is QUADRATIC in phi1, so a z_init=99-scaled input
gives it an implicit, unresolved growth-scaling ambiguity (flagged, not fixed, in
`abacus_ic_compare.py`). Using Zel'dovich-only sidesteps this exactly; G6 (this project's own
dedicated ablation) already showed the 2nd-order term barely matters after 6 BullFrog steps.

To feed `psi_1` (already-physical at a_ini=1/100) into `driver.initial_state`'s own convention
(which expects a bare, UNIT-GROWTH kernel and multiplies by D(a_ini) itself), divide by
`growth_D(cosmo, a_ini)` once here -- so the internal multiplication exactly reproduces the
already-correct physical value.

Downsamples Abacus's native ic_dens_N576 to N=512 via EXACT Fourier-domain truncation (keep only
|k_index|<=256 per axis before the smaller inverse FFT) -- a lossless resample within this
comparison's own k<0.3 band, since RES=512's own Nyquist (k=0.804) is far above it.
"""
import time
import json
import gc
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacusnbody.data.asdf as abasdf  # noqa: F401  -- registers the blosc ASDF decompressor
import asdf
from abacusnbody.data.read_abacus import read_asdf

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

from hyppm.ic.local_2lpt import fft_2lpt
import buffer_width_test as bwt
import checkpointed_multi_chunk as cmc

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")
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

BOXSIZE_SUPER = 2000.0
RES_SUPER = 512
DX = BOXSIZE_SUPER / RES_SUPER  # 3.90625
RES_CORE = 256
BOXSIZE_CORE = RES_CORE * DX  # 1000.0
BUFFER_MPC = 100.0
BUF_CELLS = int(round(BUFFER_MPC / DX))  # 26
Z_INIT_ABACUS = 99.0
A_INI = 1.0 / (1.0 + Z_INIT_ABACUS)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)
N_P = 6
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))


def fourier_downsample(delta, n2):
    """Exact frequency-domain truncation: keep |k_index|<=n2//2 per axis, inverse-FFT at n2. This
    is lossless (not approximate) for any mode already inside the smaller grid's own Nyquist --
    verified below via a mean/low-k-mode preservation check before trusting it further."""
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0
    X = onp.fft.fftn(onp.asarray(delta))
    half = n2 // 2
    idx = onp.r_[0:half + 1, n1 - half + 1:n1]  # keep DC..+half and -(half-1)..-1 (n2 even)
    Y = X[onp.ix_(idx, idx, idx)]
    # numpy's ifftn normalizes by the SMALLER size (n2), but the extracted coefficients are still
    # scaled as an n1-point transform's own raw sum -- correct by (n2/n1)**3 (verified directly: a
    # band-limited test cosine survives to 8.9e-16 with this factor, is off by exactly 2x per axis
    # without it).
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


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

    delta_512 = fourier_downsample(density_576, RES_SUPER)
    print(f"downsampled 576->{RES_SUPER}: mean_576={density_576.mean():.3e} "
         f"mean_512={delta_512.mean():.3e} std_576={density_576.std():.4f} "
         f"std_512={delta_512.std():.4f}, {time.time()-t0:.1f}s", flush=True)
    del density_576
    gc.collect()

    psi_1, _ = fft_2lpt(jnp.asarray(delta_512), BOXSIZE_SUPER, aliased=True)  # psi_1 is IDENTICAL
    # regardless of aliased -- only S2 (discarded, Zel'dovich-only) differs; aliased=True just
    # skips the unneeded 3/2-rule padding for it.
    psi_1 = onp.asarray(psi_1)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D(a_ini={A_INI:.4f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini = psi_1 / D_ai  # rescale so driver.initial_state's own D_i*grad_phi_ini reproduces
                                 # the already-physical psi_1 exactly

    dj_grid = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    q_grid = onp.asarray(dj_grid.q).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)

    onp.savez(out_path, q_grid=q_grid, gp_grid=grad_phi_ini)
    print(f"saved to {out_path}, {time.time()-t0:.1f}s", flush=True)
    return q_grid, grad_phi_ini


def run_our_method(q_grid, gp_grid, force=False):
    out_path = CACHE_DIR / f"our_method_res{RES_SUPER}_buf{int(BUFFER_MPC)}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"]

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

    gm_grid = onp.zeros_like(gp_grid)  # Zel'dovich-only

    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    res_local = hi - lo
    n_part_full = RES_SUPER ** 3
    n_part_local = res_local ** 3
    chunk_size_full = n_part_full // 64
    chunk_size_local = n_part_local // 8 if n_part_local % 8 == 0 else None

    t0 = time.time()
    print(f"running our method: res_super={RES_SUPER}, res_local={res_local}, lo={lo}, hi={hi}, "
         f"n_part_full={n_part_full}, n_part_local={n_part_local}", flush=True)
    x_local, n_part_local_out, boxsize_local, res_local_out = \
        cmc.run_open_buffered_subbox_general_checkpointed(
            cosmo, jnp.asarray(q_grid), jnp.asarray(gp_grid), jnp.asarray(gm_grid),
            lo, hi, lo, hi, lo, hi, use_checkpoint=True,
            chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full)
    x_local = onp.asarray(x_local)
    print(f"our method done, {time.time()-t0:.1f}s, pos.shape={x_local.shape}, "
         f"boxsize_local={boxsize_local}, res_local={res_local_out}", flush=True)

    onp.savez(out_path, pos=x_local, boxsize_local=boxsize_local, res_local=res_local_out)
    return x_local


def run_discodj_reference(q_grid, gp_grid, force=False):
    out_path = CACHE_DIR / f"discodj_reference_res{RES_CORE}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"]

    q_core = q_grid[0:RES_CORE, 0:RES_CORE, 0:RES_CORE, :].reshape(-1, 3)
    gp_core = gp_grid[0:RES_CORE, 0:RES_CORE, 0:RES_CORE, :].reshape(-1, 3)
    gm_core = onp.zeros_like(gp_core)
    n_part = q_core.shape[0]

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)

    q_j = jnp.asarray(q_core)
    gp_j = jnp.asarray(gp_core)
    gm_j = jnp.asarray(gm_core)

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_j, gp_j, gm_j, A_INI)
    q_kept = q_j

    dj_min = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS, precision="double")
    chunk_size = n_part // 64

    t0 = time.time()
    print(f"running DISCO-DJ spectral reference: res_core={RES_CORE}, n_part={n_part}", flush=True)
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        psi_mid = x_mid - q_kept
        A_mid = dj_min.evaluate_acceleration(psi_mid, method="pm", antialias=0,
                                             grad_kernel_order=4, laplace_kernel_order=0,
                                             res_pm=RES_CORE, worder=2, deconvolve=False,
                                             chunk_size=chunk_size)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
        print(f"  step {n+1}/{N_P} done, {time.time()-t0:.1f}s", flush=True)

    x = onp.asarray(x)
    print(f"DISCO-DJ reference done, {time.time()-t0:.1f}s", flush=True)
    onp.savez(out_path, pos=x)
    return x


def build_abacus_ground_truth(force=False):
    out_path = CACHE_DIR / f"abacus_z0.2_res{RES_SUPER}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        d = onp.load(out_path)
        return d["delta_deconv"], float(d["P_shot"])

    import glob

    def iter_slab_files():
        for kind in ("field_rv_A", "halo_rv_A"):
            files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/{kind}/{kind}_*.asdf"))
            for f in files:
                yield kind, f

    t0 = time.time()
    mesh = jnp.zeros((RES_SUPER,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process at res_pm={RES_SUPER}", flush=True)
    for i, (kind, fn) in enumerate(files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_SUPER / 2.0
        n = pos.shape[0]
        n_sample_total += n
        w = jnp.full((n, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, RES_SUPER, BOXSIZE_SUPER, dtype_num=64, worder=2,
                       weight=w)
        if i % 20 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {kind} n={n}, {time.time()-t0:.1f}s", flush=True)

    rho_bar = float(jnp.mean(mesh))
    delta = mesh / rho_bar - 1.0
    print(f"rho_bar={rho_bar:.4f}  delta_bar={float(jnp.mean(delta)):.3e}  "
         f"n_sample_total={n_sample_total}, {time.time()-t0:.1f}s", flush=True)

    n_true_implied = n_sample_total / SUBSAMPLE_FRAC
    n_true_density = n_true_implied / BOXSIZE_SUPER ** 3
    P_shot = 1.0 / (SUBSAMPLE_FRAC * n_true_density)

    dx = BOXSIZE_SUPER / RES_SUPER
    shape = delta.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE_SUPER, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2
    f_delta = onp.fft.rfftn(onp.asarray(delta))
    f_deconv = f_delta / W ** 2
    delta_deconv = onp.fft.irfftn(f_deconv, s=shape)
    print(f"deconvolved, {time.time()-t0:.1f}s", flush=True)

    onp.savez(out_path, delta_deconv=delta_deconv.astype(onp.float32), P_shot=P_shot,
             n_sample_total=n_sample_total)
    return delta_deconv, P_shot


def deposit_core(pos, n_part_local_expected, res_local, boxsize_local, res_core, buf_cells=0):
    """Deposit flat positions onto a res_local mesh, slice out the inner [buf:buf+res_core) core."""
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta_full = scatter(mesh0, jnp.asarray(pos), pos.shape[0], res_local, boxsize_local,
                         dtype_num=64, worder=2)
    delta_full = onp.asarray(delta_full)
    if buf_cells > 0:
        return delta_full[buf_cells:buf_cells + res_core, buf_cells:buf_cells + res_core,
                          buf_cells:buf_cells + res_core]
    return delta_full


def main():
    t0 = time.time()
    print(f"=== Abacus chunked high-res compare: RES_SUPER={RES_SUPER}, RES_CORE={RES_CORE}, "
         f"BUF_CELLS={BUF_CELLS}, dx={DX:.5f}, z_init={Z_INIT_ABACUS}->z_final={Z_FINAL} ===",
         flush=True)

    q_grid, gp_grid = build_super_box_kernels()
    print(f"super-box kernels ready, {time.time()-t0:.1f}s", flush=True)

    pos_ours = run_our_method(q_grid, gp_grid)
    print(f"our method ready, {time.time()-t0:.1f}s", flush=True)

    pos_discodj = run_discodj_reference(q_grid, gp_grid)
    print(f"discodj reference ready, {time.time()-t0:.1f}s", flush=True)

    delta_abacus_full, P_shot_abacus = build_abacus_ground_truth()
    delta_abacus_core = onp.asarray(delta_abacus_full)[0:RES_CORE, 0:RES_CORE, 0:RES_CORE]
    print(f"abacus ground truth ready, {time.time()-t0:.1f}s", flush=True)

    res_local = RES_CORE + 2 * BUF_CELLS
    boxsize_local = res_local * DX
    delta_ours_core = deposit_core(pos_ours, res_local ** 3, res_local, boxsize_local, RES_CORE,
                                   buf_cells=BUF_CELLS)
    delta_discodj_core = deposit_core(pos_discodj, RES_CORE ** 3, RES_CORE, BOXSIZE_CORE, RES_CORE,
                                      buf_cells=0)
    print(f"cores deposited, {time.time()-t0:.1f}s", flush=True)

    n_part_sim = RES_CORE ** 3
    P_shot_sim = BOXSIZE_CORE ** 3 / n_part_sim

    centers_o, P_o, nm_o = power_spectrum(delta_ours_core, BOXSIZE_CORE, n_bins=30)
    centers_d, P_d, nm_d = power_spectrum(delta_discodj_core, BOXSIZE_CORE, n_bins=30)
    centers_a, P_a, nm_a = power_spectrum(delta_abacus_core, BOXSIZE_CORE, n_bins=30)
    _, C_oa, _ = cross_power_spectrum(delta_ours_core, delta_abacus_core, BOXSIZE_CORE, n_bins=30)
    _, C_da, _ = cross_power_spectrum(delta_discodj_core, delta_abacus_core, BOXSIZE_CORE, n_bins=30)

    P_o_s = P_o - P_shot_sim
    P_d_s = P_d - P_shot_sim
    P_a_s = P_a - P_shot_abacus

    r_oa = C_oa / onp.sqrt(onp.clip(P_o_s * P_a_s, 1e-300, None))
    r_da = C_da / onp.sqrt(onp.clip(P_d_s * P_a_s, 1e-300, None))
    Pratio_oa = P_o_s / P_a_s
    Pratio_da = P_d_s / P_a_s

    result = dict(res_super=RES_SUPER, res_core=RES_CORE, buf_cells=BUF_CELLS, dx=DX,
                 boxsize_core=BOXSIZE_CORE, z_init=Z_INIT_ABACUS, z_final=Z_FINAL, n_p=N_P,
                 k=centers_o.tolist(), n_modes=nm_o.tolist(),
                 P_ratio_ours=Pratio_oa.tolist(), P_ratio_discodj=Pratio_da.tolist(),
                 one_minus_r_ours=(1 - r_oa).tolist(), one_minus_r_discodj=(1 - r_da).tolist())

    with open(RESULTS_DIR / "abacus_chunked_highres_compare.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'k':>10s} {'P_ratio_ours':>14s} {'P_ratio_discodj':>16s} {'1-r_ours':>12s} "
         f"{'1-r_discodj':>12s} {'n_modes':>8s}", flush=True)
    for i in range(len(centers_o)):
        if nm_o[i] > 0:
            print(f"{centers_o[i]:10.5f} {Pratio_oa[i]:14.4f} {Pratio_da[i]:16.4f} "
                 f"{1-r_oa[i]:12.4e} {1-r_da[i]:12.4e} {nm_o[i]:8d}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
