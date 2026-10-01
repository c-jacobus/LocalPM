"""SMOOTHED_LPT_MESH.md Phase 0 -- the GO/NO-GO viability measurement. No new machinery, no GPU
dynamics: everything here runs from `Psi^(1)`, `Psi^(2)` already computed by `local_2lpt.fft_2lpt`.

Construction (sec 3, using this project's own established names: `psi_1`=`Psi^(1)`, `psi_2_ex`=
`Psi^(2)`, `D`=growth_D, `E`=growth_E):

  mesh map (smoothed, k<k_s):    X_s(q) = q + D(a)*psi_1_s(q) + E(a)*psi_2_s(q)
  "real" displacement (proxy):   Psi(q) = D(a)*psi_1(q)   + E(a)*psi_2_ex(q)     [full, unsmoothed
                                                                                   2LPT -- the best
                                                                                   proxy for the
                                                                                   true nonlinear
                                                                                   displacement
                                                                                   available without
                                                                                   running a full
                                                                                   N-body/PM step,
                                                                                   exactly per the
                                                                                   design brief's own
                                                                                   "Phase 0 needs no
                                                                                   new machinery"
                                                                                   framing]
  deformation tensor:            F^i_a = delta^i_a + d_a[D*psi_1_s + E*psi_2_s]^i
  Jacobian:                      J_s = det(F)
  residual:                      xi = Psi - Psi_s (= D*psi_1_s+E*psi_2_s)
  offset:                        eta = F^-1 @ xi

`psi_1_s`/`psi_2_s` are the k<k_s LOW-PASS-FILTERED versions of `psi_1`/`psi_2_ex` (Gaussian or
sharp-k). `a_ref`: "growing" uses D(a_end)/E(a_end) on the SMOOTHED fields too (so xi contains only
the filtered-OUT small-scale power); "frozen" uses D(a_ref)/E(a_ref) fixed at an earlier epoch on
the smoothed fields while `Psi` (the "real" displacement) still uses D(a_end)/E(a_end) -- so xi
also picks up the large-scale growth DIFFERENCE between a_ref and a_end (sec 4.3's own prediction:
growing should win).

All four §4.2 quantities (items 1-3 here; item 4, the momentum residual, needs the Phase-1
operator and is deferred there) are measured AT a_end, per the brief's own explicit instruction
(`J_s` is worst at a_end since D grows ~50x from z=99 to z=0).
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from abacus_chunked_highres_compare import fourier_downsample

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822,
                           sigma8=0.8105)
ABACUS_COSMO_KWARGS = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736,
                          n_s=0.9649, sigma8=0.8079)

Z_INIT_DEFAULT = 49.0
Z_INIT_ABACUS = 99.0


def build_delta_ini_fiducial(res, boxsize, cosmo_kwargs, seed=0):
    dj0 = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
          .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    fdelta = dj0._ics["fphi"] * (-sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    return jnp.asarray(onp.asarray(jnp.fft.irfftn(jnp.asarray(fdelta), s=(res, res, res))))


def build_delta_ini_abacus(res, boxsize):
    cached = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres/abacus_z0.2_res512.npz")
    # Reuse the native RES=512 z=0.2 REDUCTION only as a stand-in when the true z_init=99 IC field
    # is not what's needed -- for Phase 0 we actually want the INITIAL (linear, bare) density, so
    # load Abacus's own real ic_dens_N576 instead (matches abacus_ic_recovery_test.py's own path).
    ic_path = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000/ic_dens_N576.asdf"
    import asdf
    with asdf.open(ic_path, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    delta_ic = fourier_downsample(density_576, res)
    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=ABACUS_COSMO_KWARGS, precision="double")
               .with_timetables())
    D_i = float(forcesplit.growth_D(dj_cosmo.cosmo, 1.0 / (1.0 + Z_INIT_ABACUS)))
    delta_true = delta_ic / D_i
    return jnp.asarray(delta_true), dj_cosmo.cosmo


def lowpass_filter(field_hat, kmag, k_s, shape):
    if shape == "gaussian":
        w = onp.exp(-0.5 * (kmag / k_s) ** 2)
    elif shape == "sharpk":
        w = (kmag <= k_s).astype(onp.float64)
    else:
        raise ValueError(shape)
    return field_hat * w[..., None]


def compute_F_and_eta(psi_1, psi_2_ex, D_end, E_end, D_ref, E_ref, k_s, shape, order, dx, kmag,
                      k_vecs):
    """Returns (J_s, eta_over_dx) flattened arrays over the whole grid."""
    res = psi_1.shape[0]
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2)) if order == "2lpt" else None

    psi_1_s_hat = lowpass_filter(psi_1_hat, kmag, k_s, shape)
    psi_1_s = jnp.fft.irfftn(psi_1_s_hat, s=(res, res, res), axes=(0, 1, 2))
    if order == "2lpt":
        psi_2_s_hat = lowpass_filter(psi_2_hat, kmag, k_s, shape)
        psi_2_s = jnp.fft.irfftn(psi_2_s_hat, s=(res, res, res), axes=(0, 1, 2))
    else:
        psi_2_s = jnp.zeros_like(psi_1_s)
        psi_2_ex = jnp.zeros_like(psi_1)

    # Mesh-map displacement (uses a_ref's own D,E on the SMOOTHED fields) and its gradient tensor.
    Psi_s_mesh = D_ref * psi_1_s + E_ref * psi_2_s
    # "Real" (full, unsmoothed 2LPT) displacement at a_end.
    Psi_full = D_end * psi_1 + E_end * psi_2_ex

    # F^i_a = delta_ia + d_a Psi_s_mesh^i, via local central differences (2nd order), matching
    # this project's own operators.gradient convention exactly.
    def grad_axis(field_component, axis):
        return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)

    # Plain elementwise 3x3 entries (NOT a stacked (res,res,res,3,3) array + jnp.linalg.det/solve
    # -- that batched-linalg path hit a real XLA autotuning failure at res=384, "No valid config
    # found" for the internal transpose fusion. Closed-form Cramer's-rule det/inverse avoids the
    # batched-linalg primitive entirely: cheaper, and side-steps the compiler bug.)
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s_mesh[..., i], a) for a in range(3)]
        for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F

    J_s = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
          + F02 * (F10 * F21 - F11 * F20))

    xi = Psi_full - Psi_s_mesh  # (res,res,res,3)
    x0, x1, x2 = xi[..., 0], xi[..., 1], xi[..., 2]
    J_s_safe = jnp.where(J_s != 0, J_s, 1.0)
    # Cramer's rule: eta_a = det(F with column a replaced by xi) / det(F).
    eta0 = (x0 * (F11 * F22 - F12 * F21) - F01 * (x1 * F22 - F12 * x2)
           + F02 * (x1 * F21 - F11 * x2)) / J_s_safe
    eta1 = (F00 * (x1 * F22 - F12 * x2) - x0 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * x2 - x1 * F20)) / J_s_safe
    eta2 = (F00 * (F11 * x2 - x1 * F21) - F01 * (F10 * x2 - x1 * F20)
           + x0 * (F10 * F21 - F11 * F20)) / J_s_safe
    eta = jnp.stack([eta0, eta1, eta2], axis=-1)
    eta_mag = jnp.linalg.norm(eta, axis=-1)

    return onp.asarray(J_s).ravel(), onp.asarray(eta_mag).ravel() / dx


def run_config(tag, delta_ini, boxsize, cosmo, a_end, a_ref_frozen, k_s_fracs, shapes, orders):
    res = delta_ini.shape[0]
    dx = boxsize / res
    k_nyq = onp.pi / dx
    D_end = float(forcesplit.growth_D(cosmo, a_end))
    E_end = float(forcesplit.growth_E(cosmo, a_end))
    D_frozen = float(forcesplit.growth_D(cosmo, a_ref_frozen))
    E_frozen = float(forcesplit.growth_E(cosmo, a_ref_frozen))
    print(f"[{tag}] res={res} dx={dx:.3f} k_Nyq={k_nyq:.4f} a_end={a_end} D(a_end)={D_end:.4f} "
         f"E(a_end)={E_end:.4f}  a_ref_frozen={a_ref_frozen} D(a_ref)={D_frozen:.4f}", flush=True)

    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    kmag = jnp.asarray(kmag)

    rows = []
    for order in orders:
        for shape in shapes:
            for a_ref_mode in ["growing", "frozen"]:
                D_ref, E_ref = (D_end, E_end) if a_ref_mode == "growing" else (D_frozen, E_frozen)
                for k_s_frac in k_s_fracs:
                    k_s = k_s_frac * k_nyq
                    t0 = time.time()
                    J_s, eta_over_dx = compute_F_and_eta(psi_1, psi_2_ex, D_end, E_end, D_ref,
                                                         E_ref, k_s, shape, order, dx, kmag, k_vecs)
                    min_Js = float(J_s.min())
                    if min_Js > 0:
                        Jinv3 = J_s ** (-1.0 / 3.0)
                        p50, p99, p999, pmax = onp.percentile(Jinv3, [50, 99, 99.9, 100])
                    else:
                        p50 = p99 = p999 = pmax = float("inf")
                    frac_eta_gt_05 = float(onp.mean(eta_over_dx > 0.5))
                    frac_eta_gt_1 = float(onp.mean(eta_over_dx > 1.0))
                    n_neg = int(onp.sum(J_s <= 0))
                    row = dict(order=order, shape=shape, a_ref_mode=a_ref_mode,
                             k_s_frac=float(k_s_frac), k_s=float(k_s), min_Js=min_Js,
                             p50_Jinv3=float(p50), p99_Jinv3=float(p99), p999_Jinv3=float(p999),
                             max_Jinv3=float(pmax), frac_eta_gt_05=frac_eta_gt_05,
                             frac_eta_gt_1=frac_eta_gt_1, n_neg_Js=n_neg)
                    rows.append(row)
                    print(f"  [{order:>4s} {shape:>7s} {a_ref_mode:>7s} k_s/kNyq={k_s_frac:.3f}] "
                         f"min_Js={min_Js:.4f} p99.9(J^-1/3)={p999:.3f} "
                         f"frac|eta|/dx>0.5={frac_eta_gt_05:.4f} n_neg={n_neg}  "
                         f"({time.time()-t0:.1f}s)", flush=True)

    return dict(tag=tag, res=res, boxsize=boxsize, dx=dx, k_nyq=k_nyq, a_end=a_end,
               a_ref_frozen=a_ref_frozen, rows=rows)


def sweep_a_end(tag, delta_ini, boxsize, cosmo, z_end_list, k_s_fracs):
    """Follow-up per sec 4.4: if no k_s works at a_end=1 (or whatever the target epoch is), find
    the z at which the GO window opens -- "the single most useful number Phase 0 can produce" for
    a design that fails at its target epoch. ZA-only + Gaussian + growing only (the doc's own
    recommended, most-favorable starting point) to keep this affordable."""
    res = delta_ini.shape[0]
    dx = boxsize / res
    k_nyq = onp.pi / dx
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))

    rows = []
    for z_end in z_end_list:
        a_end = 1.0 / (1.0 + z_end)
        D_end = float(forcesplit.growth_D(cosmo, a_end))
        E_end = float(forcesplit.growth_E(cosmo, a_end))
        best_row = None
        for k_s_frac in k_s_fracs:
            k_s = k_s_frac * k_nyq
            J_s, eta_over_dx = compute_F_and_eta(psi_1, psi_2_ex, D_end, E_end, D_end, E_end, k_s,
                                                 "gaussian", "za", dx, kmag, k_vecs)
            min_Js = float(J_s.min())
            frac_05 = float(onp.mean(eta_over_dx > 0.5))
            n_neg = int(onp.sum(J_s <= 0))
            go = (min_Js > 0.2) and (frac_05 < 0.01) and (n_neg == 0)
            row = dict(z_end=z_end, a_end=a_end, D_end=D_end, k_s_frac=float(k_s_frac),
                     min_Js=min_Js, frac_eta_gt_05=frac_05, n_neg_Js=n_neg, go=go)
            rows.append(row)
            if go and (best_row is None):
                best_row = row
        status = f"GO at k_s/kNyq={best_row['k_s_frac']:.3f}" if best_row else "NO-GO (no k_s works)"
        print(f"  [{tag}] z_end={z_end:.2f} (a_end={a_end:.4f}, D={D_end:.4f}): {status}", flush=True)
    return rows


def main():
    t0 = time.time()
    k_s_fracs = onp.geomspace(0.05, 1.0, 12)
    shapes = ["gaussian", "sharpk"]
    orders = ["za", "2lpt"]

    all_results = []

    # --- Config 1: fiducial (res_pm=192, boxsize=1000, default cosmology, z_init=49->z=0) ---
    print("=== Building fiducial config (res=192, boxsize=1000) ===", flush=True)
    dj_fid = (DiscoDJ(dim=3, res=4, boxsize=1000.0, cosmo=DEFAULT_COSMO_KWARGS, precision="double")
             .with_timetables())
    delta_ini_fid = build_delta_ini_fiducial(192, 1000.0, DEFAULT_COSMO_KWARGS, seed=0)
    a_ini_fid = 1.0 / (1.0 + Z_INIT_DEFAULT)
    res1 = run_config("fiducial_res192_box1000", delta_ini_fid, 1000.0, dj_fid.cosmo, 1.0,
                      a_ini_fid * 3, k_s_fracs, shapes, orders)  # frozen a_ref: an early-ish epoch
    all_results.append(res1)
    print(f"fiducial config done, {time.time()-t0:.1f}s total", flush=True)

    # --- Config 2: Abacus-matched (res=384, boxsize=2000, real Abacus IC, z_init=99->z=0.2) ---
    print("\n=== Building Abacus-matched config (res=384, boxsize=2000) ===", flush=True)
    delta_ini_ab, cosmo_ab = build_delta_ini_abacus(384, 2000.0)
    a_ini_ab = 1.0 / (1.0 + Z_INIT_ABACUS)
    a_end_ab = 1.0 / (1.0 + 0.2)
    res2 = run_config("abacus_res384_box2000", delta_ini_ab, 2000.0, cosmo_ab, a_end_ab,
                      a_ini_ab * 3, k_s_fracs, shapes, orders)
    all_results.append(res2)
    print(f"Abacus config done, {time.time()-t0:.1f}s total", flush=True)

    # --- Follow-up per sec 4.4: at a_end=1 (fiducial) both criteria failed everywhere -- find
    # the z at which the GO window opens (or confirm it never does), ZA+Gaussian+growing only. ---
    print("\n=== a_end sweep (fiducial config, ZA+Gaussian+growing only) ===", flush=True)
    k_s_fracs_fine = onp.geomspace(0.02, 1.0, 30)
    z_end_list = [0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 9.0, 19.0, 49.0]
    a_end_sweep_rows = sweep_a_end("fiducial", delta_ini_fid, 1000.0, dj_fid.cosmo, z_end_list,
                                   k_s_fracs_fine)

    with open(RESULTS_DIR / "lpt_mesh_viability_a_end_sweep.json", "w") as f:
        json.dump(a_end_sweep_rows, f, indent=2)

    with open(RESULTS_DIR / "lpt_mesh_viability.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
