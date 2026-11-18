"""Shared constants/utilities for the HEFT_FORWARD_MODEL.md program (H0-H6).

Production config for this whole program (H0.4-driven choice, see heft_h0_gates.py):
  BOXSIZE=1000 Mpc/h, RES_PARTICLE=512 (Quijote's own native particle grid, fixed by the data),
  RES_PM=768 (force mesh) -- ratio 768/512=1.5, deliberately NON-COMMENSURATE (H0.4 forbids the
  project's own usual RES_PM=1024/RES_PART=512=2x default specifically because 2x is exactly the
  checkerboard-artifact ratio). worder=3 (TSC) for every deposit, per H0.4.

Reuses, unmodified: `abacus_realphase_wholebox_vs_abacus_res768.py`'s `scatter_batched`,
`deconvolve_full`, `power_and_cross`, `run_no_split_lowmem_fp32safe`; `quijote_realphase_
wholebox_compare.py`'s cached `q_grid_512.npy`/`gp_grid_512.npy`/meta; `collapse_roc.py`'s FoF
catalog; `deformation.py`'s invariants/mu/s3.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)  # CLAUDE.md standing convention: "float64 for gates
# (JAX_ENABLE_X64=1)". Was previously only set inside build_cosmo(), so any script that never
# calls build_cosmo() (heft_h3_fit.py, heft_operators.py's advect_operators, etc.) silently ran
# every `scatter()` TSC deposit in float32 whenever the shell's own JAX_ENABLE_X64 env var was
# unset -- found via H0.9's own branch-3 diagnosis (T_O_lap catastrophically off, erratic across
# Lambda) on a fresh node/shell that never sourced an env script setting this. O_lap's own
# real-space amplitude at low k is suppressed by ~k^2 relative to O_delta, small enough that
# float32 roundoff from the rest of the deposit pipeline plausibly swamped its true signal --
# exactly the kind of construction bug this gate exists to catch. Moved to module level (not
# just inside build_cosmo()) so importing heft_common ALONE now guarantees x64, unconditionally.
import jax.numpy as jnp

DiscoDJ = _optional('discodj', 'DiscoDJ')

QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
WHOLEBOX_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(QUIJOTE_DIR / "meta.json") as f:
    QUIJOTE_META = json.load(f)

BOXSIZE = float(QUIJOTE_META["BoxSize"])          # 1000.0 Mpc/h
RES_PARTICLE = int(QUIJOTE_META["N_grid"])        # 512 -- Quijote's own native particle grid
RES_PM = 768                                      # force mesh -- 1.5x RES_PARTICLE, non-commensurate
WORDER = 3                                        # TSC, H0.4
DX_PART = BOXSIZE / RES_PARTICLE                  # 1.953125 Mpc/h
DX_MESH = BOXSIZE / RES_PM                        # 1.302083 Mpc/h
K_NYQ_PART = onp.pi * RES_PARTICLE / BOXSIZE      # 1.60850 h/Mpc
K_NYQ_MESH = onp.pi * RES_PM / BOXSIZE            # 2.41274 h/Mpc

Z_INIT = 127.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.0
A_END = 1.0
N_P = 16                                          # project-wide default (CLAUDE.md)
CS = 1.0

QUIJOTE_COSMO_KWARGS = dict(
    Omega_c=QUIJOTE_META["Omega_m"] - QUIJOTE_META["Omega_b"],
    Omega_b=QUIJOTE_META["Omega_b"],
    h=QUIJOTE_META["h"],
    n_s=QUIJOTE_META["n_s"],
    sigma8=QUIJOTE_META["sigma_8"],
)

# (2026-11-17) under HYPPM_PHYSICS=diffpm the dict follows the configured cosmology (HYPPM_COSMO_PARAMS, hyppm/physics.py); its NAME is
# historical -- every engine module reads the cosmology from here.
from hyppm import physics as _ph_cosmo  # noqa: E402
_ph_cosmo.apply_cosmo(QUIJOTE_COSMO_KWARGS)

M_P = 6.6e11  # Msun/h, established elsewhere in this project for dx_part=1.953, Omega_m=0.3175


def build_cosmo():
    """DISCO-DJ Cosmology object with timetables computed, Quijote fiducial params.
    HYPPM_PHYSICS=diffpm (default since 2026-11-16, hyppm/physics.py; HYPPM_COSMO overrides this part alone): the DiffPM cosmology object instead (diffpm/cosmology.py: no DISCO-DJ; same method names;
    growth tables accurate to 1e-11 where DISCO-DJ's are ~1e-5), and with it DiffPM's own BullFrog coefficients (driver.bullfrog_schedule
    dispatches on the object). A ~1e-4 change of the kick coefficients: gate before defaulting, pin when defaulted."""
    from hyppm import physics as _ph
    if ENV.get("HYPPM_COSMO", "diffpm" if _ph.diffpm_on() else "discodj") == "diffpm":
        diffpm = _ph.import_diffpm()
        if _ph.cosmo_params_dict() is not None:            # the configured cosmology, with every CosmoParams field (dark-energy / growth model)
            return diffpm.Cosmology(diffpm.CosmoParams.from_dict(_ph.cosmo_params_dict()))
        k = QUIJOTE_COSMO_KWARGS
        return diffpm.Cosmology(diffpm.CosmoParams(h=k["h"], Omega_m=k["Omega_c"] + k["Omega_b"], Omega_b=k["Omega_b"], n_s=k["n_s"],
                                                   sigma8=k["sigma8"], w0=k.get("w0", -1.0), wa=k.get("wa", 0.0)))
    jax.config.update("jax_enable_x64", True)
    dj = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=QUIJOTE_COSMO_KWARGS,
                 precision="double").with_timetables()
    return dj.cosmo


def pi_to_velocity(pi, a, cosmo):
    """Convert BullFrog canonical momentum pi = dPsi/dD to physical peculiar velocity [km/s].

    Derivation: v_pec = a * dPsi/dt = a * (dPsi/dD)(dD/dt) = a * pi * (dD/da)(da/dt)
                       = a^2 * H(a) * (dD/da) * pi,  H(a) = H_0 E(a), H_0 = 100 [km/s/Mpc]
                       (the "Mpc/h + km/s + H0=100-numeric" convention -- h cancels exactly
                       when pi/Psi are expressed in Mpc/h, as they are throughout this project).

    Validated (heft_h0_gates.py H0.7 sidebar): applying this at a=a_ini to pi0=grad_phi_ini_grid
    (exact at 1LPT) reproduces Quijote's own real `vel_IC.npy` to 0.34% RMS relative error,
    correlation 0.999994 per component -- not derived-and-assumed, checked against real data.
    """
    dD_da = float(cosmo.Dplusda(a))
    E_a = float(cosmo.E(a))
    prefac = (a ** 2) * 100.0 * E_a * dD_da
    return pi * prefac


def wrap_pm(d, boxsize=BOXSIZE):
    """Minimum-image wrap of a periodic difference into [-boxsize/2, boxsize/2)."""
    return d - boxsize * onp.round(d / boxsize)


def wrap_pm_diff(d, boxsize=BOXSIZE):
    """Differentiable minimum-image wrap: same VALUE as `wrap_pm` (`round()` is not
    differentiable, but the wrap itself is a piecewise-constant shift by an integer multiple of
    `boxsize`), with `jax.lax.stop_gradient` on the (non-differentiable, integer-valued) shift
    count -- `d/dx wrap_pm_diff(x) = 1` exactly everywhere except the measure-zero set where the
    shift count itself jumps (a true discontinuity in `wrap_pm` too, not introduced here). Needed
    for any future PRODUCTION-scale differentiable forward model in this program, where particle
    displacements can exceed +/-boxsize/2 (unlike the small P1-P3 test config, where they never
    do -- see `heft_diff_forward.py`'s own docstring, which this fix removes the flag on)."""
    n = jax.lax.stop_gradient(jnp.round(d / boxsize))
    return d - boxsize * n


def load_q_grid():
    """Lagrangian grid q(i,j,k) = (i,j,k)*DX_PART, (512,512,512,3) float32/64."""
    return onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")


def load_gp_grid():
    """Bare (D=1-normalized) Zel'dovich gradient field grad(phi_lin), (512,512,512,3)."""
    return onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")


# Session 8/9: directly-measured Eulerian halo bias (cross-correlation and auto-ratio against
# O_1, k<0.05, real FoF halos N_part>=50) -- the reference value that caught the delta_L sign bug
# (build_delta_L was returning +div(Psi) instead of the correct -div(Psi); 1+b_delta from the
# wide-band constant-b_i fit came out 0.31-0.43, wildly inconsistent with this directly-measured
# range, before the fix). Kept as a permanent reference and asserted at runtime by
# `assert_b_delta_sane` below -- any future b_delta fit (at ANY Lambda/k_fit) should have
# `1+b_delta` fall in a physically plausible neighborhood of this range, not exactly reproduce it
# (a wide-band constant fit is not a pure k->0 measurement), but a sign flip or order-of-magnitude
# miss should trip this assertion immediately rather than silently propagate for sessions.
B_E_REFERENCE_LOW_K = (1.73, 1.80)  # (cross-correlation estimator, auto-ratio estimator)


def assert_b_delta_sane(b_delta, context=""):
    """Runtime check for the sec 11 standing rule (Session 9): a fitted parameter with a known
    analytic limit must have that limit checked before its value is trusted. `1+b_delta` should
    be POSITIVE and of order the directly-measured b_E (`B_E_REFERENCE_LOW_K`) -- a sign flip
    (1+b_delta < 0, or << 1 the way the pre-fix bug gave 0.3) means something is wrong with the
    delta_L convention or the fit, not that the halo population changed bias sign."""
    one_plus_b = 1.0 + b_delta
    lo, hi = B_E_REFERENCE_LOW_K
    if not (0.5 * lo <= one_plus_b <= 2.0 * hi):
        raise AssertionError(
            f"assert_b_delta_sane{f' ({context})' if context else ''}: 1+b_delta={one_plus_b:.4f} "
            f"is far outside the directly-measured Eulerian bias range {B_E_REFERENCE_LOW_K} -- "
            f"check the delta_L sign convention (heft_h3_fit.build_delta_L / "
            f"heft_s6_h5_pilot.build_delta_L_from_gp) before trusting this fit.")


def metadata_block(**overrides):
    """H0.7: every field/result carries its own convention. Base 7 required keys, extend via
    overrides (e.g. redshift=0.0, k_fit=0.6)."""
    base = dict(
        growth_convention="d_L scaled to z=0 (D(a=1)=1 normalization; bare Zel'dovich gradient "
                          "field grad_phi_ini_grid = disp_IC/D(a_ini) divided by growth factor)",
        smoothing_filter_type="sharp-k (top-hat in Fourier space)",
        lambda_h_mpc=None,
        length_unit="Mpc/h (comoving)",
        mesh=dict(res_particle=RES_PARTICLE, res_pm=RES_PM, boxsize=BOXSIZE, worder=WORDER),
        redshift=None,
        deposit_kernel="TSC (worder=3)",
        b_E_reference_low_k=B_E_REFERENCE_LOW_K,
    )
    base.update(overrides)
    return base
