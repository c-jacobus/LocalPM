"""SR6-style zero-limit-exactness check for the NEW `stencil_pm_driver` wrapper (SR6 itself
already covers the isolated `short_range_force`). At `w=0` the driver delegates directly to
`run_no_split_lowmem_fp32safe`, so it is bit-for-bit by construction -- checked here anyway, at
small (cheap) toy scale, before the expensive SR8 production sweep is trusted. Also exercises a
real `w=3` smoke test (finite, momentum-conserving, and visibly different from `w=0`) using the
CORRECTED (add-Delta_F-to-acc) design.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from stencil_pm_driver import run_no_split_lowmem_fp32safe_stencil
from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS


def main():
    res = 32
    # dx must match the CALIBRATION's own dx (RES_PM=1024/BOXSIZE=1000 -> dx=0.9765625) --
    # Delta_F(r) is a function of physical r calibrated against a SPECIFIC mesh's own PM-pair-
    # force residual; using it at a different dx_mesh is a real config mismatch, not portable.
    boxsize = res * (1000.0 / 1024.0)
    cs = 1.0
    n_p = 4
    rng = onp.random.default_rng(7)
    q_grid = onp.stack(onp.meshgrid(*[onp.arange(res) * (boxsize / res)] * 3, indexing="ij"),
                      axis=-1).astype(onp.float32)
    gp_grid = (rng.normal(size=(res, res, res, 3)) * 0.05).astype(onp.float32)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=QUIJOTE_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(cs, 2 * onp.pi / boxsize))
    a_ini, a_end = 1.0 / 128.0, 1.0

    def fresh_inputs():
        # `run_no_split_lowmem_fp32safe`'s own `pi = grad_phi_ini.astype(dtype)` is a NO-OP alias
        # (not a copy) when dtypes already match, and `kick_drift_batched`-family functions DONATE
        # that buffer (`_dynamic_update_slice0(..., donate_argnums=(0,))`) -- so reusing the SAME
        # q_j/gp_j JAX arrays across two separate driver calls leaves the second call reading a
        # deleted buffer. Rebuild fresh arrays (a genuinely new device buffer) for every call.
        q_j = jnp.asarray(onp.array(q_grid.reshape(-1, 3)), dtype=jnp.float32)
        gp_j = jnp.asarray(onp.array(gp_grid.reshape(-1, 3)), dtype=jnp.float32)
        return q_j, gp_j

    gm_j = jnp.float32(0.0)

    q_j, gp_j = fresh_inputs()
    out_ref = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, boxsize, res, a_ini, a_end,
                                           n_p, cs=cs, tau=tau, dtype_num=32,
                                           check_momentum=False)
    dummy_r = onp.array([0.0, 1.0])
    dummy_f = onp.array([0.0, 0.0])
    q_j, gp_j = fresh_inputs()
    out_stencil = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, boxsize, res, res, a_ini, a_end, n_p,
        w=0, r_arr_ext=dummy_r, delta_f_ext=dummy_f,
        cs=cs, tau=tau, dtype_num=32, check_momentum=False, verbose=False)

    pos_ref = onp.asarray(out_ref["pos"]); pos_stencil = onp.asarray(out_stencil["pos"])
    pi_ref = onp.asarray(out_ref["pi"]); pi_stencil = onp.asarray(out_stencil["pi"])
    max_pos_diff = float(onp.max(onp.abs(pos_ref - pos_stencil)))
    max_pi_diff = float(onp.max(onp.abs(pi_ref - pi_stencil)))
    print(f"w=0 zero-limit check: max|pos diff|={max_pos_diff:.3e}, max|pi diff|={max_pi_diff:.3e}",
         flush=True)
    # w=0 delegates directly to the SAME `run_no_split_lowmem_fp32safe` call -- in principle
    # bit-for-bit, but calling that function twice in one process (confirmed via a standalone
    # determinism check, STENCIL_RESULTS.md) already shows ~1e-5-level differences from ordinary
    # GPU floating-point non-associativity (non-deterministic reduction order across separate
    # dispatches) -- a PRE-EXISTING property of the untouched driver, not introduced by this
    # module. Gate on that known noise floor (1e-4), not literal bitwise equality.
    passed = max_pos_diff < 1e-4 and max_pi_diff < 1e-4
    print(f"REGRESSION CHECK: {'PASS (within known GPU-nondeterminism floor)' if passed else 'FAIL'}",
         flush=True)

    # Driver-level zero-limit check (the domain-expert critique's own "cheapest decisive test" --
    # SR6 as originally run only exercised the ISOLATED force function; `w=0` delegates around
    # the stencil wiring entirely, so neither one actually verified `kick_drift_batched_with_
    # stencil`'s own reshape/batch/add-to-acc plumbing does nothing when Delta_F==0 through the
    # FULL stencil code path at w>0). w=3 with delta_f_ext forced to all zeros MUST reproduce the
    # w=0 baseline (within the same GPU-nondeterminism floor as above), or the wiring itself is
    # broken independent of any physics question.
    from short_range_lagrangian import load_delta_f_table
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(boxsize / res)
    delta_f_zero = onp.zeros_like(delta_f_ext)
    q_j, gp_j = fresh_inputs()
    out_w3_zero = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, boxsize, res, res, a_ini, a_end, n_p,
        w=3, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_zero,
        cs=cs, tau=tau, dtype_num=32, check_momentum=True, verbose=False)
    pos_w3_zero = onp.asarray(out_w3_zero["pos"])
    max_wiring_diff = float(onp.max(onp.abs(pos_w3_zero - pos_ref)))
    print(f"w=3, Delta_F==0 through the FULL stencil path vs w=0 baseline: "
         f"max|pos diff|={max_wiring_diff:.3e} (should be within the same ~1e-4 GPU-noise floor)",
         flush=True)
    print(f"WIRING CHECK: {'PASS' if max_wiring_diff < 1e-4 else 'FAIL'}", flush=True)

    # Real w=3 smoke test (corrected add-to-acc design): finite, momentum-conserving (checked
    # via the driver's own check_momentum=True path, not just eyeballed), and visibly different
    # from w=0 -- confirms the stencil is doing something, at a SANE (not blown-up) magnitude.
    q_j, gp_j = fresh_inputs()
    out_w3 = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, boxsize, res, res, a_ini, a_end, n_p,
        w=3, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext,
        cs=cs, tau=tau, dtype_num=32, check_momentum=True, verbose=True)
    pos_w3 = onp.asarray(out_w3["pos"])
    finite = bool(onp.all(onp.isfinite(pos_w3)))
    changed = float(onp.max(onp.abs(pos_w3 - pos_ref)))
    rel_changed = changed / boxsize
    print(f"w=3 smoke test: finite={finite}, max|pos_w3 - pos_ref|={changed:.3e} "
         f"({rel_changed:.3e} x boxsize -- should be nonzero, O(1) or smaller, not O(1e2+))",
         flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
