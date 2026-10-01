"""A2 -- in-loop adaptive softening. Byte-for-byte copy of `abacus_realphase_wholebox_vs_abacus_
res768.run_no_split_lowmem_fp32safe`'s own control flow, with the density SOURCE and the FORCE
GATHER both replaced by the adaptive (variable-width, per-particle) kernel of `adaptive_deposit.py`
-- `sigma_p` recomputed from the CURRENT deformation (`x_mid`) at every step.

Momentum conservation (section 3.2): using the SAME kernel (same sigma_p field) for deposit and
gather makes the effective pair interaction `W_i*G*W_j`; since convolution commutes and G is
symmetric for a converged relaxation solve, `W_i*G*W_j=W_j*G*W_i` so `F_ij=-F_ji` exactly. This is
NOT a per-particle force multiplier (which the brief explicitly flags as momentum-breaking) --
`adaptive_gather` mirrors `adaptive_deposit`'s own weights exactly, both computed fresh from the
same `x_mid`/`sigma_p` each step.

Reversibility: `F` (hence `sigma_p`) is recomputed from CURRENT positions every step -- stateless,
no history carried, so this does not touch the existing single-step reversibility argument any
differently than the existing (fixed-kernel) force does.
"""
import gc

import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from discodj.core.scatter_and_gather import gather as discodj_gather

from deformation import wrap_pm, deformation_tensor, invariants_from_F
from adaptive_deposit import (compute_sigma_p, adaptive_deposit, adaptive_gather,
                              bspline_deposit, bspline_gather)
from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched


def _zero_nyquist_modes(delta):
    """Zero every Fourier mode with ANY axis at that axis's own Nyquist bin (res even, standard
    rfftn layout: axis 0/1 Nyquist is index res//2; the last (rfft) axis's own Nyquist is simply
    its final bin). Session-2, fourth follow-up critique's own proposed exact mechanism test for
    the momentum drift -- see `run_no_split_adaptive_softening`'s own `zero_nyquist` docstring."""
    res = delta.shape[0]
    assert res % 2 == 0, "Nyquist-plane zeroing assumes an even grid resolution"
    delta_hat = jnp.fft.rfftn(delta)
    nyq = res // 2
    delta_hat = delta_hat.at[nyq, :, :].set(0.0)
    delta_hat = delta_hat.at[:, nyq, :].set(0.0)
    delta_hat = delta_hat.at[:, :, -1].set(0.0)  # last rfft bin along the transformed axis = Nyquist
    return jnp.fft.irfftn(delta_hat, s=(res, res, res)).astype(delta.dtype)


def _sigma_p_from_positions(x_flat, q_flat, res_particle, dx_part, boxsize, S, eJ, sigma_min,
                            dx_mesh):
    x_grid = x_flat.reshape(res_particle, res_particle, res_particle, 3)
    q_grid = q_flat.reshape(res_particle, res_particle, res_particle, 3)
    psi = wrap_pm(x_grid - q_grid, boxsize)
    F = deformation_tensor(psi, dx_part, boxsize)
    _, _, _, J = invariants_from_F(F)
    # `dx_mesh` (Session-2 follow-up critique, a real bug fix): the cap must be expressed in the
    # DEPOSIT mesh's own cell size (`res_pm`'s `dx`), not `dx_part` -- see `compute_sigma_p`'s own
    # docstring for the full derivation and the confirmed `1.5x`-`2.0x` overshoot this fixes.
    sigma_p = compute_sigma_p(J, dx_part, S=S, sigma_min=sigma_min, eJ=eJ, dx_mesh=dx_mesh)
    return sigma_p.reshape(-1)


def run_no_split_adaptive_softening(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize, res_pm,
                                    a_ini, a_end, n_bullfrog_steps, res_particle, S=4, eJ=1e-3,
                                    sigma_min=None, cs=1.0, tau=None, safety=0.9, dtype_num=32,
                                    check_momentum=True, deposit_chunk=4_000_000, use_cic=False,
                                    freeze_sigma_step0=False, kernel="gaussian",
                                    zero_nyquist=False):
    """`use_cic` (Session-2 control, per a domain-expert critique): when True, the adaptive
    deposit/gather calls are replaced by DISCO-DJ's own plain CIC `scatter`/`gather` (same
    `worder=2`, same chunking granularity), with EVERYTHING else in this driver -- schedule,
    field_subcycle, chunking structure, dtypes -- held byte-for-byte identical. This isolates
    whether an anomaly seen with `use_cic=False` lives in the LAUNCHER/CODE PATH (in which case it
    reproduces here too) or is specific to the adaptive kernel itself (in which case this control
    run should reproduce the established CIC baseline cleanly).

    `freeze_sigma_step0` (Session-2 critique, A2 test #2): when True, `sigma_p` is computed ONCE
    from the initial (`x` at step 0, i.e. `q + D_i*grad_phi_ini`) deformation and held FIXED for
    every subsequent step, instead of being recomputed from the CURRENT (evolving Eulerian) `x_mid`
    every step. This tests the critique's hypothesis #2 directly: if `sigma(J)` recomputed from
    live Eulerian state is a positive feedback loop (overdense -> smaller sigma -> stronger force
    -> more overdense), freezing it at step 0 (a purely Lagrangian/IC-derived quantity) removes the
    loop while keeping the same per-particle sigma SPREAD -- if the uniform low-k excess vanishes
    with this flag, the mechanism is the design (evolving-state feedback), not a code bug, and the
    fix is tying sigma to Lagrangian J (from the ICs) rather than the evolved deformation.

    `kernel` (Session-2 critique, principled fix for the truncated-Gaussian renormalization
    defect): `"gaussian"` (default, unchanged) or `"bspline"` -- replaces `adaptive_deposit`/
    `adaptive_gather`'s Gaussian weight with `adaptive_deposit.bspline_deposit`/`bspline_gather`'s
    cubic B-spline (exact compact support at r=2*sigma_p, an EXACT partition of unity over its own
    native support, confirmed by direct measurement to retain ~100.0+/-0.5% of its mass at S=6 over
    sigma_p/dx in [1.0,1.5] -- vs the Gaussian's measured 31.8%-87.0% at the SAME range -- so the
    per-particle `w_sum` renormalization is a tiny quadrature correction here, not a multi-x
    rescue that couples the kernel to sub-cell offset). Same `sigma_p` field (from
    `compute_sigma_p`, unchanged) is reused as the B-spline's own smoothing length `h_p`; `S`
    should be passed as 6 (not the Gaussian arm's default 4) when using this kernel, per the
    critique's own sizing at this project's sigma_p/dx_mesh range.

    `zero_nyquist` (Session-2, fourth follow-up critique -- the proposed EXACT mechanism for the
    momentum drift): for a REAL field, Fourier modes at `+k`/`-k` cancel in `sum_p F_p` (odd
    gradient kernel x even, real `G(k)|rho(k)|^2`) EXCEPT on the Nyquist plane, which is self-
    conjugate and has no partner to cancel against -- a residual proportional to the Nyquist-plane
    power, growing as the configuration clusters (matches the observed drift's own growth with
    clustering, precision-independence, and kernel-independence exactly). When True, zeros every
    Fourier mode with ANY axis at that axis's own Nyquist bin (an FFT round-trip on the deposited
    density, applied identically regardless of `use_cic`/kernel choice) before the field solve --
    if the drift vanishes with this flag, the mechanism is confirmed exactly, not just plausible."""
    dx = boxsize / res_pm  # the FORCE MESH's own cell size (dx_mesh), NOT dx_part -- kept as a
                          # separate name deliberately: a Session-2 critique correctly flagged the
                          # earlier docstring wording here ("one ANALYSIS/force-mesh cell") as
                          # genuinely ambiguous between dx_part and dx_mesh; verified directly
                          # (not assumed) that `sigma_min=dx` (this line) stays BELOW
                          # `compute_sigma_p`'s own `hi=(S/4)*dx_part` for every config this
                          # project uses (RES_PM>=RES_PART always), so the clamp is not inverted
                          # in practice -- but the ambiguity was real and worth removing.
    dx_part = boxsize / res_particle
    if sigma_min is None:
        sigma_min = dx  # one FORCE-MESH cell for the in-loop (force) deposit -- no hard
                        # aliasing floor is strictly needed in-loop (the relaxation solve applies
                        # its own smoothing below dx_mesh), but a floor at dx keeps this arm
                        # directly comparable in spirit to A1's own choice.
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    if tau is None:
        raise ValueError("tau must be supplied")
    q_flat = q  # keep the ORIGINAL Lagrangian grid for computing psi=x-q every step

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    def adaptive_density(x_flat, sigma_p_flat):
        # float32 throughout (matching this project's established "float32 for production"
        # convention, e.g. `scatter_batched`) -- NOT float64: a persistent float64 (res_pm,)*3
        # accumulator PLUS `adaptive_deposit`'s own internal float64 scan-carry mesh (same shape)
        # is 2x8GB=16GB+ at res_pm=1024 alone, which OOM'd a 40GB GPU in combination with the rest
        # of the per-step state. float32 halves both, and per-particle deposit/gather accuracy at
        # S<=6 terms does not need float64 (this project's own CIC deposits are float32 in every
        # other production driver already).
        if use_cic:
            delta = scatter_batched(x_flat, x_flat.shape[0], res_pm, boxsize, dtype_num, 2,
                                    deposit_chunk).astype(dtype)
        else:
            deposit_fn = bspline_deposit if kernel == "bspline" else adaptive_deposit
            mesh = jnp.zeros((res_pm,) * 3, dtype=dtype)
            n = x_flat.shape[0]
            for lo in range(0, n, deposit_chunk):
                hi = min(lo + deposit_chunk, n)
                mesh = mesh + deposit_fn(x_flat[lo:hi].astype(dtype),
                                        sigma_p_flat[lo:hi].astype(dtype), 1.0, res_pm,
                                        boxsize, S=S)
            rho_bar = n / (res_pm ** 3)
            delta = ((mesh / rho_bar) - 1.0).astype(dtype)
        if zero_nyquist:
            delta = _zero_nyquist_modes(delta)
        return delta

    def adaptive_force_gather(acc_grid, x_flat, sigma_p_flat):
        # Cast each mesh-shaped field ONCE per axis, outside the chunk loop -- the original
        # version re-cast the FULL res_pm^3 field to float64 inside the chunk loop (~67 chunks x
        # 3 axes = 201 redundant 8GB casts at res_pm=1024), which is what actually triggered the
        # OOM (the gather itself only READS the field; it does not need accumulation precision).
        n = x_flat.shape[0]
        if use_cic:
            return jnp.stack([
                discodj_gather(acc_grid[ax].astype(dtype), x_flat, n_part_tot=n, res=res_pm,
                              boxsize=boxsize, dtype_num=dtype_num, worder=2,
                              chunk_size=deposit_chunk)
                for ax in range(3)
            ], axis=-1)
        gather_fn = bspline_gather if kernel == "bspline" else adaptive_gather
        out = []
        for ax in range(3):
            field_ax = acc_grid[ax].astype(dtype)
            vals = jnp.zeros(n, dtype=dtype)
            for lo in range(0, n, deposit_chunk):
                hi = min(lo + deposit_chunk, n)
                vals = vals.at[lo:hi].set(gather_fn(
                    field_ax, x_flat[lo:hi].astype(dtype),
                    sigma_p_flat[lo:hi].astype(dtype), res_pm, boxsize, S=S))
            out.append(vals)
        return jnp.stack(out, axis=-1)

    sigma_p0 = _sigma_p_from_positions(x, q_flat, res_particle, dx_part, boxsize, S, eJ, sigma_min,
                                      dx_mesh=dx)
    delta0 = adaptive_density(x, sigma_p0)
    phi = hyppm_driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    frozen_sigma_p = sigma_p0 if freeze_sigma_step0 else None
    if freeze_sigma_step0:
        print("    [A2] freeze_sigma_step0=True -- sigma_p fixed at step-0 (Lagrangian) value "
             "for every step", flush=True)
    del delta0
    if not freeze_sigma_step0:
        del sigma_p0
    gc.collect()

    from hyppm.operators import gradient
    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x
        if freeze_sigma_step0:
            sigma_p = frozen_sigma_p
        else:
            sigma_p = _sigma_p_from_positions(x_mid, q_flat, res_particle, dx_part, boxsize, S, eJ,
                                              sigma_min, dx_mesh=dx)
        delta_actual = adaptive_density(x_mid, sigma_p)
        jax.block_until_ready(delta_actual)
        gc.collect()
        jax.clear_caches()  # release the ~67-chunk deposit's own compiled-executable/scratch
                            # buffers BEFORE field_subcycle's own large scan allocation -- found
                            # necessary this session: without this, step 2 at res_pm=1024 OOM'd
                            # inside field_subcycle itself (an established, otherwise-unmodified
                            # baseline call) even though step 1 and step 0's init succeeded, i.e.
                            # residual per-chunk XLA state from the adaptive deposit was competing
                            # with field_subcycle's own memory need one step later.

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n])
        del delta_actual

        acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(3)]
        A_mid = adaptive_force_gather(acc_grid, x_mid, sigma_p)
        del acc_grid

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        if check_momentum:
            # Session-2 critique, A2 test #1: report EVERY step, not just step 0 -- a broken
            # deposit/gather pair symmetry (from the truncated-Gaussian renormalization coupling
            # the kernel to sub-cell offset) is expected to DRIFT over steps, not stay flat; a
            # single step-0 check cannot distinguish a clean pairing from a drifting one.
            mean_A = jnp.mean(A_mid, axis=0)
            rms_A = jnp.sqrt(jnp.mean(A_mid ** 2))
            momentum_ratio = float(jnp.linalg.norm(mean_A) / rms_A)
            tag = "OK" if momentum_ratio < 1e-6 else "WARNING"
            print(f"    [A2] step {n} momentum ratio={momentum_ratio:.3e} ({tag})", flush=True)

        del x_mid, pi, A_mid
        if not freeze_sigma_step0:
            del sigma_p
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
