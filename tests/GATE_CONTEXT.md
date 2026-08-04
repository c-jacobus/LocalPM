# Shared context for writing Gate B / C / E tests

This is scratch reference material for implementing the remaining gate tests. It is not part
of the shipped design; do not import it or treat it as authoritative over DESIGN.md or the
actual hyppm/DISCO-DJ source -- if anything here conflicts with the real source, the source wins.

## hyppm module API (already implemented and reviewed -- call these, do not reimplement)

- `hyppm.operators`: `apply_laplacian(phi, dx)`, `gradient(phi, dx, axis)`, `lambda_max(dx)`,
  `assemble_dense(n, dx, dim=3)` (Gate A only, N<=16**3).
- `hyppm.hyperbolic`: `step(phi, phi_prev, delta_res, dx, deta, cs, tau) -> (phi_next, phi)`,
  `step_inverse(phi_next, phi, delta_res, dx, deta, cs, tau) -> (phi, phi_prev)`,
  `max_stable_deta(dx, cs, safety=0.9)`, `critical_damping(cs, k_split) -> tau`.
- `hyppm.forcesplit`:
  - `extract_kernels(lpt_psi) -> (grad_phi_ini, grad_inv_mu2)` -- pass `dj._lpt.psi` after
    `dj.with_lpt(n_order=2, exact_growth=True)`. Both mesh-shaped (res,res,res,3); flatten with
    `.reshape(-1, 3)` to match particle ordering (particles sit exactly on the Lagrangian grid q).
  - `growth_D(cosmo, a)`, `growth_E(cosmo, a)`, `a_of_D(cosmo, D)`.
  - `psi_2lpt(D, E, grad_phi_ini, grad_inv_mu2)` -- the 2LPT DISPLACEMENT (for building reference
    particle positions).
  - `acc_2lpt(D, E, grad_phi_ini, grad_inv_mu2)` -- the analytic long-range FORCE (Rampf/List/Hahn
    Eq. 3.13); same kernels, different second-order coefficient than psi_2lpt (E vs E - D^2). Do
    not confuse the two.
  - `residual_density(pos, q, D, E, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, dtype_num=64, worder=2)`
    -> delta_res = CIC(pos) - CIC(q + psi_2lpt(...)).
  - `hyperbolic_acceleration(phi_res, pos, dx, boxsize, res_pm, dtype_num=64, worder=2)` -- LOCAL
    central-difference gradient of phi_res, CIC-gathered. Works for ANY phi_res field, split or
    unsplit.
  - `total_acceleration(pos, q, D, E, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm, ...)`
    = acc_2lpt(...) + hyperbolic_acceleration(...).
- `hyppm.driver`:
  - `bullfrog_schedule(cosmo, a_ini, a_end, n_steps, dtype_num=64) -> dict` with "alpha", "beta",
    "ddrift1", "ddrift2" (length n_steps, numpy-convertible via float()), and "all_a", "all_D"
    (length n_steps+1, numpy arrays) -- the BullFrog step-boundary grid in scale factor / growth D.
    Reuses DISCO-DJ's own `DKDPiIntegrator.bullfrog()` weights UNMODIFIED.
  - `conformal_time_increments(cosmo, a_nodes, n_sub=4096) -> numpy array` of Delta-eta (h^-1 Mpc)
    between consecutive a_nodes. This is the PHYSICAL conformal time, NOT DISCO-DJ's internal
    "superconformal time" (different normalization) -- never use `cosmo.a_to_superconft` or
    `cosmo.compute_superconft` for CFL/subcycle bookkeeping.
  - `subcycle_counts(cosmo, all_a, dx, cs, safety=0.9, min_m=4) -> (m_n: list[int], deta_n: array)`.
    Raises ValueError if any m_n < min_m ("fail loudly", DESIGN.md sec 5).
  - `initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini) -> (x0, pi0)`, 2LPT ICs, flat
    (n_part_tot, 3) each. pi = d(Psi)/dD (BullFrog's momentum convention; Pi_to_velocity is the
    identity map in DISCO-DJ's DKDPiIntegrator).
  - `fft_poisson_solve(delta, boxsize) -> phi` -- ONE-OFF FFT solve of grad^2 phi = delta. The
    ONLY place an FFT is used in the actual solve path (initial warm start); also legitimate to
    reuse this as the "FFT reference" DISCO-DJ Poisson solve for gate comparisons (Gates C/E
    explicitly compare against DISCO-DJ's FFT solve as ground truth).
  - `field_subcycle(phi, phi_prev, delta_res, dx, deta, cs, tau, m, inverse=False) -> (phi, phi_prev)`
    -- runs m field substeps with a FROZEN delta_res (recomputed once per BullFrog step, not per
    substep).
  - `bullfrog_kick_forward(x0, pi0, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res, dx,
    boxsize, res_pm, alpha, beta, ddrift1, ddrift2, dtype_num=64, worder=2) -> (x1, pi1)`.
  - `bullfrog_kick_inverse(...)` -- exact inverse of the above (same signature, x1/pi1 in, x0/pi0 out).
  - `run(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, n_bullfrog_steps, cs,
    k_split=None, tau=None, safety=0.9, dtype_num=64, worder=2, collect_all=False,
    force_kernels=None) -> dict` with "pos", "pi", "a" (final; "history" if collect_all=True).
    `force_kernels=(zeros_like(grad_phi_ini), zeros_like(grad_inv_mu2))` runs the "unsplit
    hyperbolic, no analytic long-range force" ablation (needed for Gate B) while still starting
    from realistic 2LPT initial conditions -- it only zeroes the FORCE/residual-density kernels,
    not the IC kernels (which are separate arguments and unaffected).
- `hyppm.diagnostics`: `power_spectrum(delta, boxsize, n_bins=None) -> (k, Pk, Nmodes)`,
  `cross_power_spectrum(delta1, delta2, boxsize, n_bins=None) -> (k, Pk12, Nmodes)`,
  `cross_correlation_coefficient(delta1, delta2, boxsize, n_bins=None) -> (k, r_k, Nmodes)`,
  `transfer_function(delta, delta_ref, boxsize, n_bins=None) -> (k, T_k, Nmodes)`,
  `fractional_growth_error(delta, delta_lin, boxsize, n_bins=None) -> (k, |T_k - 1|, Nmodes)`,
  `find_k_split(k, error, threshold=0.01) -> float` (first k crossing threshold, linearly
  interpolated; inf if never crossed), `linearly_grown_field(delta_ini, growth_ratio)`.

## DISCO-DJ API needed (verified against source, not guessed)

- `discodj.cosmology.cosmology.Cosmology(Omega_c, Omega_b, h, sigma8, n_s, dtype_num=64)`
  -- MUST call `cosmo = cosmo.compute_timetables(None)` before any growth/time lookup
  (Dplus, get_interpolated_property, etc. raise/misbehave without it -- actually
  get_interpolated_property auto-computes default timetables if missing, but
  `DKDPiIntegrator.bullfrog()` reads `cosmo._timetables["Dplus_unnormed_at_1"]` directly and
  will KeyError if timetables were never computed -- always call compute_timetables explicitly).
  Planck18EEBAOSN-like values: `Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822,
  sigma8=0.8105`.
- High-level pipeline (`discodj.disco_dj.DiscoDJ`), for a FULL simulation with realistic ICs and
  a comparison FFT/BullFrog run:
  ```python
  from discodj import DiscoDJ
  dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=dict(Omega_c=..., Omega_b=..., h=..., n_s=..., sigma8=...),
              precision="double")  # "double" -> dtype_num=64
  dj = (dj.with_timetables()
          .with_linear_ps(transfer_function="Eisenstein-Hu")  # bundled; "DiscoEB" needs a separate
                                                               # `discoeb` package, NOT installed here
          .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
          .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
  grad_phi_ini, grad_inv_mu2 = dj._lpt.psi["psi_1"], dj._lpt.psi["psi_2_ex"]  # mesh-shaped (res,res,res,3)
  q = dj.q.reshape(-1, 3)  # Lagrangian grid, flat, same particle ordering as the kernels above
  cosmo = dj.cosmo  # already has timetables computed
  ```
  For a HIGHER-order LPT reference (Gate C needs 3LPT/4LPT), call
  `dj.with_lpt(n_order=3, exact_growth=True)` or `n_order=4`, then get the displacement at a given
  scale factor via `dj.evaluate_lpt_psi_at_a(a, n_order=N, exact_growth=True)` (sums orders 1..N).
  For DISCO-DJ's own reference BullFrog run (FFT force, Gates C/E comparison), use
  `dj.run_nbody(a_ini=..., a_end=..., n_steps=..., time_var="D", stepper="bullfrog", method="pm",
  res_pm=..., antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2, deconvolve=False,
  nlpt_order_ics=2, convert_to_numpy=False) -> (X_final, P_final, a_final)`.
- `discodj.core.grids.get_lagrangian_grid_vectors(dim, res, boxsize, with_jax=True) -> list` of
  1D grid vectors (use `dj.q` instead when you already have a `DiscoDJ` object -- simpler).
- `discodj.core.grids.get_fourier_grid(shape, boxsize, sparse_k_vecs=True, full=False,
  relative=False, dtype_num=64, with_jax=True) -> {"|k|":..., "k_vecs":...}`.
- `discodj.core.kernels.inv_laplace_kernel(k_vecs, order=0, with_jax=True)` = -1/k^2 (DC mode
  zeroed); `gradient_kernel(k_vecs, axis, order=0, with_jax=True)` = ik.
- `discodj.core.scatter_and_gather.scatter(mesh, positions, n_part_tot, res, boxsize, dtype_num,
  worder=2) -> delta` (density CONTRAST, rho/rhomean - 1) and
  `gather(mesh, positions, n_part_tot, res, boxsize, dtype_num, worder=2) -> values_at_particles`.

## Growth-factor / kernel convention (do not re-derive, just use)

Psi^(1) = -D * grad_phi_ini, Psi^(2) = E * grad_inv_mu2, with D = cosmo.Dplus(a) (normalized,
D(a=1)=1) and E = cosmo.get_interpolated_property(a, "a", "D2plus") (exact 2LPT growth, ~ -3/7 D^2
only in the EdS limit). These are exactly what `with_lpt(n_order=2, exact_growth=True)` exposes as
psi["psi_1"] / psi["psi_2_ex"] -- no dividing out of growth factors needed.

## Environment

`JAX_ENABLE_X64=1` must be set (or `jax.config.update("jax_enable_x64", True)` at the top of the
test file) -- gates require float64. `$HYPPM_OUT` env var (default `.` if unset) is where each
gate writes its JSON result file, per CLAUDE.md convention. DISCO-DJ and hyppm are both installed
in the active venv (`import discodj`, `import hyppm` should both work).
