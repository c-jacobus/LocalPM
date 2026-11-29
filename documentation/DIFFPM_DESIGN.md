# DiffPM design: choices and formats

Started 2026-11-16. The package is `diffpm/` at the repository root; it imports nothing from DISCO-DJ and nothing from
`hyppm`. This file records every choice and file format as it is made; `DIFFPM_REBUILD_PLAN.md` is the plan it follows.
Status of each part is stated; nothing here is claimed beyond what its gate shows.

## 1. Scope of v1 (user, 2026-11-16)

* Particle spacings: 128, 256 and 512 per Gpc/h per dimension (dx = 7.8125, 3.90625, 1.953125 Mpc/h).
* Force meshes: 1x and 2x.
* The basic model is DARK MATTER ONLY. Galaxy layers kept for production: the potential-FoG HEFT (`tracer="heft"`) and the
  S3 collapse tracer (`tracer="s3"`).
* The model runs with / without galaxies and with / without the IC stage, so each part can be timed and differentiated on
  its own.
* Cosmology: an object shaped like DISCO-DJ's (same method names for the part the engine uses), CAMB for the linear
  spectrum of the ICs in LCDM, and extension points for w0-wa and other variants.

## 2. Cosmology (`diffpm/cosmology.py`) -- BUILT, gated

**Parameters: `CosmoParams`** (frozen dataclass, hashable, JSON round trip via `to_dict` / `from_dict`):

| field | meaning | default |
|---|---|---|
| `h`, `Omega_m`, `Omega_b`, `n_s` | H0 / 100, TOTAL matter, baryons, spectral index | required |
| `sigma8` or `A_s` | exactly one: the amplitude the spectrum table is normalised to | required |
| `Omega_k`, `Omega_r` | curvature, radiation in the background | 0, 0 |
| `w0`, `wa` | CPL dark energy | -1, 0 |
| `m_nu` | reserved; must be 0 in v1 (scale-dependent growth does not fit one D(a)) | 0 |
| `de_model` | `"auto"` (lcdm if w0 = -1 and wa = 0, else cpl) or a registered name | `"auto"` |
| `growth_model` | registered G_eff / G model | `"gr"` |
| `extra` | `((key, value), ...)`: parameters of registered exotic models | `()` |

**Conventions** (the same the model has used, so values are interchangeable): lengths in Mpc/h; c / H0 = 2997.92458 Mpc/h;
`E(a) = H / H0`, `E^2 = Omega_m a^-3 + Omega_r a^-4 + Omega_k a^-2 + Omega_de f_de(a)`; linear growth normalised to
`D1(a = 1) = 1` ("unit growth": IC fields are stored at a = 1); second-order growth `D2 -> -(3/7) D1^2` in matter
domination, i.e. `x = q + D1 psi_1 + D2 psi_2` with the BARE `psi_2`.

**Growth equations** (x = ln a, scale independent), integrated once per cosmology with DOP853 (rtol 1e-11) from a = 1e-4
on the matter-era growing mode, tabulated on 4096 nodes and read through cubic Hermite splines that use the ODE's own
derivatives:

    D1'' + (2 + dlnE/dx) D1' - 3/2 Omega_m(a) mu(a) D1 = 0
    D2'' + (2 + dlnE/dx) D2' - 3/2 Omega_m(a) mu(a) D2 = -3/2 Omega_m(a) mu(a) D1^2

**`Cosmology(params)` methods** (scalars or arrays of a; float64 numpy, host side): `E`, `dlnE_dlna`, `Omega_m_of_a`, `w`,
`Dplus`, `Dplusda`, `D2plus`, `D2plusda`, `dD2_dD`, `growth_rate`, `comoving_distance` (Mpc/h), `a_of_D` (= `Dplus_to_a`),
`get_interpolated_property(x, xkey, ykey)` (xkey `a` | `Dplus`; ykey `a`, `Dplus`, `Dplusda`, `D2plus`, `D2plusda`, `E`,
`chi`, `growth_rate`), `compute_timetables`, `lightcone_tables(a_lo)` (the `(a, D, r, a D')` table the crossing uses).
`E`, `Dplus`, `Dplusda`, `get_interpolated_property`, `compute_timetables` are the DISCO-DJ names the engine calls, so
`hyppm.driver.initial_state` takes this object unchanged (gated).

**Extension points** (nothing in the solver assumes LCDM):
* `register_dark_energy(name, f_de, w)`: `f_de(a, params) = rho_de(a) / rho_de(1)` and `w(a, params)`. Shipped: `lcdm`,
  `cpl`. A new model reads its parameters from `params.extra`.
* `register_growth_modifier(name, mu)`: `mu(a, params) = G_eff / G` on the growth source. Shipped: `gr`.
* NOT covered by this class: scale-dependent growth (massive neutrinos, f(R)). Those need a spectrum table at the start
  epoch plus a k-dependent growth in the IC stage; `m_nu` is reserved for that and asserted 0.
* Radiation: `Omega_r` enters `E(a)`, but the growth start assumes matter domination; leave it 0 unless the start epoch is
  far after equality. (The spectrum table carries radiation's effect on the transfer function: section 4.)
* Differentiability in the cosmological parameters: v1 tables are host-side numpy. The cosmology-parameter samplers of the
  research repository differentiate through an Omega_m spline of precomputed tables; the same pattern applies (a JAX ODE
  solve is a later option, not needed for phase inference).

**Gate** (`tests/diffpm/gate_cosmology.py` -> `results/gate_diffpm_cosmology.json`, CPU, about a minute):

| check | result |
|---|---|
| LCDM D1 vs the closed-form integral `E(a) int da / (a E)^3` | 2.4e-11 |
| Einstein-de Sitter: D1 = a, D2 = -(3/7) D1^2 | 4.7e-13, 1.7e-11 |
| a registered constant-w model vs CPL with wa = 0 | 0.0 |
| vs the DISCO-DJ object used so far, LCDM: E / D1 / dD1/da / D2 / dD2/da | 0 / 9.1e-6 / 1.9e-5 / 2.1e-5 / 2.0e-5 |
| the DISCO-DJ object's own D1 vs the closed form | 9.1e-6 |
| vs DISCO-DJ, w0 = -0.9, wa = -0.3: D1 / D2 | 8.6e-6 / 2.1e-5 |
| 2LPT initial state through `driver.initial_state`, either object | positions 1.8e-7 Mpc/h, momenta 1.9e-8 |

So the differences from the object in use are that object's table accuracy, not ours.

## 3. BullFrog coefficients (`diffpm/bullfrog.py`) -- BUILT, gated; in the engine behind `HYPPM_COSMO=diffpm` (opt-in)

BullFrog (Rampf, List, Hahn) is a drift-kick-drift step in D on `x`, `pi = dx/dD`:
`x_mid = x_n + dD/2 pi_n`, `pi_n+1 = alpha pi_n + beta A(x_mid)`, `x_n+1 = x_mid + dD/2 pi_n+1`, with `A = -grad phi`,
`grad^2 phi = delta`.

**The coefficients were derived here** from the 2LPT-consistency requirement, not taken from another code. In D-time the
equation of motion is `pi' = -(g / D)(pi - A / D)`, `g = 3/2 Omega_m(a) / f^2`; on `x = q + D psi_1 + D2 psi_2` the
acceleration is `A = D psi_1 + (D2 - D^2) psi_2`. Requiring the kick to return `pi = psi_1 + D2' psi_2` at `D_n+1` from the
exact state at `D_n` gives

    alpha + beta D_mid = 1,      beta = (D2'(D_n+1) - D2'(D_n)) / (D2(D_n) - D_n D2'(D_n) - D_mid^2),      D2' = dD2/dD1

`schedule(cosmo, a_ini, a_end, n_steps)` returns `alpha, beta, ddrift1, ddrift2, all_a, all_D` (the engine's keys; steps
uniform in D); `schedule_segments` the two-segment form; `initial_momentum_coeff` the 2LPT start `(D, D2, dD2/dD)`.

**Gate**: against the schedule in use (6 / 8 / 12 / 16 / 24 steps from a = 0.1 and 0.05): nodes in D 1.8e-8, alpha
<= 3.0e-5, beta <= 3.6e-4 (largest at 24 steps). In Einstein-de Sitter, where our tables are exact to 1e-11, the same
comparison gives alpha 5e-6 and beta 1.5e-5: the formula agrees and the residual is the other object's table error,
amplified in beta because its numerator is a small difference. **Consequence:** swapping these coefficients into the
engine changes the kick by up to ~1e-4 relative. That is a real (small) model change.

**In the engine (2026-11-16, opt-in):** `HYPPM_COSMO=diffpm` makes `heft_common.build_cosmo` return the DiffPM object and
`driver.bullfrog_schedule` use these coefficients (it dispatches on the object's type); no other engine code changed, since the
object answers the same calls (`Dplus`, `Dplusda`, `E`, `get_interpolated_property`, `Dplus_to_a`). Equivalence gate
(`gate_lc_speed_equivalence_ideas_c256b16_cosmo_diffpm.json`, C = 256, 2 x 2 x 1, full production path, vs the reference made
with the DISCO-DJ object and the original IC passes): matter power +1e-5 .. +9e-5 across k = 0.006 .. 1.2 and 1 - r <= 3.3e-8;
galaxy power within 3.4e-5; timing unchanged (3.19 / 5.17 s). About half of that is the IC cascade already in the default; the
cosmology swap itself moves matter power by ~5e-5 to 1e-4. With this switch on, the production path's only remaining DISCO-DJ
use is the Eisenstein-Hu table the IC kernels were fitted to (section 4). NOT yet default: when it is, pin it per run
(`pm_order.json`) like the cascade, because it is not a roundoff-level change.

## 4. Linear power spectrum (`diffpm/power.py`) -- BUILT; the IC kernels are refitted to it (section 6)

**Choice:** the model never runs a Boltzmann code. A spectrum is a table file written once per cosmology and read at
build. CAMB is the writer for LCDM and w0-wa (PPF dark energy for wa != 0); any other model supplies a table through
`PowerSpectrum.from_arrays`.

**Why a file:** CAMB is not installed in the model's Python environment on Perlmutter (it is in `JaxCosmo`), and a table
makes the spectrum explicit, versioned and reproducible. Write one with

    /pscratch/sd/c/cjacobus/conda-envs/JaxCosmo/bin/python -m diffpm.power write <out.npz> --preset quijote
    ... -m diffpm.power write <out.npz> --params '{"h": 0.67, "Omega_m": 0.31, "Omega_b": 0.049, "n_s": 0.96, "sigma8": 0.81}'
    ... -m diffpm.power show <table.npz>

**Format `diffpm-pk-1`:** `.npz` with `k` [h/Mpc, ascending], `P` [(Mpc/h)^3] and a JSON string `meta`:
`format`, `params` (CosmoParams dict), `source` (`camb <version>` | `user`), `species` (`cb` | `tot`), `z_table` (0),
`growth` (`unit`: the a = 1 linear spectrum; the model scales it by its own D1(a)^2), `normalisation` (`A_s` | `sigma8`),
`sigma8_table`, `k_min`, `k_max`, `n`.

**Conventions:**
* `species = "cb"` by default (cold dark matter + baryons: the field an N-body of cb particles evolves). Without massive
  neutrinos cb = total.
* `sigma8` in `CosmoParams` -> the table is rescaled so sigma_8 of the table's own species equals it. `A_s` -> CAMB's
  amplitude as is.
* Back-scaling is scale independent (exact for LCDM / w0-wa without massive neutrinos): the z = 0 table times D1(a)^2.
  CAMB's transfer function includes radiation; the model's growth does not.
* Outside the tabulated range the spectrum is a power law from the end slopes; `in_range(k)` flags it.

**Packaged table:** `diffpm/data/pk_quijote_fiducial_camb_cb.npz` (CAMB 1.6.5, k 1e-5 .. 50, 2048 points, sigma_8 0.834).
Against the Eisenstein-Hu table the model's IC kernels were fitted to (`hyppm/ic/pk_quijote_eh_a1.npy`): +2.1% / +2.4% /
-0.1% / -3.3% / +0.7% / +1.8% / +1.6% at k = 0.01 / 0.02 / 0.05 / 0.1 / 0.2 / 0.5 / 1.0 (the BAO wiggles EH smooths; the
-3.3% at 0.1 is the offset already measured against Abacus, memory `hyppm-eh-vs-camb`).
**Done (section 6):** the IC kernels are refitted to this table per spacing tier, with a third (BAO) level.

## 5. Configuration (`diffpm/config.py`) -- BUILT (the object); the engine does not read it yet

`Config` is one frozen dataclass, JSON round trip (`to_json` / `from_json`, format tag `diffpm-config-1`), no environment
variables:

| field | meaning | default |
|---|---|---|
| `n_per_gpc` | 128, 256 or 512 | 512 |
| `mesh_factor` | 1 or 2 | 1 |
| `core` | tile core in cells | 512 |
| `buffer`, `ghost` | evolved buffer / 2LPT ghost shell in cells; `None` -> from the Mpc/h values below | None |
| `buffer_mpc`, `ghost_mpc` | 31.25, 15.625 Mpc/h (= 16 and 8 cells at dx 1.953, the validated production values) | |
| `a_ini`, `a_end`, `n_steps` | 2LPT start, end, BullFrog steps (`None` -> 8 at 1x, 16 at 2x) | 0.1, 1.0, None |
| `with_ics` | True: noise -> (delta_L, psi_1, psi_2) inside the model; False: the caller supplies displacement windows | True |
| `tracer` | `none` (dark matter only) / `heft` / `s3` | `none` |
| `lightcone` | False = a snapshot at `a_end` | True |
| `cosmo`, `power_table` | CosmoParams; path of a `diffpm-pk-1` table | Quijote fiducial, None |
| `field_cache`, `hand_kernels`, `allocator` | reverse-scan cache; Pallas read kernels `auto` / `off`; allocator | False, auto, auto |

Derived: `dx`, `B`, `G`, `steps`, `with_galaxies`.

**OPEN, flagged in the object's defaults:** the buffer and ghost widths are specified in Mpc/h and converted to cells
(rounded up to a multiple of 4): 16 / 8 cells at 512 per Gpc, 8 / 4 at 256, 4 / 4 at 128. Only the 512 tier is validated
(the 2x2x2 gates of 2026-11-14). Whether the required buffer is a physical length or a cell count at the coarser tiers has
not been measured; it must be gated before those defaults are trusted.

## 6. Engine physics switch, IC kernels for CAMB, and the BAO level (2026-11-16, later) -- BUILT, gated, DEFAULT

**One switch for the physics inputs: `HYPPM_PHYSICS`** (`hyppm/physics.py`; default `diffpm` for a new run, `legacy` restores the
DISCO-DJ cosmology object + its BullFrog weights + the Eisenstein-Hu table + the `ic_fits.pkl` kernels). `diffpm` moves together:
the DiffPM cosmology object and BullFrog coefficients (sections 2-3), the CAMB table (section 4), and IC kernels refitted to that
table at the run's grid spacing. Pinned per run (`pm_order.json` `physics`, and `ic_levels` below); runs made before keep `legacy`.

**IC kernel fits for any spacing and spectrum: `hyppm/ic/fits_build.py`.** `build(dx, pk)` / `build3(dx, pk)` / `cached(dx, tag, pk_fn)`.
Every length of the gated recipe is expressed in cells (hand-off wavenumbers 0.155 / 0.280 of Nyquist; coarse-kernel knot spacing
and screening length scale with the cell), the coarse kernel radius stays physical (200 Mpc/h). Run on the Eisenstein-Hu table at
dx = 1.953 it reproduces the production pickle exactly. **Cache format:** one pickle per (spacing, tag) under `IC_FITS_DIR`
(`/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ic_fits/ic_fits_dx{dx:.6f}_{tag}.pkl`), a dict with `spec`, `cd`, `cp`, `pspec`, `c2`,
`ttaps`, `dtaps`, `meta` (fit errors, halos, the split) and, for three levels, `bao = dict(d, p, levels, rank)`. Tags:
`camb_quijote_fiducial` (two levels), `camb_quijote_fiducial_pb_bao3` (three levels, passband-compensated BAO kernels),
`camb_quijote_fiducial_bao3` (three levels without the compensation; kept for comparison).

**Why a third level.** A direct fit of the fine Gaussians to a CAMB spectrum does not work: following the baryon acoustic oscillation
needs 18 kernels and a 41-cell halo instead of 6-8 and 29 (measured). So the fine level is fitted to the BROADBAND spectrum. With two
levels the oscillation is then left to the coarse level, which carries it only below its own Nyquist frequency (0.40 / 0.20 / 0.10
h/Mpc at 512 / 256 / 128 per Gpc/h): at 256 per Gpc/h half of it is lost at k = 0.2-0.3 and ~94% above 0.3.

**The BAO level (`hyppm/ic/baolevel.py`).** The oscillation has a fixed physical size, so it gets a level at a fixed physical
spacing, 7.8125 Mpc/h (Nyquist 0.402), whatever the tier:
* **Split, defined in real space:** `T_bao` = the transform of `sqrt(P) - sqrt(P_dewiggled)`, windowed to r <= 200 Mpc/h (cos^2
  taper from 150) with its monopole removed; `T_bb = T - T_bao` is the broadband every other level is fitted to. So the kernel is
  exactly compact, `T_bao(0) = 0`, and its potential kernel (`T_bao / k^2`) is compact too. Measured: the oscillation is <= 2.7% of
  T, < 0.27% beyond k = 0.35, and sits at r = 60-150 Mpc/h.
* **Kernels:** two tabulated radial kernels on the 7.8125 Mpc/h lattice (density, potential), 51^3, least squares on the lattice's
  exact discrete symbol over its Brillouin zone, relative to the FULL target; applied in Tucker form, rank 12 (measured: same error
  as the full kernel; rank 8 is not enough).
* **Passband compensation:** the noise reaches that lattice through the coif3 restriction and the result leaves through its
  transpose, so a mode is multiplied by `|S(k)|^2` per axis; the kernels are fitted to the target divided by it (capped at 2x).
  Without it the level reproduced 93% of the oscillation at k = 0.3-0.4; with it 98.9%.
* **Levels to the lattice:** 2 coif3 levels at 512 per Gpc/h (it IS the coarse grid: the kernels' outputs add to the coarse fields),
  1 at 256 (the pass-2 windows are then cut from that intermediate grid and prolonged one level; the long range reads the coarse
  potential plus the BAO potential restricted as a field), 0 at 128 (NOT built: asserted).
* **Adjoint:** at 512 the kernels join the coarse stage's VJP; at 256 the coarse stage has a hand-written transpose (the kernels are
  their own transposes; the pole stage's transpose is its VJP at a zero input, because `jax.linear_transpose` fails on the batched
  pole solves in JAX 0.9). `IC_BAO_T=vjp` restores the generic VJP (0.19 s instead of 0.09 s at C = 256).

**`HYPPM_IC_LEVELS`** = `auto` (default: 3 at 512 and 256 per Gpc/h, 2 elsewhere) | `2` | `3`; pinned per run as `ic_levels`.
`HYPPM_IC_BAO_TAG=_bao3` selects the uncompensated kernels.

**Gates** (records in `results/`):

| check | 512 per Gpc/h | 256 per Gpc/h |
|---|---|---|
| level-by-level isolation (`ic_bao_isolation.py`): broadband levels' error | 1-5e-5 | 6-9e-5 |
| BAO level reproduces, k = 0.2-0.3 / 0.3-0.4 / 0.4-0.5 | 99.9% / 99.0% / 56% | 99.9% / 98.9% / 56% |
| three-level transfer error, k < 0.4 / 0.4-0.5 | < 4e-5 / 3.3e-4 | < 1e-4 / 4.0e-4 |
| two-level transfer error, k = 0.2-0.3 / 0.3-0.4 | 3e-5 / 1.8e-4 | 4.4e-3 / 2.5e-3 |
| correlation function near 100 Mpc/h, error / feature peak (two / three levels) | 1.0% / 0.74% | 14.5% / 0.67% |
| production IC stage vs FFT + CAMB (`gate_ic_production_fft.py`, uncompensated kernels): worst dP in band, two / three levels | 4.5e-4 / 3.9e-4 | 8.7e-3 / 3.4e-4 |
| IC-only adjoint (`gate_ic_adjoint.py`): linear outputs dot test / psi_2 central difference | 1.9e-5 / 2e-5 | 3e-6 / 7.5e-7 (hand-written transpose) |
| linear power and bispectrum vs CAMB (`ic_pk_bispectrum_vs_camb.py`): P within / Q difference | 1.2e-4 / 7e-5 | 2.7e-4 / 1.3e-4 |
| 2LPT start density vs FFT 2LPT: power / equilateral bispectrum near the top of the band | +0.13..0.27% / -0.95% | +0.19..0.36% / -1.7% |
| cost of the BAO level, forward + gradient (C = 512 / C = 256 tile, BFC) and peak memory | +2.7%, +0.05 GiB | +5%, -0.5 GiB |
| **the DEFAULT (passband-compensated) kernels, re-gated on a fresh node 2026-11-16:** production IC stage vs FFT + CAMB, worst dP in band / 1 - r | 3.6e-4 (k = 0.40) / 3.1e-7 | 3.1e-4 (k = 0.42) / 3.6e-7 |
| same kernels, IC-only adjoint (C = 128, 256 per Gpc/h): linear dot test / psi_2 central difference | -- | 9.9e-6 / 1.3e-6 |

**Evolved-field impact of the two-level IC's BAO error** (`ic_bao_evolved_impact.py`, 256 per Gpc/h, one 1 Gpc/h tile, DM only, the same
noise through the model with 2 and 3 IC levels; `results/ic_bao_evolved_impact_n256_c256.json`): evolved matter power differs by
rms / max 7e-4 / 1.3e-3 at k = 0.1-0.2, 1.2e-3 / 2.3e-3 at 0.2-0.3, 3e-4 / 7e-4 at 0.3-0.4; 1 - r <= 3.6e-5; the correlation function
near 100 Mpc/h by 1.0% of its value there (the IC: 14.5%). The regression of the difference on the lost oscillation is -0.07 at
k = 0.2-0.3 where the IC lost half of it: the nonlinear displacements damp the oscillation by ~exp(-k^2 Sigma^2 / 2) ~ 0.14 at these
redshifts (z < 0.35), and the IC's error is damped with it. So at low redshift the two-level IC costs ~0.2% in matter power; the
undamped (high-z) limit is the IC-level 0.9%. The three-level IC stays the default (its cost is 3-5%).

**Engine physics vs Quijote** (`quijote_hr_matched_forward.py`, Quijote's own 2LPT inputs, C = 256 tiles, 8 steps;
`results/quijote_hr_matched_fid512_..._physdiffpm.json` vs `..._legacyphys.json`): the DiffPM cosmology + BullFrog coefficients change
P / P_Q by <= 1.3e-5 and 1 - r by <= 3e-6 relative at every band to k = 1.6 (-0.93 / -2.77 / -6.68% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 both
ways). The physics switch is accuracy-neutral on the dynamics; what it changes is the IC spectrum.

Known limits, stated: (a) the oscillation above k = 0.40 (the lattice's Nyquist) is half lost -- 4e-4 of T at k = 0.4-0.5; a
lattice twice as fine would carry it at 8x the level's cost; (b) the 2LPT start density differs from an FFT 2LPT by ~0.3% in power
and ~1-2% in equilateral bispectrum near the top of the band, cause not isolated (a control against a band-limited reference did
not confirm the band-limit hypothesis); (c) 128 per Gpc/h: two levels only, coarse fit error ~1e-2, most of the oscillation lost.

## 7. Stage options and the model front end -- BUILT

* **Without galaxies:** `LH_TRACER=none` / `Config.tracer = "none"`: the first output is the matter field (the tile's own real-space
  deposit), the gradient is that deposit's VJP. Fields with the IC stage hoisted equal the normal forward to 2e-6.
* **Without the IC stage:** `ic = model.ic_stage(eps)` once, `forward(eps, ic=ic)`, and `vjp` stops at the IC windows (returns
  `dict(windows=[(psi_1, psi_2, delta_L) cotangents per tile group], coarse=...)`).
* **`diffpm.Model(config)`** (`diffpm/model.py`): `noise`, `ic_stage`, `forward`, `vjp`. TRANSITIONAL: it translates the Config into
  the engine's environment before the engine is imported -- one Config per process. Asserted limits: lightcone mode only; the
  Quijote fiducial cosmology only (the engine still carries it and its table).
* **Smoke test:** `tests/diffpm/smoke_model.py matrix [C]` -> `results/smoke_diffpm_model.json` (build, forward and gradient twice,
  finiteness and basic sanity, one subprocess per configuration; failures recorded with their error). 16 / 16 pass at C = 64 (512 and 256 per
  Gpc/h x 1x / 2x mesh x none / HEFT / S3, and without the IC stage).
* End-to-end finite-difference checks through the N-body are noise-limited in float32 (a few per cent, converging to ~0.4% at the
  smallest step): the DM-only gradient is consistent but its clean verification is the IC-only adjoint gate plus the engine's own
  transposes.

* **Runs without DISCO-DJ (2026-11-16, later):** `tests/diffpm/smoke_no_discodj.py` replaces the `discodj` package by a poison
  (imports succeed, any USE of a symbol raises) and runs the smoke test on top: build, forward and gradient complete for DM only
  (256 per Gpc/h) and for HEFT and S3 (512 per Gpc/h; HEFT also at 256), C = 32 on the CPU (`results/smoke_diffpm_no_discodj.json`).
  No value in the model comes from DISCO-DJ under `HYPPM_PHYSICS=diffpm`. What remains is IMPORT-time only: 15 hyppm modules
  still `import discodj` when the engine loads (driver, forcesplit, kernelsplit, paint, run_no_split_jitted, diagnostics,
  ic.local_2lpt, tracer.hs_collapse_anneal, and seven in `hyppm/inference/`), all on the prune list of the plan's section 5 or
  to be made lazy when `make_lc_chunk` is split.
* **Pins exercised (same day):** `tests/diffpm/test_pin_physics.py` runs `pin_run` on 15 test stamps (new run; stamps from before
  each field; contradicting environment) -> `results/gate_diffpm_pin_physics.json`, all as designed: older stamps keep
  `ic_cascade 0` / `legacy` / 2 levels, a diffpm stamp from before the BAO level keeps 2, every contradiction is refused.
  NOT pinned: the BAO fit variant (`HYPPM_IC_BAO_TAG`; `_pb_bao3` default, `_bao3` existed for a few hours of test runs only).

### 7.1 Gates at 256 per Gpc/h: buffer, ghost layer, gradient (2026-11-16, user: "go for 3, 4")

**End-to-end gradient in FLOAT64** (`tests/diffpm/gate_grad_f64_cpu.py`; CPU, C = 32 tile wrapping onto itself, the engine's two
working dtypes `chunk_hmc_mosaic.DT` and `fftfree_ic_chunked.DT` switched to float64 before import; central differences along a white
and a smooth direction, steps 1e-3 .. 1e-7 rms per cell; `results/gate_diffpm_grad_f64_*.json`). The float32 GPU checks were
noise-limited at 0.4-2%; these are not:

| configuration | white | smooth |
|---|---|---|
| 256 per Gpc/h, DM only | 6.1e-8 | 6.7e-7 |
| 256 per Gpc/h, HEFT (potential FoG) | 3.6e-8 | 2.5e-6 |
| 512 per Gpc/h, DM only | 8.5e-9 | 2.7e-6 |
| 512 per Gpc/h, HEFT | 1.7e-9 | 3.4e-6 |
| snapshot mode (overrides repaired, below), HEFT, 512 / 256 | 2.2e-8 / 2.6e-10 | 2.8e-7 / 1.5e-7 |

The differences converge roughly linearly in the step (the model is piecewise smooth: CIC, the crossing bracket), so the smallest
steps are the ones to read. Float32 smooth-direction check on the GPU at C = 256 (`gate_lc_grad_fd_smooth.py`): 1.0e-4 (HEFT), 1.7-2.4e-4 (DM only).

**Buffer / ghost widths** (`gate_lc_speed_equivalence.py`, the 2026-11-13 method: reference = the 1 Gpc/h box as ONE C = 256 tile wrapping
onto itself, mosaics = 2 x 2 x 2 C = 128 tiles; HEFT + potential FoG, full model; `results/gate_lc_speed_equivalence_buf_n256_*.json`;
run-to-run floor 4e-8 fields, 8e-6 gradient). Worst shell with k <= 0.8 (the tier's Nyquist), P - 1 / 1 - r:

| B (cells) / G | galaxy | matter | gradient | lowest shell (k < 0.025) P - 1, galaxy / matter |
|---|---|---|---|---|
| 4 / 4 | 9e-3 / 3e-3 | 7e-3 / 2e-3 | 9e-3 / 3e-3 | +8e-4 / +2e-3 |
| **8 / 4 (the converted default, 31 / 16 Mpc/h)** | 2e-3 / 1e-4 | 1e-3 / 1e-4 | 5e-4 / 1e-4 | +1.5e-3 / +1.1e-3 |
| 12 / 4 | 1e-3 / 2e-4 | 8e-4 / 6e-5 | 5e-3 / 2e-4 | +1.4e-3 / +8e-4 |
| 16 / 4 | 1e-3 / 3e-4 | 9e-4 / 8e-5 | 6e-3 / 3e-4 | +1.1e-3 / +5e-4 |
| 8 / 8 | 8e-4 / 2e-4 | 6e-4 / 6e-5 | 4e-3 / 2e-4 | -2e-4 / -4e-4 |

Readings. (1) B = 4 (16 Mpc/h) FAILS; B = 8 is the knee, as the Mpc/h conversion of the 512 tier's B = 16 predicted; wider buffers buy
nothing. (2) Above k = 0.1 the B = 8 mosaic is clean (P within 2e-4, 1 - r <= 1e-4 to the Nyquist). (3) What remains is a COHERENT
largest-scale amplitude offset: ~1e-3 in power in the two lowest shells (k < 0.06; 1 - r ~ 1e-6), in matter and galaxies alike,
independent of B, changed in sign and size by the ghost width -- i.e. the tile's long-range / boundary treatment at this spacing, not the
buffer. The 512 tier shows 2e-4 there. NOT isolated; candidates are the cell-defined widths of the long range (coarse factor, Dirichlet
window, ghost shell) at twice the spacing. (4) The gradient's lowest shell is 4-6e-3 for every layout except B = 8 / G = 4 (5e-4): few modes
(142), not understood. G must be a multiple of 4 cells (G = 2 is refused by the build). **The 256-tier default B = 8, G = 4 stands**, with
(3) as its stated limit: ~0.1% in power below k = 0.06.

**Snapshot mode repaired.** `hyppm/lightcone/snapshot_overrides.py` builds the flat-sky single-epoch chunk from `make_lc_chunk`'s source by
asserted text replacements; 5 of its 8 had stopped matching (the field cache's second step form, the scan's cache output, the lookup-table
interpolation, the reverse scan's PGD-gain carry). Updated; the chunk-wise stop is switched off in a snapshot. Checked by the float64
gradient gate above (both tiers) -- the Abacus calibration path (`snapshot_halo_map.py`, biasscan) is usable again, NOT yet re-run.

### 7.1b The large-scale offset is the GHOST WIDTH (2026-11-17) -- cause found, fix measured, default NOT changed

Section 7.1's open item (a coherent ~1e-3 power offset below k = 0.06 that no buffer removed, sign-changed by the ghost width) is not a
mosaic seam. `gate_lc_speed_equivalence.py`, DM only, 256 per Gpc/h (`results/gate_lc_speed_equivalence_lowk_n256*.json`):

* **The one-tile "reference" itself depends on its ghost width**: one C = 256 tile with G = 4 differs from the same tile with G = 16
  by 1.1e-3 / 8e-4 in power in the two lowest shells. The earlier gates compared a mosaic with a reference of the SAME G, where part of
  the error is common to both and cancels.
* **Against a wide-ghost reference (one tile, G = 16) it converges cleanly.** Matter power error in the lowest shell (k < 0.025) /
  worst 1 - r to k = 0.4, and the 2 x 2 x 2 mosaic's forward / gradient time:

| ghost G (cells) | one tile | 2 x 2 x 2 mosaic, B = 8 | mosaic time (s) |
|---|---|---|---|
| 4 (15.6 Mpc/h, the converted default) | 1.1e-3 | ~2e-3 (1.1e-3 against the G = 4 reference) / 3e-5 | 1.37 / 2.33 |
| 8 | 3.9e-4 / 2e-6 | 7.1e-4 / 4e-6 | 1.38 / 2.28 |
| 12 | 9.5e-5 / 4e-8 | 1.7e-4 / 5e-7 | 1.45 / 2.36 |
| **16** | (the reference) | **7e-6 / 3e-7** | 1.53 / 2.49 |
| 24 | 2.9e-5 / 2e-9 | 4.5e-5 / 3e-7 | 1.57 / 2.83 |
| 16, with B = 16 | | 5e-6 / 3e-7 | 1.69 / 2.98 |

  With G = 16 the mosaic IS the single tile: power to 1e-5 and 1 - r to 3e-7 at every k to 0.4 -- one to two orders better than the
  gated layout -- for +12% forward / +7% gradient. A wider buffer adds nothing (B = 16: the same numbers, slower).
* **Why:** the force split is fixed in CELLS (sigma_split = 1.8 x 4 = 7.2 cells at every tier), and the ghost shell is what supplies the
  short-range sum with the matter beyond the evolved window. Converting widths from Mpc/h left the 256 tier with B + G = 12 cells = 1.7
  sigma_split, where the 512 tier has 24 cells = 3.3. The width that matters is in cells of the split scale, not in Mpc/h.
* The gradient's lowest shell reads 4-6e-4 in power for every mosaic whatever G (the one-tile runs: <= 2e-4): 142 modes, 1 - r 9e-5;
  not a ghost effect, not understood, small.

* **The 512 tier has the same error at its production ghost width, smaller** (`results/gate_lc_speed_equivalence_lowk_n512_g16_*.json`;
  a 500 Mpc/h box, so the two lowest shells hold only ~20 / ~130 modes; reference = one C = 256 tile with G = 16):

| 512 per Gpc/h | lowest two shells, matter P - 1 | broadband k = 0.1-0.8 | worst 1 - r | 2 x 2 x 2 mosaic time (s) |
|---|---|---|---|---|
| one tile, G = 8 (production) | +4.6e-4 / +3.6e-4 | +3e-5 .. +5e-5 | 8e-7 | |
| one tile, G = 24 | +1.9e-4 / +2e-5 (few modes: the floor) | <= 1e-5 | 1e-6 | |
| mosaic B = 16, G = 8 (production) | +5.5e-4 / +6.1e-4 | +6e-5 .. +1.1e-4 | 3e-6 | 1.60 / 2.77 |
| mosaic B = 16, G = 16 | -1.0e-4 / -4e-5 | <= 4e-5 | 2e-6 | 1.67 / 3.07 |

  So the production layout carries a coherent ~5e-4 power excess at the largest scales and ~1e-4 at every k, from the 8-cell ghost;
  16 cells removes both for +4% forward / +11% gradient on these small tiles. It was invisible to the 2026-11-13 buffer gates for the
  reason above (reference and mosaic shared G = 8). Against the forward's own accuracy (-0.9% in power at k = 0.1-0.2 vs Quijote) it
  is small; for an amplitude measurement at the 1e-3 level it is a systematic with a known cure.

**DEFAULT since 2026-11-17 afternoon (user: "set ghost default to 16 at 512 and 8 at 256, same physical width in both"): the ghost shell
is 31.25 Mpc/h -- 16 cells at 512 per Gpc/h, 8 at 256, 4 at 128** (`Config.ghost_mpc`; the inference driver's `CH_GHOST` default follows
`CH_DX` the same way, was 8 cells). A stamped run keeps its own width: the driver's defaulted value is no longer treated as a request,
so a run stamped with 8 resumes at 8 (checked on test stamps; an EXPLICIT different `CH_GHOST` is still refused). Remaining error at the
defaults, from the tables above: ~1e-4 at 512, 7e-4 at 256 (16 cells there would give 7e-6 for +4%); 128 not yet measured.

**Earlier the same day (user: "set ghost default to 8 for 256"): G = 8 cells at 256 per Gpc/h** (`Config.G`; the inference
driver's `CH_GHOST` default is already 8 cells at every spacing). That is the 7e-4 row above (4e-6 in 1 - r), at no measurable cost over
G = 4; G = 16 (7e-6) stays available as `Config(ghost=16)` / `CH_GHOST=16`. Scripts that pass `CH_GHOST=4` explicitly (the 256-tier
benches and gates of 2026-11-16 / 17) keep 4.

**Earlier recommendation (superseded for 256 by the line above):** G = 16 at 256 per Gpc/h (`CH_GHOST=16`; `Config(ghost=16)`), B = 8 unchanged; G = 16 at 512 per Gpc/h
is the same cure for the smaller error there.

**Cost of the wider ghost at PRODUCTION tile size** (one C = 512 tile, full model with IC gradient, one A100-80GB, 2026-11-17 afternoon;
`results/bench_lc_chunk512_full_diffpm_*_g{8,16}.json`):

| tile | G = 8 | G = 16 | cost |
|---|---|---|---|
| 512 per Gpc/h, C = 512, HEFT (B = 16) | 4.74 / 7.85 s | 4.91 / 8.12 s | +3.6% / +3.4% |
| 256 per Gpc/h, C = 512, DM only (B = 8) | 4.02 / 7.88 s | 4.09 / 8.21 s | +1.7% / +4.2% |

So at production sizes the 16-cell ghost is a 3-4% cost for removing a 5e-4 (512) / 7e-4 (256) large-scale power error. Peak memory at
512, both in the lean layout: **52.8 GiB at G = 8 and 54.7 GiB at G = 16 (+1.9 GiB)**. The peak IS reproducible -- repeats give 52.79 /
52.81 (three- / two-level IC, G = 8) and 54.73 / 54.73 / 54.75 (G = 16; three-level twice, two-level) -- with ONE exception: the first
G = 8 run of the afternoon read 63.0 GiB (it was the first job on a fresh node; cause not identified, not reproduced). So the BAO level
costs no memory (as measured on 2026-11-16) and the wider ghost costs 1.9 GiB; the 63.0 reading, and the attributions made from it
while the repeats were pending, are withdrawn. Other single readings at C = 512: without the IC stage 52.8, hand kernels off 48.2,
`LH_DEVCACHE=lite` 56.7 GiB (`results/bench_lc_chunk512_full_diffpm_n512_c512_mem_*.json`). The Config's default
(`ghost_mpc = 15.625` -> 4 cells) is still the conversion: changing it is a default change, and G is pinned per run.

**The same with galaxies (HEFT + potential FoG), 256 per Gpc/h, against one wide-ghost tile**
(`results/gate_lc_speed_equivalence_seam_n256_heft_*.json`; 2 x 2 x 2 of C = 128), worst P - 1 / 1 - r to the Nyquist:

| B / G (cells) | galaxy: lowest shell, then the rest | matter | gradient (lowest shell / rest, 1 - r) |
|---|---|---|---|
| 4 / 8 | 5.6e-3 / 1e-3 at every k: FAILS | 2.4e-3 / 3e-4 | 3.6e-3 / 9e-4 |
| **8 / 8 (the default)** | 9e-4, then <= 2e-4 / 3e-5 | 7e-4, then <= 1e-4 / 1e-5 | 2e-3, then <= 8e-4 / 5e-5 |
| 12 / 8 | 9e-4, then <= 1e-4 / 9e-6 | 6.5e-4, then <= 4e-5 / 3e-6 | 1.6e-3, then <= 5e-4 / 2e-5 |
| 8 / 16 | **<= 3e-5 / 6e-6 everywhere** | <= 8e-6 / 1e-6 | 5e-4, then <= 4e-4 / 1e-5 |

The buffer B = 8 is confirmed for galaxies (B = 4 fails broadband, B = 12 does not remove the low-k term); the remaining 9e-4 at the
default is the ghost width, and 16 cells make the galaxy mosaic seamless at the 1e-5 level.

**128 per Gpc/h: the converted widths FAIL** (`results/gate_lc_speed_equivalence_lowk_n128_g16_*.json`; DM only, the 1 Gpc/h box, reference
one C = 128 tile with B = 8, G = 16; mosaics 2 x 2 x 2 of C = 64; the tier's Nyquist is 0.40), matter P - 1 / 1 - r:

| B / G (cells) | lowest two shells | k = 0.1-0.4 | forward / gradient (s) |
|---|---|---|---|
| **4 / 4 (the Mpc/h conversion, today's default)** | -8.3e-3 / -4.3e-3 | 1.3e-3 / 1e-3 | 0.65 / 0.98 |
| 4 / 8 | -3.1e-3 / 1e-4 | <= 3.5e-4 / 1e-4 | 0.77 / 1.11 |
| 8 / 8 | -1.5e-4 / 7e-5 | <= 1.2e-4 / 1e-5 | 0.78 / 1.11 |
| 4 / 16 | 4e-5 / 1.8e-4 | <= 9e-5 / 3e-6 | 0.75 / 1.09 |
| 8 / 16 | 9e-5 / 1e-5 | <= 1.2e-5 / 4e-7 | 0.74 / 1.16 |

(one tile with B = 8, G = 8 against the reference: 1.7e-4 / <= 4e-5; G = 24: <= 2e-6.) The same law as at 256 and 512: what matters is
the depth beyond the core in CELLS of the split scale. B + G = 8 cells fails at the per-cent level; 16 cells is clean to ~1e-4; 24 to
1e-5. **Rule across tiers: B >= 8 and G >= 8 cells, whatever that is in Mpc/h** (512 per Gpc/h: 16 / 16 by the physical default; 256:
8 / 8; 128: 8 / 8, NOT the converted 4 / 4). **DEFAULT since 2026-11-17 (user: "set the 128 default to 8/8 cells"): `Config` floors both widths
at 8 cells (`Config.MIN_CELLS`), and the driver's `CH_GHOST` default has the same floor** -- 16 / 16, 8 / 8, 8 / 8 at 512 / 256 / 128.
Also from this run: the 128-tier three-level IC had only run on the CPU; on the GPU its W-grid windows were indexed on the host and the
build failed. Fixed (`ravel(..., fine=False)` for the W grid); this table is its first GPU run.

### 7.2 Tracers at 256 per Gpc/h: tier-to-tier transfer (2026-11-16)

`investigations/tracer_tier_transfer.py` (`save` on the GPU per tier, `fit` / `fogscan` on the host; records
`results/tracer_tier_transfer_{heft,s3,heft_fogscan}.json`). The SAME phases at both tiers (the 512 noise, exactly Fourier-truncated and
rescaled to unit variance for 256), one 1 Gpc/h tile each, lightcone. The 512-tier model with its validated coefficient sets (LRG,
satellite-rich, BGS-like, BGS_ANY-like; REALISTIC_HALO_MODEL 7.40 / 7.41) defines the galaxy field; the 256-tier channels are fitted to it.
This is a statement about reproducing the validated tier, NOT about Abacus.

**Read first: the two tiers' MATTER fields** (same phases; 256 vs 512 truncated): P_256 / P_512 - 1 = -0.8 / -3.3 / -11 / -26 / -42% at
k < 0.05 / 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.4, 1 - r 8e-6 / 6e-5 / 7e-4 / 2.4e-3 / 5.8e-3. Phases agree; the power difference is mostly
the deposit window at twice the spacing (TSC: ~-17% at k = 0.25) plus the 1x force mesh at dx = 3.9 (~-10% there). Absolute: evolved sigma
2.52 / 1.28, max 462 / 124 at 512 / 256. Every galaxy number below sits on top of this.

**HEFT.**
* The 512-tier coefficients do NOT carry over: used as they are at 256 the galaxy power is off by -15 .. -50% (+45% for BGS_ANY-like) at
  EVERY k including the lowest. Cause: the operators are smoothed at 1 / Lambda = 2 dx / pi and delta^2, s^2 are not mean-subtracted
  (channel means 2.15 / 1.17 at 512, 0.98 / 0.51 at 256). Coefficients are per tier.
* Refitted (all five free, k <= 0.2), WITHOUT FoG: P within -1.3 / -0.5 / +0.1% and 1 - r 2e-4 / 1e-4 / 8e-4 at k < 0.05 / 0.05-0.1 / 0.1-0.2
  (LRG; the other samples alike, satellite-rich 1 - r ~2e-3); -6% and 5e-3 at 0.2-0.3. c_lap goes from -4 to -13 (LRG): it absorbs the
  window. Holding c_1 at its 512 value changes the fit by <= 1% in power in every band, for every sample.
* WITH the potential FoG at its 512 settings (D0 30, alpha 1.2) the refit is 3-5% off in power below k = 0.1: the band potential is
  shallower at this spacing (its k_s = 1.6 is above the tier's Nyquist 0.80), so too few particles are dispersed. Scan of (D0, alpha) at 256
  (eight thresholds 0-70, alphas 0.6-7.5, coefficients refitted at each, shells weighted equally): bracketed optimum **D0 ~ 10 (Mpc/h)^2,
  alpha ~ 2.2**, the same for all four samples (residual / reference power summed over k < 0.2: LRG 1.06e-2 at the 512 settings -> 3.6e-3).
  There: P within 0.5% and 1 - r 3e-4 .. 1e-3 at k <= 0.2 for LRG and BGS-like (satellite-rich 1.1% / 3e-3, BGS_ANY-like 2-3% / 1.5e-3);
  -7 .. -13% at 0.2-0.3. Refitted LRG coefficients there: (1.004, 1.307, 0.348, -0.023, -13.94).
* **DEFAULT since 2026-11-16 (user: "yes, set new default HEFT values"):** the potential width's (D0, alpha) is PER SPACING --
  30 / 1.2 at 512 per Gpc/h (unchanged), **10 / 2.2 at 256 per Gpc/h**, the 512 values (uncalibrated) elsewhere; w stays 0.05 D0.
  `LH_FOG_D0` / `LH_FOG_ALPHA` override for a new run; PINNED per run (`pm_order.json` `heft_fog_pot`; runs made before keep 30 / 1.2, a
  contradicting value is refused; checked on test stamps). The coefficients remain per tier and must be refitted. Usable band at 256: k <= 0.2.

**S3 (collapse ladder).** First reading (three hats, reference coefficients: +430% power, a refit with sign-alternating coefficients)
was WRONG in its explanation -- "the levels are defined in cells". They are not: sigma_l = 0.863 x 1.1696^(l + 2) Mpc/h, masses, barriers
and FoG widths are physical (user: "it should not have the same problem"). What was tied to dx = 1000 / 512, and is now derived from the
spacing (`hs_collapse_anneal.resolved_levels` / `collapse_config`, used by `chunk_hmc_mosaic`; user: "rederive its ladder at this
spacing, make general to handle any grid size, resolution"):

1. *which levels the grid resolves:* sigma_l >= 1.131 cells (the criterion that makes level 4 the first core level at the reference):
   4 .. 13 at 512 per Gpc/h and finer, **9 .. 13 at 256**, 13 alone at 128 (`M.LEVELS`; hats span the resolved set; more hats than
   levels is refused);
2. *the normalisation:* a level computed on a grid decimated n times deposits weight / 8^n, and n depends on sigma_l / dx; the
   coefficients are rescaled C_l(dx) = C_l(ref) x 8^(n(dx) - n_ref) -- this was the factor 8 measured on the top hat;
3. *the gate width:* tau_l^2 = sigma_B^2 + S_unres,l with the unresolved variance of THIS grid's Nyquist cube (a 1e-5 change for
   resolved levels).
At the reference spacing `collapse_config` returns the old constants unchanged (checked: ratios exactly 1).

Test (`tracer_tier_transfer.py s3levels`, one hat per level at both tiers, exact LOS kernel, the same phases;
`results/tracer_tier_transfer_s3lev_levels.json`). The SAME level's painted field at 256 vs 512, NO refit:

| level (centrals) | channel mean 256 / 512 | P_256 / P_512 - 1, k < 0.05 / 0.05-0.1 / 0.1-0.2 | 1 - r same bands |
|---|---|---|---|
| 9 | 0.0207 / 0.0201 | +4.2 / +3.1 / +0.5% | 2e-4 / 4e-4 / 1.8e-3 |
| 10 | 0.0196 / 0.0193 | +2.2 / +1.9 / +1.0% | 1e-4 / 3e-4 / 2.3e-3 |
| 11 | 0.0124 / 0.0122 | +1.3 / +1.6 / +2.6% | 8e-5 / 5e-4 / 3.3e-3 |
| 12 | 0.0068 / 0.0067 | +0.9 / +1.8 / +4.3% | 1e-4 / 7e-4 / 4.8e-3 |
| 13 | 0.0038 / 0.0037 | +0.8 / +2.2 / +6.2% | 2e-4 / 9e-4 / 6.3e-3 |

(satellite channels: +0.2 .. +4.2% / -0.2 .. +3.0% / -0.6 .. -2.3%, 1 - r 1e-4 .. 3e-3; the matter channel itself reads -0.6 / -2.3 /
-7.1% in these bands: the deposit window and force mesh of the coarser tier.) So the ladder DOES carry across spacings: the same level
gives the same field to 1-4% in power below k = 0.1 with r > 0.999, no refit; the residual is largest for the marginally resolved level 9.

What S3 at 256 per Gpc/h CANNOT do is a resolution limit, not a transfer problem: it holds only hosts of M >= 4e14 Msun/h (level 9 up).
The production LRG field (weights 1.22 .. 0.18 on levels 4 .. 8, 0.11 .. 0.016 on 9 .. 13, matter 0.174) refitted over k <= 0.2:

| basis | P - 1, k < 0.05 / 0.05-0.1 / 0.1-0.2 | 1 - r |
|---|---|---|
| the 512 tier's OWN levels 9 .. 13 + matter | +3.8 / -1.5 / -17% | 1.8e-2 / 1.9e-2 / 4.5e-2 |
| 256 tier, levels 9 .. 13 + matter | +6.8 / -0.4 / -20% | 1.8e-2 / 2.0e-2 / 5.0e-2 |
| 256 tier, matter alone (linear bias) | +6.4 / -1.5 / -22% | 2.1e-2 / 2.4e-2 / 5.6e-2 |

The 256 tier does as well as the 512 tier restricted to the same levels -- and barely better than matter alone: an LRG-mass sample lives
below the ladder this grid resolves. **For galaxy samples at 256 per Gpc/h use HEFT** (1 - r 3e-4 .. 1e-3 on the same test); S3 there is a
cluster tracer. Not tried: admitting the marginal levels 7-8 (0.9-1.06 cells) with their unresolved variance in the gate.

**Few S3 levels + a constant linear bias, no FoG, at 256 per Gpc/h** (user, 2026-11-16; `tracer_tier_transfer.py s3few`,
`results/tracer_tier_transfer_s3few.json`): J hats over levels 9 .. 13 (centrals only: no FoG kernel, no satellite split) plus a free
linear term, refitted over k <= 0.2 to 512-tier galaxy fields without FoG. 1 - r at k < 0.05 / 0.05-0.1 / 0.1-0.2 (power in brackets):

| basis at 256 | reference: HEFT LRG (512) | HEFT BGS-like (512) | S3 production LRG (512) |
|---|---|---|---|
| matter alone | 5.1e-3 / 7.9e-3 / 1.7e-2 (+12 / +4 / -17%) | 6.3e-3 / 8.4e-3 / 1.7e-2 | 2.1e-2 / 2.4e-2 / 5.6e-2 |
| 1 hat + matter | 3.1e-3 / 4.3e-3 / 1.1e-2 (+10 / +4 / -11%) | 3.5e-3 / 4.2e-3 / 1.1e-2 | 1.9e-2 / 1.9e-2 / 4.6e-2 |
| 3 hats + matter | 2.6e-3 / 3.9e-3 / 9.7e-3 (+9 / +4 / -10%) | 2.8e-3 / 3.7e-3 / 9.0e-3 | 1.9e-2 / 2.0e-2 / 4.9e-2 |
| O_1 + O_delta (Lagrangian linear bias) | 2.0e-3 / 1.1e-3 / 2.5e-3 (+6 / +3 / -8%) | 3.4e-3 / 1.7e-3 / 2.2e-3 | 2.0e-2 / 2.4e-2 / 5.7e-2 |
| 1 hat + O_1 + O_delta | 1.0e-3 / 8e-4 / 3.9e-3 (+6 / +3 / -7%) | 1.8e-3 / 1.2e-3 / 4.1e-3 | **1.7e-2 / 1.6e-2 / 3.8e-2** |
| 1 hat + O_1 + O_delta + O_lap | 1.0e-3 / 9e-4 / 2.6e-3 (-1.3 / -0.6 / -0.2%) | 1.7e-3 / 1.3e-3 / 3.7e-3 (-1.8 / -1.0 / -0.1%) | 1.7e-2 / 1.6e-2 / 3.7e-2 |
| HEFT, 5 operators | 3.4e-4 / 2.5e-4 / 9e-4 (-0.9 / -0.1 / +0.6%) | 6e-4 / 4e-4 / 1.0e-3 | 2.5e-2 / 2.7e-2 / 5.2e-2 |

Readings. (1) One hat does most of what the levels can: it halves matter-alone's phase error; more hats add ~10% and the coefficients
start alternating in sign. (2) With evolved matter as the linear term the power tilts +10% -> -10% across the band -- nothing in the basis
absorbs the coarse tier's deposit window; the Lagrangian pair (1, delta_L) is better in both r and power, and adding O_lap removes the tilt
(power within 1-2%). (3) The references matter: against HEFT-built fields the HEFT basis wins by construction (3-10x in 1 - r); against
the S3-built LRG field NO 256-tier basis does well (1 - r ~2e-2), and the best is one cluster hat + (1, delta_L), ahead of HEFT. Neither
family reproduces the other across tiers; which is right for a real sample is an Abacus question. (4) The satellite-rich sample gains the
most from the hats (matter alone 2.6e-2 -> 1.3e-2 with one hat; with (1, delta_L) 2.2e-2 -> 1.2e-2): cluster-mass hosts are where S3 at
this spacing has its information.

**What a real calibration at 256 still needs:** the Abacus biasscan through the (now repaired) snapshot mode with 256-tier inputs -- the
true-phase noise re-whitened for the CAMB spectrum and truncated to 192^3, the data and n-bar maps on the coarse nodes.

### 7.4 Tracers against ABACUS at 512 and 256 per Gpc/h (2026-11-17) -- the calibration section 7.2 could not give

`investigations/abacus_tracer_calib_tier.py` (`save` on the GPU, `fit` on the host; records `results/abacus_tracer_calib_lrg_n{512,256}_heft_s3lev.json`).
The production forward in snapshot mode (z = 0.5, flat-sky LOS, Abacus background, the repaired overrides) at the TRUE Abacus phases
on the ATLAS LRG cluster cube: a 750 Mpc/h box of 3 x 3 x 3 tiles (C = 128 at 512 per Gpc/h, 64 at 256), the 500 Mpc/h cube as the
footprint, 38 k LRG hosts (n = 3.0e-4). The true noise is the inverse of the model's OWN IC map applied to Abacus's linear field
(round trip 0.9998 / 0.9995, eps std 1.08 / 1.10); the data are NGP counts on the model's nodes AT THAT SPACING (at 512 they equal the
established file to float32). Fit: footprint-masked, modes k <= 0.2, least squares, Poisson errors. Absolute checks: evolved matter
sigma 1.91 / 0.99, max 383 / 100 at z = 0.5; the data's power is 62 / 9.4 / 5.2 / 3.6 x shot in the four bands below k = 0.2.

**The harness reproduces the established 512-tier calibration**: HEFT, no FoG, k <= 0.2 gives c = (0.774, 1.055, 0.208, -0.097, -3.94);
the record (REALISTIC_HALO_MODEL 7.40, the driver's biasscan on the older dynamics) is (0.976, 1.316, 0.262, -0.163, -3.975) in units of
its mean normalisation 1.231, i.e. (0.793, 1.069, 0.213, -0.132, -3.23).

Residual power in units of the Poisson level (1 = shot noise; below 1 = the sample's sub-Poisson stochasticity resolved), k = 0.01-0.05
/ 0.05-0.1 / 0.1-0.15 / 0.15-0.2, and r in the same bands:

| basis (LRG, fit k <= 0.2) | 512 per Gpc/h: resid / shot | r | 256 per Gpc/h: resid / shot | r |
|---|---|---|---|---|
| matter alone (constant bias) | 8.55 / 1.42 / 1.16 / 1.07 | .972 / .933 / .915 / .884 | 7.56 / 1.64 / 1.43 / 1.34 | .973 / .921 / .881 / .824 |
| O_1 + O_delta (Lagrangian linear bias) | 0.91 / 0.70 / 0.69 / 0.68 | .993 / .962 / .932 / .900 | 2.02 / 0.93 / 0.99 / 1.03 | .984 / .949 / .898 / .840 |
| HEFT, 5 operators, no FoG | 0.84 / 0.69 / 0.68 / 0.67 | .993 / .963 / .933 / .902 | 1.72 / 0.93 / 0.99 / 1.01 | .986 / .949 / .899 / .842 |
| HEFT, potential FoG at the tier's default (1.2 / 2.2) | 0.84 / 0.68 / 0.66 / 0.64 | .993 / .963 / .935 / .906 | 1.75 / 0.91 / 0.97 / 0.98 | .986 / .950 / .901 / .847 |
| S3 centrals, one coefficient per resolved level + matter | 0.57 / 0.46 / 0.50 / 0.50 (10 levels) | .995 / .975 / .951 / .928 | 4.38 / 1.47 / 1.34 / 1.29 (5 levels) | .980 / .924 / .870 / .802 |
| 1 hat over ALL levels 4-13 + matter (2 numbers) | 0.90 / 0.68 / 0.66 / 0.64 | .993 / .963 / .936 / .907 | not available (levels 4-8 unresolved) | |
| 1 cluster hat (levels 9-13) + matter | 6.51 / 1.37 / 1.15 / 1.06 | | 5.99 / 1.60 / 1.43 / 1.34 | |
| 1 cluster hat + O_1 + O_delta | 0.91 / 0.66 / 0.65 / 0.65 | .993 / .965 / .936 / .905 | 2.06 / 0.88 / 0.94 / 0.98 | .983 / .952 / .904 / .848 |
| 1 cluster hat + HEFT 5 | 0.69 / 0.57 / 0.57 / 0.58 | .994 / .969 / .944 / .915 | 1.63 / 0.83 / 0.89 / 0.93 | .987 / .955 / .910 / .855 |

Readings.
1. **At 256 per Gpc/h HEFT is the tracer for an LRG-like sample, as the transfer test said**: its residual is at the Poisson level from
   k = 0.05 to 0.2. The S3 ladder there (levels 9-13 only) is no better than constant bias. Abacus-calibrated 256-tier LRG values at the
   default FoG (D0 10, alpha 2.2), k <= 0.2, model normalised to the data mean: **c = (0.944, 0.938, 0.216, -0.273, -11.54)**, Poisson
   errors (0.007, 0.007, 0.007, 0.019, 0.29). Without FoG: (1.001, 0.929, 0.121, -0.255, -10.26).
2. **The FoG default holds up on Abacus, weakly**: for these centrals alpha 0 -> 2.2 lowers the residual by 2-3% at k = 0.05-0.2 (to 3.5:
   another 2-3%, with the lowest shell 3% worse). The satellite-rich sample is the real test of (D0, alpha): below.
3. **The coarse tier costs about 0.3 of the shot level**: 512 resolves the sample's sub-Poisson stochasticity (residual 0.67-0.69 x
   shot; 0.46-0.50 for the full S3 ladder, consistent with the 0.55 on record), 256 sits at 0.9-1.0. Model power / data power stays
   within 2% to k = 0.15 at 256 and falls to 0.95 / 0.91 at 0.2-0.3 / 0.3-0.4 (512: within 1.5% to 0.4).
4. **A cluster term helps HEFT at both tiers, with a NEGATIVE coefficient**: one hat over levels 9-13 added to HEFT lowers the residual by
   ~10-15% (512: 0.69 -> 0.57; 256: 0.93 -> 0.83 at k = 0.05-0.1), c_hat ~ -2.1 at both tiers -- it removes the galaxies a smooth bias
   expansion over-predicts in the most massive hosts (one central per halo). This is the "few S3 levels + linear bias" combination of
   section 7.2 with its sign found: not a tracer mode today (the hat and the HEFT operators live in different branches).
5. The lowest shell (k < 0.05) is 1.7 x shot at 256 for every basis that contains delta_L (0.84 at 512): the coarse tier's largest scales
   are less well matched -- the same shells where section 7.1 found the ghost-width error. Not separated here.
6. The full S3 ladder at 512 is the best fit but its ten level coefficients alternate in sign (+3.4, -7.3, +7.3, ... +21.8): the
   production parametrisation (a monotone HOD over levels) exists to prevent exactly that; ONE hat over all levels + matter (two numbers)
   already equals HEFT.

**The satellite-rich sample** (same fields, the `satrich` catalogue: centrals + NFW satellites, n = 3.0e-4;
`results/abacus_tracer_calib_satrich_n{512,256}_heft_s3lev.json`), residual / shot in the same four bands:

| basis (fit k <= 0.2) | 512 per Gpc/h | 256 per Gpc/h |
|---|---|---|
| matter alone | 15.0 / 2.40 / 1.92 / 1.73 | 13.4 / 2.63 / 2.23 / 2.05 |
| O_1 + O_delta | 1.37 / 1.03 / 0.99 / 0.99 | 2.77 / 1.28 / 1.35 / 1.41 |
| HEFT 5, no FoG | 0.89 / 0.77 / 0.79 / 0.83 | 2.18 / 1.11 / 1.22 / 1.32 |
| HEFT 5, potential FoG alpha 1.2 | 0.88 / 0.77 / 0.77 / 0.80 | 2.20 / 1.11 / 1.21 / 1.29 |
| HEFT 5, alpha 2.2 (the 256 default) | -- | 2.24 / 1.11 / 1.19 / 1.27 |
| HEFT 5, alpha 3.5 | -- | 2.34 / 1.10 / 1.17 / 1.25 |
| S3 centrals, one coefficient per level + matter | 0.79 / 0.70 / 0.74 / 0.77 | 4.55 / 1.69 / 1.64 / 1.67 |
| 1 cluster hat + HEFT 5 | 0.89 / 0.77 / 0.78 / 0.82 | 2.21 / 1.11 / 1.20 / 1.29 |

512 again reproduces the record (c = (0.027, 1.403, 0.701, -0.074, -0.77) vs the record's (-0.02, 1.41, 0.74, -0.11, -2.27) in the same
normalisation). For this sample the quadratic operators matter (linear bias is 25-30% worse than HEFT at both tiers), the FoG helps by
3-5% at k = 0.1-0.2 and the residual is still falling at alpha = 3.5 with D0 = 10 -- **on Abacus the 256-tier optimum is at or above
3.5, not the transfer value 2.2** (a 2% difference in residual; only D0 = 10 was run). alpha is a free parameter of the model: sample
or profile it, as at 512. The coarse tier costs 0.35-0.5 of the shot level here (1.11-1.27 vs 0.77-0.80), and the cluster hat adds
nothing for a satellite-rich sample at either tier. 256-tier satrich values at the default FoG: c = (0.420, 1.246, 0.810, 0.061, -10.55).

**The FoG scan on Abacus at 256 per Gpc/h, at the 8-cell ghost** (`abacus_tracer_calib_tier.py fogscan`,
`results/abacus_tracer_calib_fogscan_n256.json`; HEFT 5 operators refitted at every setting; mean residual / shot over k = 0.05-0.2):

| D0 \ alpha | 0 | 2.2 | 3.5 | 5 | 7 |
|---|---|---|---|---|---|
| satellite-rich, D0 5 | 1.2135 | 1.1766 | 1.1735 | 1.2119 | 1.3076 |
| satellite-rich, D0 10 | 1.2135 | 1.1835 | **1.1724** | 1.1817 | 1.2201 |
| satellite-rich, D0 20 | 1.2135 | 1.1966 | 1.1884 | 1.1869 | 1.1944 |
| LRG, D0 10 | 0.9768 | 0.9521 | 0.9333 | 0.9197 | 0.9146 |

* Satellite-rich: a bracketed, shallow optimum at **D0 ~ 5-10, alpha ~ 3.5**; the default (10, 2.2) is 1% above it, no FoG 3.5% above.
  The transfer scan's choice of D0 = 10 is confirmed on Abacus; its alpha was low by a third.
* LRG (centrals only): the residual at k = 0.05-0.2 keeps falling to alpha = 7 while the lowest shell gets worse (1.72 -> 2.08 x shot):
  for a sample without satellites the "FoG" is acting as extra smoothing traded against c_lap, not as a dispersion -- not evidence for a
  large alpha.
* The ghost width does not enter the calibration: G = 8 gives the G = 4 numbers to the last digit printed (0.930 / 0.990 / 1.011).
* Not changed: the default stays (10, 2.2). alpha is a free parameter of the model (dU/dalpha is returned): sample or profile it per
  sample; 3.5 is the better starting value for a satellite-rich sample.

### 7.3 Resolution x mesh x tile matrix (2026-11-16; one A100-80GB, `bench_lc_chunk512_full.py`, records `results/bench_lc_chunk*_full_diffpm_n*.json`)

Full model with the IC gradient unless "no IC"; 1x mesh = 8 steps, 2x mesh = 16 steps; B / G = 16 / 8 (512), 8 / 4 (256), 4 / 4 (128).

| per Gpc/h | C | mesh | tracer | forward / gradient (s) | fwd + grad per Gpc^3 (s) |
|---|---|---|---|---|---|
| 512 | 256 | 1x | DM | 0.67 / 1.28 | 15.6 |
| 512 | 256 | 1x | DM, no IC | 0.46 / 0.88 | 10.7 |
| 512 | 256 | 1x | HEFT, no IC | 0.53 / 0.90 (10.4 GiB) | 11.5 |
| 512 | 256 | 2x | DM | 2.05 / 4.08 | 49.0 |
| 512 | 384 | 1x | DM | 1.76 / 3.63 | 12.8 |
| 512 | 384 | 2x | DM | 7.38 / 15.08 | 53.3 |
| 512 | 512 | 1x | DM | 3.83 / 9.37 | 13.2 |
| 512 | 512 | 1x | DM, no IC | 3.65 / 6.19 | 9.8 |
| 512 | 512 | 1x | HEFT, no IC | 3.65 / 5.63 (52.8 GiB) | 9.3 |
| 512 | 512 | 2x | DM | 23.5 / 49.2 | 72.7 |
| 256 | 128 | 1x | DM | 0.17 / 0.27 | 3.6 |
| 256 | 256 | 1x | DM | 0.64 / 1.09 | 1.7 |
| 256 | 256 | 2x | DM | 1.68 / 3.41 | 5.1 |
| 256 | 256 | 1x | HEFT | 0.65 / 1.06 (9.0 GiB) | 1.7 |
| 256 | 512 | 1x | DM | 3.94 / 7.74 | 1.5 |
| 256 | 512 | 2x | DM | 13.8 / 34.9 | 6.1 |
| 128 | 128 | 1x | DM | 0.16 / 0.26 | 0.4 |
| 128 | 128 | 2x | DM | 0.38 / 0.66 | 1.0 |
| 128 | 128 | 1x | HEFT | 0.14 / 0.23 (2.5 GiB) | 0.4 |

Peak memory is recorded for the BFC (HEFT) rows only. Startup sigma_8 within 0.5% of the band-limited expectation in every row. Every
(tier, mesh) of v1 runs at every tile size tried, up to C = 512 on one device.

**Fix found by the matrix (`LH_LP_BWD`, `make_lpt_coarse`):** every 16-step C = 512 backward failed in XLA ("Autotuning failed ...
wrapped_transpose f32[16, 3, 544^3]"): the long-range source deposit's VJP was autodiff through the epoch map, whose tape is (N_P, 3, LT^3)
-- 7.7e9 elements at 16 epochs. Not the mesh and not the memory layout (the lean layout fails the same way). `LH_LP_BWD=scan` writes the
same sum epoch by epoch (no tape); `auto` (default) uses it only where the tape exceeds 2^32 elements, i.e. only where the old path cannot
run; agreement with autodiff 3e-7 (`investigations/gate_lp_bwd_scan.py`, `results/gate_lp_bwd_scan.json`). The 2x C = 512 tile is slow per
volume (72.7 vs 49-53 s per Gpc^3 at C = 256 / 384) and its memory layout was the planner's resident choice under the platform allocator.

## 9. The settings layer, the Config passed down, other cosmologies, no DISCO-DJ at import (2026-11-17) -- BUILT, gated

(Numbered 9; placed before the open-items list, which stays last.)

**`hyppm/settings.py`.** Every engine module read its switches from `os.environ` (297 reads in 20 modules). They now read them from
`hyppm.settings.ENV`, a mapping with the same interface that looks in an EXPLICIT layer first and in the process environment second.
* Nothing activated: `ENV` is the environment -- launchers and scripts that export variables behave as before.
* `settings.activate(mapping, source)` installs explicit settings without touching `os.environ`; an explicit setting beats an exported
  one; changing a value that was already read is refused (the module that read it has acted on it).
* Every read is recorded: `settings.snapshot()` = name -> (resolved value, source: `explicit:<who>` | `environment` | `default`).
  FORMAT `hyppm-settings-1` (`settings.write_snapshot(path, extra)`): `{"format", "settings": {name: {"value", "source"}}, ...extra}`.
* Writes (`ENV[...] =`, `setdefault`, `update`) still go to `os.environ`: the engine sets variables JAX / XLA read (the allocator).
* The mechanical edit is `investigations/refactor_settings_layer.py` (idempotent; rerun it if a new `os.environ` read appears).

**`diffpm.Model(config)`** now hands the Config to the engine through `settings.activate(engine_env(cfg), "diffpm.Config")`;
`model.record()` / `model.write_record(path)` give FORMAT `diffpm-run-1`: `{"format", "config": Config.to_dict(), "engine_settings":
snapshot}` -- the exact answer to "what was this run configured with" (a small build reads 86 settings; the record lists each).
**Several Configs in one process** (same day): the engine still evaluates most settings at import, so each Config gets its OWN
instances of the engine's modules -- `settings.new_scope()` forgets the explicit layer and the read record and drops `hyppm.*` from
`sys.modules`; the next import evaluates them under the next Config, while the earlier model's closures keep their module objects.
Measured: a 256-tier DM-only model and a 512-tier HEFT model in one process equal the same Configs in separate processes exactly
(0.0), and the first stays usable after the second is built; each `record()` is its own. Shared by all: the JAX backend (allocator,
float width: fixed by the first Model). The cost is a second import + build, not a restructure; moving the constants into `build()`
(rebuild plan 3.2) remains the clean form.

**Other cosmologies, end to end.** Two settings carry a cosmology into the engine (diffpm physics only):
`HYPPM_COSMO_PARAMS` = JSON of `CosmoParams.to_dict()` and `HYPPM_PK_TABLE` = a `diffpm-pk-1` table; `Config.cosmo` +
`Config.power_table` set them. `hyppm/physics.py`: `table_path()`, `base_tag()` (the kernel-fit cache name: `camb_quijote_fiducial` for
the packaged table, `tbl_<file stem>_<sha1 of (k, P)[:8]>` otherwise), `apply_cosmo()` (heft_common's cosmology dict -- every engine
module's source of Omega_m, h, ... -- follows the configuration), `check_cosmo_table()` (the table's own parameters must equal the
configured ones to 1e-6: a table of another cosmology under this background is refused). `build_cosmo()` builds the DiffPM cosmology
object from the full CosmoParams (dark-energy / growth model included). The IC kernels are refitted per (dx, table) on first use
(minutes on a CPU) and cached. PINNED per run: `pm_order.json` `spectrum` = the fit tag (older runs: the Quijote fiducial; a process
with another table is refused). Tables written with the JaxCosmo environment's python (`python -m diffpm.power write`):
`diffpm/data/pk_test_w0wa_camb_cb.npz` (h 0.70, Omega_m 0.28, Omega_b 0.046, n_s 0.97, sigma_8 0.80, w0 -0.9, wa -0.3) and
`pk_abacus_c000_camb_cb.npz` (cb, no massive neutrinos).
* The engine's IC windows are sized for kernel halos 29 / 24 cells (the Quijote fit's); a spectrum whose fit needs less runs inside them
  (the w0-wa table: 24 / 24); one that needs MORE is refused with the numbers (bigger windows are not built).

**DISCO-DJ is optional at import.** 34 top-level `from discodj ... import` lines in 23 hyppm modules became
`hyppm._optional.optional(...)`: the real object when DISCO-DJ is installed (legacy paths and their gates unchanged), otherwise a
placeholder that can be imported and subclassed but raises `MissingDependency` on use (`investigations/refactor_optional_discodj.py`).

**Gates.**

| check | result |
|---|---|
| settings refactor, before vs after (`gate_lc_speed_equivalence.py`, 2 x 2 x 1 of C = 128, `results/..._set_*_settings.json`): fields P - 1 / 1 - r | 512 HEFT 6e-8 / 9e-11; 256 HEFT 9e-8 / 6e-10; 512 S3 2e-7 / 7e-11; 512 2x mesh 4e-7 / 4e-11 (the run-to-run floor of the same code: 6e-8 / 9e-11) |
| same, gradient | 1e-4 / 2e-7; 2e-5 / 6e-7; 3e-5 / 4e-7; 9e-4 / 2e-6 (floor 2e-4 / 2.5e-7; the 2x-mesh row re-measured below) |
| the Config reaches the engine and `os.environ` is untouched; record complete (`test_cpu_suite.py settings`) | pass |
| w0-wa cosmology through the Config: engine growth D(0.1) and E(0.5) equal that cosmology's to 1e-9 / 1e-12 and differ from Quijote's; dict and table are its own; sigma_8 of the table 0.80; cell-scale std of delta_L within the all-mode expectation | pass (`gate_diffpm_suite_cosmology_config.json`) |
| production IC stage vs FFT + the w0-wa table, its own kernel fits (C = 64, 256 per Gpc/h; settings from the environment) | pass (bound 1e-3 / 1e-4) |
| build + forward + gradient with `discodj` UNIMPORTABLE (`smoke_no_discodj.py`, `NODJ_BLOCK=1`): DM only (256), HEFT, S3 (512) | all run |

**The CPU test suite** (`tests/diffpm/test_cpu_suite.py`; pytest or `python ... [names]`; one subprocess per test, small tiles, no GPU,
~30 min on a shared node, record `results/gate_diffpm_cpu_suite.json`): cosmology, pins, ladder, settings, no_discodj, lp_bwd,
ic_vs_fft, ic_adjoint, calibration (absolute: sigma_8 on the grid's own modes, cell-scale std, evolved skewness floor from the table),
tiles (2 x 2 x 2 mosaic vs one tile), grad_f64, grad_f64_heft, cosmology_config, ic_vs_fft_w0wa -- 14 / 14 pass.

### 9.2 `make_lc_chunk` split, first stage (2026-11-17) -- LIVE, gated

`investigations/refactor_split_chunk.py` moves top-level `if <FLAG>:` blocks of `make_lc_chunk` into their own modules, mechanically:
it computes from the AST (scope-aware: a nested function's parameters and locals, lambda parameters and comprehension targets are not
references to the enclosing function) what a block READS from the enclosing function (inputs), which module globals it uses, what it
DEFINES that later code uses (outputs), and which enclosing names its nested functions use that are defined only AFTER it (late-bound
closures). The body moves verbatim into `def build(g, late, <inputs>)`; `g` is the lightcone module (globals bound at build time),
`late` a dict `make_lc_chunk` fills once the late names exist; outputs a configuration's branch never binds come back as `None` (in the
closure they were unbound locals that path never touched -- the first version returned them by name and broke the 2x-mesh path).

| module | was | lines | inputs / outputs / late / module globals |
|---|---|---|---|
| `hyppm/lightcone/lc_convf.py` | `if CONVF:` -- deposit, multilevel short range, far field + B_k, transposes, the step | 289 | 9 / 28 / 4 (`PGD_FUSE`, `PGD_SKIP0`, `pgd_force`, `pgd_pot`) / 15 |
| `hyppm/lightcone/lc_lut.py` | `if RPRIME_LUT or INTERP_LUT:` -- the lookup tables | 29 | 6 / 2 / 0 / 4 |
| `hyppm/lightcone/lc_heft_fog.py` | `if HEFT and FOG_POT:` -- the potential-width dispersion | 42 | 9 / 2 / 0 / 13 |

`lightcone_hmc_mosaic.py` 3489 -> 3143 lines. Gates: CPU, split vs the previous code, forward AND gradient exactly equal (0.0) for
DM only (256), HEFT, S3, HEFT + in-loop PGD fused and unfused (512), and the snapshot overrides apply (float64 gradient gate the same
digits); GPU against the references saved before any of the day's refactors (`results/gate_lc_speed_equivalence_set_*_split.json`):
512 HEFT 9e-8 / 9e-11, 256 HEFT 4e-8 / 6e-10, 512 S3 1e-7 / 8e-11, **512 2x mesh (pyramid) 2e-7 / 3e-10** in fields (P - 1 / 1 - r),
gradients at the floor; CPU suite 15 / 15 on the split engine. Still in the closure: the painting and its VJPs, the reversible adjoint
`back_lc`, the dynamics scan, the planner (they are nested functions, not flag blocks: the tool does not move them).

### 9.1 The BAO level at 128 per Gpc/h (2026-11-17) -- BUILT, gated, in `auto`

At dx = 7.8125 Mpc/h the fine grid IS the BAO lattice (LB = 0 coif3 levels): the two radial kernels act on the noise itself, the fields
the pass-2 windows are cut from live on the fine grid (no prolongation in pass 2, no restriction in pass 1), and the coarse level sits
two levels below (`fftfree_ic_chunked.make`, the `LB == 0` branch: `md = P2(cd) + K_d e`, `mp = P2(cp) + K_p e`, long-range potential
`cp + 2^-3 S2(K_p e)`; hand-written transpose as for LB = 1 with two levels). `HYPPM_IC_LEVELS=auto` is now 3 at 512, 256 AND 128.

| check at 128 per Gpc/h (CPU) | two levels | three levels |
|---|---|---|
| production IC stage vs FFT + CAMB, worst dP in band / 1 - r (C = 128, the 1 Gpc/h box) | 4.4e-2 / 5.6e-5 (FAIL) | **7.2e-4 / 2.2e-7 (pass)** |
| IC adjoint (C = 64): linear dot test / psi_2 central difference | -- | 7.4e-6 / 8.6e-6 |
| end-to-end gradient, float64 (C = 32, DM only): white / smooth | -- | 3.3e-8 / 9.7e-6 |

Fit numbers of that tier (printed by the build): fine operator err 4e-4 (tight band), coarse level 3.6e-4 / 5.2e-3 (delta / phi,
direction-averaged), BAO kernels 1.8e-4 / 2.9e-4. The phi coarse fit (5e-3) is the weakest piece at this spacing; the gate above is on
delta_L. Cost and the buffer / ghost widths at 128 are not measured (B = 4 / G = 4 is the Mpc/h conversion; section 7.1's finding that
the ghost shell matters in CELLS of the split scale applies here even more).

## 10. Production configurations v1 (state of 2026-11-18)

`diffpm.presets.tile(n_per_gpc, tracer=, mesh_factor=, core=)` returns these as explicit Configs; `presets.TIERS` holds the same record.
Widths in cells (31.25 Mpc/h with an 8-cell floor); 1x mesh = 8 steps, 2x = 16; 2LPT start a = 0.1; three-level FFT-free IC; convf force
(pyramid at 2x); Hermite crossing with the chunk-wise stop; lptbc long range; one A100-80GB; times forward / gradient, full model with the
IC gradient.

| | 512 per Gpc/h | 256 per Gpc/h | 128 per Gpc/h |
|---|---|---|---|
| dx (Mpc/h) | 1.953 | 3.906 | 7.8125 |
| buffer / ghost (cells) | 16 / 16 | 8 / 8 | 8 / 8 |
| C = 512 tile, DM only | 3.83 / 9.37 s (G = 8) | 4.02 / 7.88 s | 8.62 / 13.25 s |
| C = 512 tile, HEFT | 4.91 / 8.12 s, 54.7 GiB | 4.77 / 7.07 s, 48.1 GiB | -- |
| C = 256 tile | 0.67 / 1.28 s (DM, G = 8) | 0.65 / 1.06 s (HEFT, G = 4) | 1.12 / 1.69 s (DM), 1.17 / 1.65 s (HEFT, 9.7 GiB) |
| volume of a C = 512 tile | 1 Gpc^3/h^3 | 8 | 64 |
| IC vs FFT + CAMB, worst in band | 3.6e-4 | 3.1e-4 | 7.2e-4 |
| mosaic vs one wide-ghost tile, matter (lowest shell / rest) | ~1e-4 / <= 4e-5 | 7e-4 / <= 1e-4 | 1.5e-4 / <= 1.2e-4 |
| end-to-end gradient, float64 | 8e-9 .. 3e-6 | 4e-8 .. 2.5e-6 | 3e-8 .. 1e-5 |
| vs Quijote (matched phases, z = 0), 1x / 8 steps, P at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 | -0.93 / -2.77 / -6.69% (1 - r 2.8e-4 / 8e-4 / 2.4e-3) | -5.7 / -12.8 / -24.6% (1 - r 3.1e-4 / 1.8e-3 / 1.1e-2) | -24.5 / -43.6% / -- (1 - r 1.1e-2 / 4.8e-2); section 10.2 |
| ... 2x mesh / 16 steps | (documented in PM_CONVOLUTION_DESIGN.md) | **-0.13 / -0.93 / -2.85%** (1 - r 5.2e-4 / 1.7e-3 / 6.9e-3) | +3.8 / +7.7% / -- (1 - r 4.9e-3 / 2.5e-2) |
| HEFT potential FoG default (D0, alpha) | 30, 1.2 | 10, 2.2 (Abacus optimum for satellites ~3.5) | 30, 1.2 (carried over, uncalibrated) |
| tracers on Abacus (residual / shot, k 0.05-0.2) | HEFT 0.64-0.68 (LRG), 0.77-0.80 (sat); S3 0.46-0.50 | HEFT 0.91-0.98 (LRG), 1.10-1.27 (sat); S3 = clusters only | not calibrated |
| usable k for galaxies | <= 0.3 | <= 0.2 | -- |

Notes. The 128 tier costs ~2x the 256 tier per tile because its BAO kernels act on the fine grid itself (section 9.1): it is half as
cheap per cell and 4x cheaper per volume. The 2x mesh costs 3-4x at every tier (section 7.3) and its accuracy gain is documented at 512
only. Every (tier, mesh, tracer) of v1 builds and runs through `diffpm.Model` (24 / 24, `results/smoke_diffpm_model.json`, 2026-11-17)
and the CPU suite passes (15 / 15) at these defaults.

**What "production ready" still lacks** (2026-11-18): (1) the INFERENCE DRIVER and the MULTI-GPU / multi-node paths re-gated after the
refactors of 2026-11-16 / 17 (every gate above used one device and the forward model directly) -- in progress, see section 10.1;
(2) the package reinstalled so `diffpm` is importable without the repository on the path; (3) a commit: none of the work since
2026-11-01 is under version control; (4) accuracy vs an N-body at 256 and 128 per Gpc/h; (5) the tile runtime with halo exchange and
the FFT-free inference layer (rebuild plan steps 6-7), which are not needed to run but are needed to scale.

### 10.1 Multi-GPU and driver re-gating after the refactors (2026-11-18)

* MAP driver, one GPU, 2 x 2 x 1 of C = 128, HEFT, new run at the defaults: pins correct, WF-CR start, 8 iterations at 8 s; realisation
  kurtosis 0.00, A outside the footprint 0.92-1.08, startup sigma_8 0.8354 (expected 0.8337). The first single-probe Fisher had 5 of 6
  shells negative (as October's production logs at low S/N); the refreshes were mostly positive.
* 4-GPU group (`slurm/gate_diffpm_ndev4.sbatch`, pmap over devices, per-device IC coarse split with the BAO level) against the
  single-device references saved BEFORE the refactors: 512 HEFT g / m 1.7e-7 / 7.0e-7 in P, 1 - r < 1e-9; 256 HEFT 3.5e-7 / 2.5e-7.
  Warm 0.23 / 0.36 s and 0.21 / 0.34 s forward / gradient for the 2 x 2 x 1 of C = 128 (one device: 0.75 / 1.24, 0.62 / 0.98).
* The gradient's lowest-shell difference in these gates (1e-4 .. 8e-4 in P at k < 0.025, 1 - r 1e-7) is the float32 run-to-run floor,
  not a multi-device effect: the same size between two identical single-device runs (`set_n512_heft_floor`: 2e-4), and consistent
  with incoherent roundoff of relative size 4e-4 on the ~10 modes of that shell (the gradient is red: its low-k part is small against
  the white roundoff of the whole array; its sum changes by factors between runs). The float64 gates read 1e-7. This closes the
  "lowest-shell 5e-4" open item.
* 2x mesh on 4 GPUs (61540684): g / m 3.6e-7 in P, 1 - r 4e-10; 0.71 / 1.29 s (one device 2.30 / 4.25).
* 4 NODES, 16 GPUs (61543511, `lc_map_chunk_4node.sbatch`, 8 x 8 x 1 tiles of C = 256 = 4 x 4 x 0.5 Gpc/h, HEFT, slab-sharded): built,
  startup sigma_8 0.8336 (expected 0.8339), matter sigma 1.99 / skew +18.2 / max 515, WF-CR start at 1164 s, iteration 0 in 102 s with
  realisation kurtosis 0.00 and A outside the footprint 0.99-1.01. The multi-node path works after the refactors (debug queue: one
  iteration only).
* 6 x 6 x 1 production-size MAP on one node (`diffpm_prod_1118`): the 30-minute debug chunk completed the setup (sigma_8 0.8342 vs
  0.8339, skew +19.1, kurtosis 0.00, A outside 1.00-1.04) and cached it; two 4-hour chunks queued (61541555, 61541556).

### 10.3 Timings and compile times of the v1 configurations (2026-11-18)

One A100-80GB, full model with the IC gradient, warm forward / gradient; "compile" = the first forward / first gradient call; "build" =
model construction (kernel fits, tables, memory plans). Records `results/bench_lc_chunk*_full_diffpm_{prod,kern}_*.json`.

| tier | mesh / steps | tile | tracer | fwd / grad (s) | compile fwd / grad (s) | build (s) | per Gpc^3/h^3 fwd / grad (s) |
|---|---|---|---|---|---|---|---|
| 512 | 1x / 8 | C = 512 | HEFT | 4.87 / 8.09 | 76 / 138 | 239 | 4.9 / 8.1 |
| 256 | 1x / 8 | C = 512 | HEFT | 4.77 / 7.07 | 71 / 146 | 229 | 0.60 / 0.88 |
| 256 | 2x / 16 | C = 512 | DM | 21.8 / 39.4 | 109 / 198 | 343 | 2.7 / 4.9 |
| 256 | 2x / 16 | C = 512 | HEFT | 23.1 / 42.0 | 106 / 199 | 394 | 2.9 / 5.2 |
| 256 | 2x / 16 | C = 256 | HEFT | 1.88 / 3.63 | 121 / 193 | 111 | 1.9 / 3.6 |
| 128 | 1x / 8 | C = 512 | DM | 8.62 / 13.25 | 125 / 214 | 282 | 0.13 / 0.21 |
| 128 | 1x / 8 | C = 256 | DM | 1.12 / 1.69 | 111 / 194 | 94 | 0.14 / 0.21 |
| 128 | 1x / 8 | C = 256 | HEFT | 1.17 / 1.65 | 69 / 124 | 25 | 0.15 / 0.21 |

The 256 tier at 2x / 16 costs 4.6x / 5.6x its 1x tile at C = 512 (lean memory layout, platform allocator) and 1.9 / 3.6 s per Gpc^3 on
C = 256 tiles (resident layout): against the 512 tier at 1x (4.9 / 8.1 s per Gpc^3) that is 1.7x / 1.6x cheaper on C = 512 tiles and
2.6x / 2.2x cheaper on C = 256 tiles -- prefer C = 256 tiles for the 256 tier at 2x. (Section 10.2's "2-2.7x" was an estimate; these
are the measurements.) A cold start costs 5-10 minutes (build + both compiles) in every configuration. Kernel-count experiment:
PM_CONVOLUTION_DESIGN.md "Kernel count" (fewer far-field Gaussians: same fields, -3% gradient, -33% gradient compile time).

### 10.2 The coarser tiers against Quijote (2026-11-18)

Until today only the 512 tier had an N-body comparison. Inputs: the Quijote fiducial 512^3 matched-phase psi_1, psi_2 and z = 0 density,
brought to 256^3 and 128^3 by exact Fourier truncation (`investigations/quijote_fid_downsample.py` -> `quijote_hr_matched/fid256`,
`fid128`); forward = `quijote_hr_matched_forward.py` (`QH_RES=256|128`, 2 x 2 x 2 tiles of C = RES / 2, B = 8, G = 8, convf, from a = 0.1),
its field deposited on its own mesh and compared per band with the truncated truth over the whole box. Absolute: truth sigma 3.20 /
skew +11.9 / max 428 at 256^3 (1.63 / +4.5 / 85 at 128^3); model 2.72 / +18.6 / 457 (1.22 / +6.5 / 91).

P / P_Quijote - 1 (1 - r):

| k (h/Mpc) | 512, 1x / 8 | 256, 1x / 8 | 256, 2x / 16 | 128, 1x / 8 | 128, 2x / 16 |
|---|---|---|---|---|---|
| 0.025-0.05 | +0.12% (7e-6) | -0.30% (2e-6) | -0.07% (4e-6) | -2.7% (1.3e-4) | +0.67% (9e-5) |
| 0.05-0.1 | +0.01% (5e-5) | -1.6% (1.9e-5) | +0.07% (6e-5) | -8.8% (1.3e-3) | +1.9% (8e-4) |
| 0.1-0.2 | -0.93% (2.8e-4) | -5.7% (3.1e-4) | -0.13% (5.2e-4) | -24.5% (1.1e-2) | +3.8% (4.9e-3) |
| 0.2-0.3 | -2.8% (8.3e-4) | -12.8% (1.8e-3) | -0.93% (1.7e-3) | -43.6% (4.8e-2) | +7.7% (2.5e-2) |
| 0.3-0.5 | -6.7% (2.4e-3) | -24.6% (1.1e-2) | -2.9% (6.9e-3) | -- | -- |

Reading. (1) The 1x mesh's power deficit is set by the FORCE-mesh spacing: 256 at 1x is 6x worse than 512 at 1x at k = 0.1-0.2, and
the 256 tier at 2x (the 512 tier's force mesh, 16 steps) has LESS deficit than the 512 tier at 1x / 8 at every band to 0.5. (2) Phases
are set by the PARTICLE spacing: 1 - r at 256 is the same at 1x and 2x for k < 0.3 (5e-4 / 1.7e-3 at 0.1-0.2 / 0.2-0.3), about 2x the
512 tier's. (3) So for matter to k ~ 0.3 the **256 tier with the 2x mesh** is the cheap accurate configuration: per volume about 8x
fewer cells at 3-4x the cost per cell (section 7.3), i.e. ~2-2.7x cheaper than the 512 tier at 1x with better power and 2x worse
phases. The 256 tier at 1x is a k <= 0.05 configuration (1.6% low at 0.05-0.1). (4) The 128 tier is a k <= 0.05 configuration at
either mesh; at 2x its power overshoots (particle noise near its Nyquist 0.40). Caveats: one z = 0 box; this is the periodic harness
with spectral LPT inputs, not the lightcone path with FFT-free ICs (which agree at 3e-4 / 7e-4 at these tiers); the truncated psi_2
is the band-limited part of the 512^3 one, not what a 256^3 run synthesises; the tracers at 256 were calibrated on the 1x forward
(section 7.4) and must be refitted at 2x. No default was changed.

## 11. Is a halo exchange needed? What tiles still share (2026-11-18)

Question (user): with Lagrangian tiles and a sufficient buffer, can the mosaic be entirely parallel, with no exchange?

What one forward + gradient shares between tiles today, in order:

| # | what | when | size per tile | needed? |
|---|---|---|---|---|
| 1 | the noise halo (the parameters under the tile's IC window) and its adjoint fold | once before / after | fine halo | yes: overlapping tiles read the same parameters; data movement, not model work |
| 2 | the coarse IC levels (coarse + BAO fields) | IC stage | coarse grid | computed per rank with a halo; per tile from the same noise halo once the tile runtime exists |
| 3 | **the 2LPT long-range source**: each tile deposits its CORE-owned lattice particles; a tile's Dirichlet window (102 Mpc/h beyond its potential window) reads its neighbours' deposits. Today a global coarse array + `DI.allreduce` | IC stage (a function of the ICs only), all epochs at once | N_P x 83^3 floats (18 MB at C = 128, 8 steps) | **yes -- measured below** |
| 4 | the mean of that source (one scalar per epoch) | with 3 | scalar | a reduction; removable (the deposit conserves mass) |
| 5 | the painted output's halo (core-owned particles paint into neighbours' cells) | once at the end | fine halo | yes with core-owned painting |
| 6 | the inference layer's FFTs (prior, spectra) | driver | global | rebuild plan step 7 |

Nothing is exchanged DURING the dynamics: convf's evolved far field uses the tile's own deposit, and the 2LPT reference B_k is built from
item 3 before the first step. So the N-body, crossing, RSD and painting of all tiles are already independent; the sharing is one
neighbour-sized message at the IC stage and one at the end.

**Can item 3 be dropped?** Tested forward-only (`LH_LR_SRCTEST=d:fill`): each tile keeps the assembled source only within d coarse cells
(7.8 Mpc/h) of its own potential window and fills the rest of its Dirichlet window from what it has itself. 2 x 2 x 1 of C = 128 (+16, 16-cell
ghost), 512 per Gpc/h, HEFT, against the assembled source; P ratio - 1 at k < 0.025 / 0.025-0.058 / 0.058-0.1, matter (galaxies alike):

| kept to | fill | k < 0.025 | 0.025-0.058 | 0.058-0.1 | above | 1 - r |
|---|---|---|---|---|---|---|
| window + 31 Mpc/h | zero | -8.8e-3 | +9.9e-3 | +3.0e-3 | 1e-3 | 4e-4 at every k |
| window (= mesh + 31) | zero | 2.8-4.3e-2 | | | | 7e-2 .. 1e-1 |
| window + 31 Mpc/h | linear | -3.4e-3 | -3.2e-4 | +2.9e-4 | < 1e-4 | <= 4e-5 |
| window | linear | +2.4e-3 | -8.7e-4 | +9e-5 | < 1e-4 | <= 7e-5 |
| mesh edge | linear | -6.4e-3 | +2.2e-3 | -7.1e-4 | <= 1e-4 | <= 2e-4 |
| buffer / ghost boundary | linear | -8.4e-3 | -7e-4 | +1.9e-3 | 2-5e-4 | <= 5e-4 |
| 31 Mpc/h inside the buffer | linear | -9e-3 | -2.2e-2 | -2.7e-2 | 1-2e-2 | to 6e-3 |

"linear" = D lap phi_1 of the coarse IC field, smoothed like the source: correlation with the true source 0.975 at the first epoch and
0.96 mid-run, but only 0.81 of its rms -- the coarse IC level alone lacks the part of the 14 Mpc/h-smoothed density that the fine level
carries. Reading: without its neighbours' source a tile is wrong by 2e-3 .. 6e-3 in power on the largest scales (phases stay good with
the linear fill), 20-60x the 1e-4 the assembled source gives, and the same size as the thin-ghost error section 7.1b removed. A better
fill needs the fine IC level over the 133 Mpc/h shell, i.e. ~1.7-1.9x the IC work and memory of a C = 512 tile; the message it replaces is
18-150 MB once per forward. **Decision: keep the exchange; it belongs to the IC stage.** What should change is its FORM: a neighbour
message (26 neighbours, the coarse shell only) instead of a global coarse array and an allreduce, whose memory grows with the whole
volume. That, with item 2 per tile, is the tile runtime (rebuild plan step 6). Not tested: a tile that deposits its buffer and ghost
lattice itself and exchanges nothing but a NARROWER shell; item 5 without a fold (each tile painting all its particles and keeping its
core cells), which needs the buffer to cover displacement + FoG reach.

## 12. Installed copy: data files, caches, packaging (2026-11-18)

Until today the engine only ran from the source checkout: it read three calibration records from the repository's `results/` and had
this project's scratch paths written into it. Now:

* `hyppm/_data.py`: `find(name)` -- a small calibration record, looked up in `HYPPM_DATA_DIR`, then the checkout's `results/` (a
  regenerated record wins), then the packaged `hyppm/data/` (shipped: the S3 tracer's `HS_S0_GATES_res128.json`,
  `HS_C1_S1_res512_model_exact.json`, `HS_GALRSD_real2_raw_pwhessian_sc_gfsat.json`); `out_dir()` -- where modules write records (the
  checkout's `results/`, else `HYPPM_OUT_DIR` / the working directory; never inside the installed package); `scratch()` -- the root of
  caches and run directories: `HYPPM_SCRATCH`, else `$PSCRATCH` / `$SCRATCH` (on Perlmutter exactly the paths used so far), else
  `~/.cache/hyppm`. Under it: `hyppm_runs/diffpm_ic_fits/` (kernel fits per spacing and spectrum, `IC_FITS_DIR` overrides),
  `jax_compile_cache/`, `hyppm_runs/` (run directories).
* `pyproject.toml` ships `hyppm/data/*.json` and `diffpm/data/*.npz`.
* Gate (wheel built from a copy of the tree, installed with `pip install --target` into a throwaway directory, run from OUTSIDE the
  repository with only that directory on the path): 256 per Gpc/h HEFT forward + gradient ok; **512 per Gpc/h S3 with an EMPTY scratch
  root ok** -- the kernels are fitted on first use from the packaged CAMB table (64 s) and cached; a cold start then costs ~8 min for a
  C = 64 tile (fits + build + two compiles).
* Trap found: the shared LagrangianCA environment's own setuptools is damaged (a vendored data file is missing), so
  `pip install -e . --no-build-isolation` FAILS there; build with isolation (`pip wheel . --no-deps`, needs network) or repair
  setuptools first. The editable reinstall of the shared environment is still not done (user's go-ahead: running jobs import from it).
* Still project-specific, harmless for the production model (paths that are only used by legacy / analysis entry points, never
  created at import): `heft_common.QUIJOTE_DIR` / `CACHE_DIR`, `lightcone_mosaic.OUT`, `hs_collapse_anneal.OUT`, the legacy
  `IC_FITS` pickle.

## 13. Multi-node host overhead (2026-11-18, user: "get the multi-node hosting working and production ready ... using the new production DiffPM versions")

**Where the time went** (profiles already on record). The 25-rank 5 x 5 x 1 Gpc/h block-frame layer of 2026-11-14 (one C = 512 tile per GPU,
`results/bench-block-mosaic-61331150.out`): 32 / 38 s per tile forward / gradient against ~5 / 8 s alone. Rank 0's forward: `ic.coarse2` 7.5 s +
`ic.coarse1` 6.4 s (the IC's GLOBAL coarse operators, evaluated whole by every rank), `f.fold` 6.1 + `f.unfold` 1.1 s (host numpy halo fold of the
5-channel extended field), the model itself ~9 s; gradient: `ica.coarse1_b` 11.4 + `ica.coarse2_b` 9.6 s, the model ~12 s. Today's 4-node DiffPM MAP
(61543511, 8 x 8 x 1 of C = 256, slab frame, 4 GPUs per rank): 102 s per iteration for ~8 s of tile work per rank; its split is being measured
(below). Measured cost of the coarse operators on ONE A100 at the layer's 640 x 640 x 128 coarse grid: 20 pole solves 3.8 s, each compact kernel
~1 s (cd + cp shared 6.4 s, the BAO level's two kernels 1.7 s, c2 6.9 s); at 128^3 (one tile) 0.2-0.25 s.

**Built (each gated equal to the previous path):**
1. **The job-wide coarse split, `LH_IC_GSPLIT`** (auto = on with > 1 process; 1 forces it on the local devices; 0 = the per-rank operators):
   `hyppm/ic/coarse_dist.py`. Each global coarse operator is a sum of independent pieces -- the multigrid pole solves, every compact kernel (K_B of
   each output, the BAO level's kernels, which act on the RAW input, K_B on the mean-removed one) in x-slabs on their own periodic halo, the mean
   term -- dealt out over every GPU of the job, one device `psum`, every rank reads its first device. Adjoint = the VJP of the same per-device map,
   psum'd. Wired in `fftfree_ic_chunked.make` for all three tiers (LB = 2: one operator with the BAO kernels added; LB = 1 / 0: coarse operator on
   S(e), BAO operator on e, restriction / prolongation on the rank's GPU 0, the transpose as the hand-written one). Gates:
   `tests/diffpm/coarse_dist_check.py` (float64, vs `apply_coarse_shared` + `baolevel.apply` / `apply_coarse`, forward and adjoint): 4 simulated
   CPU devices <= 8.4e-13, one GPU <= 3.3e-13 (`results/gate_coarse_dist_*.json`); full model, 2 x 2 x 1 of C = 128 + B 16, HEFT, one GPU,
   `LH_IC_GSPLIT=1` vs 0 (`gate_lc_speed_equivalence.py`, tags gs0_n* / gs1_n*): galaxy / matter P within 1.8e-7 / 4.0e-7 / 3.4e-7 and 1 - r <= 7e-9 at
   512 / 256 / 128 per Gpc/h; gradient P 2.7e-4 / 2.5e-5 / 5.8e-5, 1 - r <= 1.6e-6 (the float32 gradient run-to-run floor, section 10.1).
2. **Device-side halo fold / unfold for several processes, `LH_FOLD_DEV`** (default 1): `shard.SlabFrame` / `BlockFrame` `pre_dev` / `post_dev`
   now exchange the halo slabs GPU to GPU (one pmap of two ppermutes over the processes' first devices, `shard._dev_swap`); the model folds its
   outputs on GPU 0 and moves only the OWNED block to the host, channel by channel.
3. **The GPU-resident driver with several processes**: `LA_DRIVER_DEV=gpu` is no longer restricted to one process -- `DistFFT(keep_gpu=True)` keeps
   its input / output on each rank's GPU 0, and `LH_OUT_GPU` (set by it) now applies with sharded frames of any size (outputs folded and handed
   over on the device, the cotangent's windows cut on GPU 0, the IC adjoint's noise gradient left there). OPT-IN until measured.
4. `lightcone_map_sharded.py` logs `[map-time] it N: forwards / gradients / driver` per iteration (+ the model's sections with `LH_PROF=1`).

**Multi-process gates (2026-11-19, debug jobs).** `slurm/gate_multiproc_primitives.sbatch` (`tests/diffpm/multiproc_primitives_check.py` +
`coarse_dist_check.py`, 2 nodes, as 2 processes x 4 GPUs and as 8 processes x 1 GPU): device halo pre / post of the slab and block frames vs the host
versions EXACT (0.0), DistFFT on the device vs the host 0.0, the coarse split vs the single-device operators <= 3e-13 (float64), every rank, both
layouts (job 61571560). `slurm/gate_multinode_prod.sbatch` (2 x 2 x 2 of C = 128 + B 16, HEFT, today's defaults, assembled fields vs a ONE-process
reference, rel rms g / m / ge; floor 6.6e-6 / -- / 4.3e-4): 4 x 1 GPU old paths 1.1e-5 / 8.1e-6 / 4.4e-4; 2 x 1 GPU slab new paths 1.8e-5 / 1.4e-5 /
7.3e-4; **2 nodes x 4 GPUs slab (the production MAP layout), new paths, 1.8e-5 / 1.4e-5 / 6.8e-4** (job 61569177).
**Two failures on the way, both of the coarse split's first form** (one compiled pmap over every device of the job with a psum inside): a
segfault on the 4-node MAP when committed device arrays were handed to it (61564424), and host `std::bad_alloc` + segfaults with 8 one-GPU processes
even with host-staged inputs (61569177 / 61570782; 2 processes x 4 GPUs passed). **Rule: no compiled program here spans processes except the small
proven collectives** (`dist.allreduce`'s psum, the frames' ppermute, DistFFT's all_to_all), all fed host arrays. The split now runs a pmap over each
process's OWN devices (each device's share by its index in the job, passed as data), sums on the first local device, and crosses processes by
`dist.allreduce` (one coarse field per output).

**Measured: the 25-rank 5 x 5 x 1 Gpc/h layer** (`slurm/bench_layer_mnode.sbatch`, job 61569178, 7 nodes, one C = 512 + B 16 tile per GPU, HEFT, today's
defaults, same nodes, second pass, slowest rank; logs `hyppm_runs/bench_5gpc_mosaic/layer1118_{new,old}_61569178.log`):

| | forward | gradient | IC coarse (fwd / adjoint) | f.fold | compile pass (fwd / grad) |
|---|---|---|---|---|---|
| old paths (`LH_IC_GSPLIT=0 LH_FOLD_DEV=0`) | 31.9 s | 39.6 s | 15.7 / 25.1 s | 6.3 s | 126 / 173 s |
| new paths (defaults) | **20.8 s** | **21.4 s** | 2.9 / 5.8 s | 6.7 s | 195 / 258 s |

1.5x forward, 1.85x gradient per tile at 25 ranks (a tile alone: 4.9 / 8.1 s, section 10.3). What remains: `f.fold` ~6.5 s -- the device fold did
not shorten it, because the driver's fields are on the HOST here and the fold ends in a device-to-host copy of six ~1 GiB fields (5 HEFT channels +
matter); the GPU-resident driver (`LA_DRIVER_DEV=gpu`, item 3) is what removes that copy (4-node MAP comparison: queued, 61571800 / 61571801);
`b.split_pn` 3-4.5 s (the lean 3-call backward chosen by `plan_mem` for this layout, not part of this work); the coarse stages' remaining 2.9 / 5.8 s
(restriction / prolongation and the cross-process allreduce of the coarse fields, plus their share). The compile pass is ~70-85 s SLOWER with the
split (its per-device graph: the slab loop and pole slices), a one-off per process start.

**Trap found while setting them up:** a hard-linked copy of a run directory (`cp -al`) is NOT safe to resume -- the
driver writes `state/state_r*_p*.npy`, `anneal.json` and `pm_order.json` IN PLACE (np.save / open(..., "w")), which writes through the shared
inode into the original run. Copy those files (the setup caches `setup_r*.npz` are read-only on resume and may stay linked).

**Not changed by this, and still the limits:** the production MAP driver uses x-slabs (`SlabFrame` + the slab -> pencil `DistFFT`), so its rank
count is capped at the number of x-columns of tiles (4 GPUs per rank); the block frame (1 GPU per process, any grid) runs in the benchmark harness
(`bench_5gpc_mosaic.py`) but not in the driver (its FFTs would need a block -> pencil transpose). The coarse stage is still a GLOBAL computation,
now spread over the job: its total work grows with the volume (at the full 5^3 cube, 640^3: ~5x the layer's) and its memory is one coarse grid per
GPU. The per-tile form (section 11, item 2; rebuild plan step 6) remains the designed end state.

## 8. What is not built yet (in the plan's order)

1. Splitting `make_lc_chunk` into modules and moving the module-level constants into `build()` (plan 3.2). Functionally covered since
   2026-11-17 (section 9: Config passed down, other cosmologies, several Configs per process by scoped imports); this is code structure.
2. (done 2026-11-17, section 9.1: the 128 per Gpc/h BAO level.) Open at that tier: its cost, and gated buffer / ghost widths.
3. HEFT at 256 per Gpc/h: transfer-calibrated only (section 7.2: per-tier coefficients, FoG D0 ~10 / alpha ~2.2, not defaults; the
   Abacus calibration at that spacing is not run). S3: the ladder is spacing-general (7.2); at 256 per Gpc/h it resolves only
   M >= 4e14 hosts, so galaxy samples there need HEFT; marginal levels with unresolved variance not tried.
4. The 2x mesh runs at every tile size to C = 512 (section 7.3), at C = 512 only under the platform allocator and ~40% slower per
   volume than at C = 256 / 384; its accuracy gates at 256 per Gpc/h are not run.
5. Buffer / ghost at 256 per Gpc/h are gated (section 7.1: B = 8, G = 4); open: the ~1e-3 largest-scale power offset of the mosaic there.
   128 per Gpc/h: still a conversion, not gated.
6. `diffpm` installable; the snapshot (non-lightcone) mode behind the same front end.

## 14. Tree runtime, wavelet noise, graded lightcone: PLAN and gates (2026-11-20) -- NOT BUILT

User decisions (2026-11-20): parameters = **wavelet coefficients** ("if we can get them fast and light"); painting **per tile and absolutely
local** (no end fold); transport = **host-staged MPI**; first target = **graded full-sky lightcone, R = 5 Gpc/h**. Everything below is a plan;
"expected" values are targets with their basis named, not measurements. Arithmetic uses section 10.3's timings.

**Structure.** Dyadic physical lattices 1.953 / 3.906 / 7.8125 / 15.6 / 31.25 / 62.5 / 125 Mpc/h. Per tier (fine spacing dx): fine level
(per-tile cascade, as built) + band level at 4 dx computed PER TILE on a window with a 32-cell margin (`irlevel.fit_coarse_band`, IR3 / IR4:
k_s = 0.3 of the IR lattice's Nyquist, 5 poles per decade) + IR level at 16 dx by ONE FFT on one GPU (the sanctioned survey-scale FFT;
R = 5 + 3 Gpc/h margin: 512^3 at 31.25) + the BAO kernels on 7.8125 (compact, per tile). Up pass: each tile restricts its noise to the IR
lattice (32^3 numbers per C = 512 tile) -> root; down pass: root returns each tile's IR window. Adjoint = the same tree reversed. The global
coarse stage (`coarse_dist`, the global coarse array, `dist.allreduce` of fields) is retired.

**Parameters.** coif3 detail coefficients per level + the scaling coefficients at the IR lattice, addressed by global lattice coordinates;
an orthogonal rotation of today's fine noise (the low-pass half is `restriction.py`; the high-pass half is new). A tier = the deepest level
that has detail coefficients; the detail support of a fine region = the union of its tiles' IC windows.

**Graded R = 5 layout (first proposal).** 512 tier in the 2 Gpc/h cube around the observer (8 tiles C = 512), 256 tier out to the 4 Gpc/h
cube (7 tiles C = 512, 8 Gpc^3 each), 128 tier to R = 5 (~460 Gpc^3: ~80 tiles C = 256 or ~10 C = 512). Parameters ~1e9 per tier, ~3e9 total
(12 GB; uniform 512 tier: 720 tiles, 9.7e10, 387 GB). Cost by tile sum: ~104 + 83 + ~225 = **~410 GPU-s per forward + gradient** (uniform:
~2.6 GPU-h before the stop): ~26 s on 16 GPUs, ~13 s on 32 if the runtime overhead gate holds. Far field at the 256 tier instead: ~870 GPU-s.
**Far field DECIDED (user, 2026-11-20: "Far field tier is fine, use larger chunks at lower res beyond 2 Gpc/h to maximize GPU leverage. we may
return to this later"):** beyond the 4 Gpc/h cube the 128 tier on C = 512 tiles (4 Gpc/h, 64 Gpc^3 each, 8.6 / 13.3 s DM): ~10-12 tiles, so the
whole graded cone is ~25-27 C = 512-class tiles, one per GPU on 7 nodes. Known limit, accepted for now: the 128 tier at 1x is a k <= 0.05
forward (section 10.2).

**Environment (user, 2026-11-20): `hyperion`** (`/pscratch/sd/c/cjacobus/conda-envs/hyperion`, python 3.12) replaces KALEIDO's LagrangianCA for
this project: the same jax 0.9.0 / CUDA 12 / numpy / scipy pins (installed under LagrangianCA's versions as constraints), PyWavelets, camb
(so spectrum tables no longer need the JaxCosmo env), mpi4py 4.1.2 BUILT against cray-mpich 9.1.0 (`MPICC="cc -shared" pip install
--no-binary=mpi4py mpi4py`), matplotlib / cmocean / colorspacious, h5py / hdf5plugin / asdf / astropy / healpy / fitsio, pytest, ipykernel;
84 packages against 173. NOT in it: DISCO-DJ, torch, pmwd, JaxPM, blackjax, jaxopt, numba, pandas (legacy gates and code-comparison benches
that import those still run in LagrangianCA). Recipe: `environment/hyperion_requirements.txt` + `environment/hyperion_freeze.txt`.
mpi4py was also installed into LagrangianCA (the wheel built in hyperion: LagrangianCA's own setuptools cannot build).

**Order of work and gates** (every accuracy gate k-resolved over the whole volume, power aggregated per shell; absolute sigma_8 / skewness
checks at every start):

| step | gate | expected (basis) |
|---|---|---|
| 0. mpi4py on cray-mpich, side install | 2 nodes x 4 processes: ring exchange of a 64 MB pinned buffer, bit-exact | >= 5 GB/s effective (NIC 25 GB/s); no jax.distributed in the process |
| 1. IR level wired + band level per tile | IC vs FFT + CAMB, worst dP in band / 1 - r | <= 5e-4 / <= 4e-5 (IR3: 3.4e-4 delta, 4.6e-4 Psi; today 3.6e-4) |
| | Psi interior error vs wide-margin reference, 32-cell margin | <= 1e-3 (IR4: 6.3e-4 at 250 Mpc/h; 1.1e-4 at 500) |
| | G7 re-chunking invariance; IC adjoint dot test | exactly 0; <= 2e-5 (today 1e-5 .. 2e-5) |
| | band level per C = 512 tile (192^3 window), forward / adjoint | <= 0.6 / 1.2 s (today 2.9 / 5.8 s at 25 ranks; 0.2-0.25 s at 128^3) |
| | memory | no coarse array that grows with the volume; tile peak unchanged (54.7 GiB at 512 HEFT) |
| 2. wavelet parameters | float64: W W^T = I, fields vs the fine-noise path on rotated input | <= 1e-12; <= 1e-12 |
| | cost at C = 512, forward + adjoint; transient | <= 0.1 s (<= 1% of 13 s); <= 1 GiB, peak unchanged |
| 3. local painting (tile paints all its particles, keeps core cells) | vs the fold path, 2 x 2 x 2: galaxy / matter P, 1 - r, k <= 0.3 | <= 2e-4, <= 1e-5 at B = 16 / 8 / 8 cells (basis: the B = 16 gate); if it fails, the buffer that passes |
| | f.fold / f.unfold | 0 s (today 6.5 s per tile at 25 ranks) |
| 4. tile runtime on MPI (param halo + tree before, gradient fold + tree after, 26-neighbour long-range shell) | assembled fields vs ONE process | rel rms ~1e-5 (floor 6.6e-6), P <= 4e-7; gradient at the float32 floor (1e-4 .. 8e-4 lowest shell), float64 1e-7 |
| | per-tile time at 25+ ranks / alone | <= 1.15 (today 4.3 / 2.6 fwd / grad); comm <= 0.5 s per tile (~450 MB per pass) |
| | weak scaling 8 -> 64 GPUs | >= 85% |
| 5. mixed tiers | fine tile beside a coarse tile vs an all-fine reference, on the fine core, matter + galaxy | P <= 2e-4 (lowest shell <= 1e-3), 1 - r <= 1e-5 at k <= 0.3 (basis: 1e-4 mosaic class, 16-cell ghost) |
| | end-to-end gradient across the interface, float64 | 1e-8 .. 1e-5 (today 8e-9 .. 1e-5) |
| 6. graded R = 5 forward + gradient | sigma_8 per tier at startup; evolved skewness floor | within 0.1% of the band-limited value; passes `calibration` floors |
| | wall time, 16 / 32 GPUs; host memory per rank | <= 30 / 16 s; <= 60 GB |
| 7. wavelet-space inference layer (per-level, per-region Fisher mass; pCN per coefficient; level-wise opening) | an existing runbook MAP rerun | realisation kurtosis within +-0.02, A outside ~1, A 0.8-1.0 and r rising inside; no driver FFT |

Per-tile step counts and the chunk-wise stop are per tier (44% of the steps on average at R = 5). Candidate form of the long-range message
for mixed step counts, to gate in step 4: coarse psi_1 / psi_2 on the shell (epoch-independent), deposited by the receiver.

### 14.1 Results as the steps are built (2026-11-20 onwards)

**Step 0 -- host-staged MPI (job 61711386, `slurm/gate_mpi_ring.sbatch`, `tests/diffpm/mpi_ring_check.py`, hyperion, 8 one-GPU processes on
2 nodes, no jax.distributed; records `results/gate_mpi_ring_n8_{64,512}mb.json`).** Each rank builds a buffer on its GPU, stages it to the
host, exchanges with both ring neighbours, uploads and compares on the device: **bit-exact**. Rate of the whole path (device -> host -> wire ->
host -> device), slowest rank: 3.4 GB/s at 64 MB, 4.2 GB/s at 512 MB; the wire alone 6.8 / 8.4 GB/s. **Below the 5 GB/s target** (pageable
numpy staging buffers; pinned buffers not tried yet). Consequence at the planned ~450 MB per tile per pass: ~0.11-0.13 s, inside the
0.5 s per tile budget of step 4, so the transport stands; pinning is an optimisation for later.

**Step 2 (first half) -- the wavelet transform, `hyppm/ic/wavelet.py`, gate `tests/diffpm/wavelet_check.py` (float64, CPU, a non-cubic
64 x 80 x 48 box, 2 levels; `results/gate_wavelet.json`).** Both sub-bands of an axis from ONE strided two-channel convolution, the inverse
one convolution of the zero-stuffed pair (the exact transpose). Scaling coefficients vs `restriction.restrict` 6e-16; synthesize(analyze)
6.5e-16; analyze(synthesize) 7e-16; dot test 1.8e-14; norm 8e-15; a field with its finest details dropped keeps every coarser coefficient
(9e-16) and has zero finest details (1.4e-15); sub-band variances of unit noise 0.99-1.01. Periodic form only so far; cost on the GPU and
the tile-window (valid) form are still to do.

**Step 2, cost on the GPU (A100, float32, 512 x 528 x 496, 2 levels; `results/gate_wavelet_gpu_f32_n512.json`):** first form (synthesis as
one convolution of the zero-stuffed array) analyze 0.045 s, synthesize 0.108 s: over the 0.1 s target. **Polyphase synthesis** (even and odd
outputs as one (2, 2, 9)-kernel convolution of the sub-band pair, interleaved; no stuffing): **analyze 0.020 s, synthesize 0.028 s**, 0.047 s
together -- target met; identities unchanged (float64 <= 1.8e-14, float32 <= 1.1e-6). Scaled by cells to a C = 512 tile's 706^3 window:
~0.13 s forward + adjoint (~1% of 13 s). Not measured yet: the transient memory inside the tile program.

**Step 1a -- the IR level in the production chunked IC, OPT-IN `HYPPM_IC_IR=1`** (pinned per run as `ic_ir`; fit-cache tag `..._ir`).
`fits_build.build(ir=True)`: the coarse level refitted to the band T (1 - S) - R with `irlevel.fit_coarse_band` (k_s = 0.03 x (1.953 / dx),
5 poles per decade -> 13 poles screened 5 .. 100 Mpc/h instead of 20 reaching the survey scale), and `F["ir"]` = the recipe + radial target
tables (`irlevel.tabulate`; the engine needs no spectrum object). With three levels the IR level carries the BROADBAND's long band (the BAO
kernels are compact and unchanged). `fftfree_ic_chunked.make`: `irlevel.make_on_coarse` (restrict the coarse noise two more coif3 levels,
ONE rfft with the tabulated symbols on the box's own shape, prolong) is added to (cd, cp) at every site that builds them (the single-device
operator, the per-group pole split, the job-wide split), its transpose as the VJP at zero. Still on the GLOBAL periodic coarse grid: this
step changes the operator, not yet where it runs (the per-tile band level with a 32-cell margin and the root FFT with a margin are step 1b,
with the tile runtime). psi_2's coarse Poisson level (c2) is NOT split yet.
Fit errors at dx = 1.953 (dir-avg / all directions): delta 3.5e-4 / 3.5e-4, phi 5.9e-4 / 2.4e-3 (IR3's symbol error: 4.4e-4).

| gate (`investigations/gate_ic_ir.py`: delta_L AND psi_1 assembled from the chunk cores vs the FFT reference; 512^3, 8 tiles C = 256 + B 16 + G 16, CAMB, three levels, GPU float32) | IR off | IR on | expected |
|---|---|---|---|
| delta_L worst dP in band / 1 - r | 3.61e-4 / 3.1e-7 | 3.65e-4 / 6.1e-7 | <= 5e-4 / <= 4e-5 |
| psi_1 worst dP in band / 1 - r | 2.94e-4 (k = 0.037) / 5.6e-5 | **5.56e-4 (k = 0.011) / 5.9e-5** | <= 5e-4 (IR3: 4.6e-4) / <= 4e-5 |
| psi_1 1 - r at k = 0.14-0.26 | 4e-7 .. 6e-7 | 6e-6 .. 3e-5 | -- |
| absolute: abs(psi) rms vs reference (Mpc/h) | 10.0925 / 10.1033 | 10.0933 / 10.1033 | -- |
| IC adjoint (`gate_ic_adjoint.py`, C = 64, CPU): linear dot test / psi_2 central difference | (suite: passes) | 6.5e-6 / 1.4e-5 | <= 2e-5 |

Reading: passes G6's criterion (1e-3, 1e-4) with the IR level; against my tighter expected values psi's lowest shells are 10% over
(5.6e-4, on shells of 6-20 modes) and psi's 1 - r was already 5.6e-5 WITHOUT the IR level (k = 0.61, the fine level: my 4e-5 was IR3's
number for a different fine fit). New with the IR level: psi's 1 - r at k = 0.14-0.26 rises to ~1e-5 -- consistent with images of the IR
lattice's modes left by the coif3 prolongation (not isolated; inside the criterion). Records `results/gate_ic_ir_n512_c256_ir{0,1}.json`.

**Step 2, the tile-window form (`wavelet.synthesize_window` / `window_boxes` / `idwt3_window`; same gate file):** coefficient windows cut on
the boxes `window_boxes(lo, n, levels)` names (global lattice indices per level; the caller wraps or reads neighbours) -> the fine noise on
any box [lo, lo + n), by valid convolutions only. Against the periodic synthesis on a box crossing the boundary with odd starts and sizes:
7e-16. Reach per level: a fine sample 2 t + p reads coarse samples t - 5 .. t + 3, i.e. a coefficient halo of 5 (low) / 3 (high) cells of
each level -- for a tile's 706-cell IC window, 5 + 8 cells at levels 1 / 2. Its adjoint (window cotangent -> coefficient-window cotangents,
folded into the owners) is the VJP of the same function; not yet wired into the IC stage (that is step 4's parameter layout).

**Step 4a -- the MPI transport under the EXISTING frames and collectives, OPT-IN `LH_TRANSPORT=mpi`** (with `LH_DIST=1`; `hyppm/lightcone/dist.py`
`init` / `allreduce` / `swap`, `shard.SlabFrame` / `BlockFrame` `_swap` and `_dev_swap`, `coarse_dist` taking its process count and index from
`dist`). The processes are MPI ranks; JAX sees only its own GPU(s) (`srun --gpus-per-task=1 --gpu-bind=per_task:1`), there is no
`jax.distributed`, no NCCL and no compiled program across processes. Every cross-process operation is a host buffer: `Allreduce`, two
`Sendrecv` per halo swap. The driver's `DistFFT` is NOT ported (asserts; step 7 replaces it), so this covers the forward / gradient model.
Job 61712641 (`slurm/gate_mpi_transport.sbatch`, hyperion, 8 one-GPU ranks on 2 nodes):

| gate | result | expected |
|---|---|---|
| frames (`tests/diffpm/mpi_frames_check.py`): `pre` / `pre_dev` vs the known periodic global field, slab and block (4, 1, 2) | 0.0 / 0.0 (exact) | exact |
| `post` / `post_dev`: adjoint identity summed over ranks | 2.6e-7 (slab), 3.7e-8 (block) | <= 1e-6 (float32) |
| `allreduce` vs the closed form | 0.0 | exact |
| job-wide coarse split (`coarse_dist_check.py`, float64), forward / adjoint | coarse1 6.5e-15 / 7.1e-15, c2 2.5e-13 / 7.3e-14, BAO 6e-16 | <= 1e-11 |
| full model, 2 x 2 x 2 of C = 128 + B 16, HEFT, block frame, 8 MPI ranks vs ONE process: rel rms g / m / gradient | **1.83e-5 / 1.45e-5 / 6.3e-4** | ~1e-5 / ~1e-5 / float32 gradient floor (4.3e-4 .. 8e-4) |
| the same layout on the JAX transport, same job | 1.84e-5 / 1.47e-5 / 7.4e-4 | -- |

So the existing multi-process model runs on MPI with the same values as on jax.distributed. Not measured here: warm timings (one pass, compile
included: forward 63 vs 105 s, gradient 164 vs 163 s for MPI vs JAX -- NOT a warm comparison). The JAX-transport runs end with gRPC
coordination-service errors at shutdown; the MPI runs end cleanly.

**Environment check on the GPU (job 61712587, `lightcone_hmc_mosaic.py check 128 16`, HEFT, one A100):** hyperion and LagrangianCA give the same
model -- galaxy std 2.1339 both, adjoint directional derivative 5.6127e3 vs 5.6110e3 (3e-4: the float32 gradient floor), the same
finite-difference convergence (rel 2.3e-1 / 6.2e-2 / 1.1e-2 at h = 0.03 / 0.01 / 0.003 in both).

**Step 3 -- local painting, OPT-IN `LH_PAINT_LOCAL=1`** (`lightcone_hmc_mosaic.paint_own`: the painting weight is 1 for every particle of the
window, the painted window and the cotangent are multiplied by the core-cell mask; the fold then adds zeros). **First gate round (job 61712587,
lightcone geometry, 2 x 2 x 2 of C = 128, HEFT at the default coefficients (1, 0, 0, 0, 0) = redshift-space matter + potential FoG) and what it
was actually measuring:**

| vs core-owned painting + fold | 512, B = 16 | 512, B = 24 | 256, B = 8 |
|---|---|---|---|
| matter: max abs(P ratio - 1) / max 1 - r | 3.5e-4 / 3.5e-6 | 2.8e-4 / 3.1e-6 | 6.9e-3 / 6.2e-5 |
| "galaxies": max abs(P ratio - 1) / max 1 - r | 1.45e-1 / 3.5e-2 | 1.44e-1 / 3.5e-2 | 2.8e-2 / 2.8e-2 |
| forward / gradient time, fold -> local (s) | 1.53 -> 1.52 / 2.55 -> 2.57 | 1.88 -> 1.85 / 3.26 -> 3.25 | 1.27 -> 1.22 / 1.91 -> 1.90 |

The 14% galaxy difference is NOT local painting: it is the same at B = 16 and B = 24 to three digits, so it is not a travel distance. Found by
measurement, after two wrong guesses (CPU, C = 32, B = 16; scripts in the session scratchpad, arrays `speed_gate/pl_cpu_c32_*`):
(1) the FoG width from the tile's truncated band potential -- refuted: the difference is unchanged with `LH_FOG_ALPHA=0` (0.43 vs 0.44 at
the seam cell); (2) the HEFT weights of buffer particles -- refuted: adjacent tiles agree on delta_L, psi_1 and all five operators in their
overlap, and the default coefficients use only O_1; the per-particle crossing position / momentum of the same particle in two tiles agree to
1.5e-3 Mpc/h / 1e-3 next to the core (0.14 Mpc/h / 16% only at the window's outer edge). (3) **The cause: this gate's geometry.** The observer
sits INSIDE a periodic box; a buffer particle across a periodic WRAP seam sees the observer from the other image, so its line of sight (and
its redshift-space shift) is flipped relative to the same particle in its owner tile. Split by seam type (cells >= 12 from the other axes'
seams): at the seam between tiles on the observer's side the difference is 9e-4 .. 2.7e-3 of the field rms in the seam cells and 0 five cells
in; at the wrap seam it is 0.3 .. 1.7. Core-owned painting never uses a buffer particle's line of sight, so the fold path is blind to it. A
real lightcone has no wrap seams. **Rule: do not gate anything that uses buffer particles' lines of sight on the periodic lightcone
"plane" with an interior observer; use `SNAPSHOT=1` (flat sky; `gate_lc_speed_equivalence.py` takes it since 2026-11-20) or a non-periodic
geometry.** Second round in snapshot mode: job 61715421 (below when it lands).

**Step 3, second round: snapshot mode (flat sky, parallel line of sight; job 61715421, 2 x 2 x 2 of C = 128, HEFT + potential FoG, one A100
per arm; `results/gate_lc_speed_equivalence_paintlocal_snap_*.json`).** Local painting vs core-owned painting + fold, per shell, k <= 0.3
unless stated (P ratio - 1 / 1 - r; "lowest" = the 0.006-0.025 shell):

| | 512, B = 16 | 512, B = 24 | 512, B = 16, biased (c = 1, 1, 0.2, -0.1, 0) | 256, B = 8 | expected |
|---|---|---|---|---|---|
| matter | <= 7.8e-5 / <= 3e-7 | 4.8e-4 lowest, <= 3e-5 above / <= 2e-7 | <= 7.8e-5 / <= 3e-7 | **6.0e-3 lowest, 7e-4 .. 1.8e-3 above** / <= 2e-5 | <= 2e-4 / <= 1e-5 |
| galaxies | 4.8e-4 lowest, <= 1.2e-4 above / <= 2e-6 | <= 1.6e-4 / <= 2e-6 | 3.7e-4 lowest, <= 1e-4 above / <= 5e-6 | **6.2e-3 lowest, 1e-3 .. 2.4e-3 above** / <= 3e-5 | <= 2e-4 / <= 1e-5 |
| galaxies, k = 0.3-0.6, 1 - r | 5e-6 .. 1e-5 | 5e-6 .. 1e-5 | 1e-5 .. 3e-5 | 3e-5 .. 7e-5 | -- |
| noise gradient (a different model's gradient, not an error measure) | 3.5e-3 / 3e-4 .. 9e-4 | 3.7e-3 / 3e-4 .. 9e-4 | 9.4e-3 lowest / 4e-4 .. 1e-3 | 2.1e-3 / 2e-4 .. 4e-4 | -- |
| forward / gradient, fold -> local (s) | 1.43 -> 1.42 / 2.47 -> 2.47 | 1.75 -> 1.74 / 3.13 -> 3.12 | 1.51 -> 1.47 / 2.46 -> 2.45 | 1.12 -> 1.14 / 1.84 -> 1.85 | unchanged until the fold is dropped |

Reading. **512 tier: local painting passes at B = 16** (phases to 2e-6; power to ~1e-4 except the lowest shell of this 500 Mpc/h box, 4.8e-4
on a handful of modes -- B = 24 does not improve the matter there, so it is not a buffer-width effect). **256 tier at B = 8 cells FAILS the
power target**: a ~1e-3 offset at every k, 6e-3 in the lowest shell, in MATTER as much as in galaxies (so it is the buffer particles'
trajectories, not the redshift-space step), with phases still good (2e-5). This is the same size as the known 256-tier mosaic offset at an
8-cell ghost (section 7.1b: 7e-4). Not run yet: the 256 tier at B = 12 / 16, and the end-to-end gradient check of the local-painting model
itself (float64 finite differences; running). No default changed.

**Step 3, third round: the 256 tier's widths (job 61716058, snapshot mode, same gate; k <= 0.3, P ratio - 1 / 1 - r, "lowest" = 0.006-0.025).**

| buffer / ghost (cells; 3.906 Mpc/h each) | matter | galaxies |
|---|---|---|
| 8 / 8 (the tier default) | 6.0e-3 lowest, 7e-4 .. 1.8e-3 above / <= 2e-5 | 6.2e-3 lowest, 1e-3 .. 2.4e-3 / <= 3e-5 |
| 12 / 8 | 9.4e-4 lowest, ~2e-4 above / <= 1e-6 | 6.4e-4 lowest, 2-3e-4 / <= 8e-6 |
| 16 / 8 | 1.7e-4 lowest, <= 3e-5 above / <= 1e-7 | 6.0e-4 lowest, <= 3e-5 / <= 7e-6 |
| **8 / 16** | 2.9e-4 lowest, <= 3.3e-5 above / <= 1e-7 | **<= 3.5e-5 at every shell** / <= 7e-6 |
| 16 / 16 | <= 4.8e-5 / <= 1e-7 | 2.4e-4 lowest, <= 8e-5 / <= 7e-6 |

Reading: at the 256 tier local painting needs buffer + ghost >= 24 cells (94 Mpc/h), and the GHOST is the cheaper place to put them: 8 / 16
is as clean as 16 / 8 and 16 / 16 (ghost particles are 2LPT trajectories, not evolved). The failure at 8 / 8 is the thin ghost's error on
the buffer particles (the mosaic's own 7e-4 offset at an 8-cell ghost, section 7.1b), which core-owned painting hides by never painting
them. **For local painting at the 256 tier: ghost 16 cells with the 8-cell buffer** (the 512 tier's 16 / 16 passes as is). Lowest-shell
values scatter between 3e-5 and 6e-4 across these rows on a handful of modes; not resolved by this box size. No default changed.

**Step 3, the local-painting model's own gradient (`gate_grad_f64_cpu.py paintlocal_n512_c32_heft`, float64, CPU, HEFT + potential FoG,
`LH_PAINT_LOCAL=1`):** adjoint vs finite differences 9.7e-9 (white direction), 3.3e-7 (smooth direction): PASS (bound 1e-5; the fold path
reads 8e-9 .. 3e-6). **And the fold itself is gone under local painting (2026-11-20 late):** in a sharded frame the extended output arrays
are zero outside the owned block and the cotangent's halo is never read, so `fold` is a CROP and `unfold` a zero PAD
(`lightcone_hmc_mosaic._crop_local` / `_pad_local`): no halo exchange for the outputs or the cotangent, nothing crosses processes there.
Gate: job 61722394 (8 MPI ranks vs one process, same model). What still crosses processes per forward + gradient: the noise halo
(pre / post of eps), the IC's coarse noise / coarse fields and the long-range source (`dist.allreduce`), scalars.

**Step 2, the parameter layer on sharded frames: `hyppm/ic/wavelet_params.py` (`WaveletParams(frame, levels)`).** The engine keeps taking
the rank's owned noise block; each rank owns the scaling coefficients at level L and the 7 detail sub-bands per level for its block, and
`to_eps` / `to_coef_grad` are the window synthesis on coefficient blocks extended by a 12-cell halo per level (frames of the fine frame's
own class on each level's lattice, so the exchange uses the run's transport) and its exact transpose (VJP, folded onto the owners). A
level passed as None = a region one tier coarser. Gate `tests/diffpm/wavelet_params_check.py` (float64; coefficients a function of the
global lattice index; one process, slab and block frames): vs the periodic global synthesis 0.0, adjoint identity 6e-16 / 7e-16, a dropped
level 0.0. 8 MPI ranks: job 61722561.

### 14.2 Harness structure for the graded lightcone: NESTED tier boxes (proposal, 2026-11-20 late; not built, user to confirm)

Reading the engine for step 1b showed what a "hollow shell" layout would cost: the mosaic, its IC frame and the lptbc long range are wired
for ONE spacing on a PERIODIC frame, and every consumer of the coarse IC fields reads windows of frame-wide arrays (cp, c2, the long-range
source). A tier that is a hollow non-periodic shell needs all of that rebuilt. The alternative uses the engine as it is:

* **Each tier is its own periodic-frame mosaic on a box that CONTAINS the finer tiers' boxes** (as zoom simulations nest): 128 tier on the
  outer box (12 Gpc/h, 27 tiles of C = 512), 256 tier on the 4 Gpc/h cube (8 tiles), 512 tier on the 2 Gpc/h cube (8 tiles); **one tier per
  process** (one Config per process; the tiers' ranks talk by MPI). A coarser tier's cells inside a finer tier's science region are not used
  by the likelihood. Cost by tile sum ~104 + 95 + 591 = ~790 GPU-s per forward + gradient (43 tiles), against ~410 for hollow shells: 1.9x,
  bought for no non-periodic IC / long-range machinery. (Outer tiles that the cone never reaches can be made inactive.)
* **One noise field:** a finer tier's parameters are the DETAIL coefficients of its box; its scaling coefficients are the coarser tier's
  noise there (`WaveletParams` with the coarser tier's block as `c`). The adjoint hands the scaling-coefficient gradient back to the
  coarser tier. So every tier evolves the same phases, and the prior stays unit Gaussian per coefficient.
* **One IR field (the tree's root):** an inner box is periodic only as bookkeeping. What makes its interior right is that the LONG band
  (T S, k < k_s) does not come from its own box but from the OUTER box: the root computes, per tier, the IR fields on the outer box's
  31.25 / 62.5 Mpc/h lattices (384^3 / 192^3 FFTs) from the outer tier's coarse noise and sends each inner tile its window. The inner
  box's own periodicity then enters only through operators of bounded range (the band level, screened to 100 Mpc/h; the fine level;
  the long-range window), so an APRON of ~250-300 Mpc/h at the inner box's faces is discarded (IR4: 6.3e-4 in Psi at 250 Mpc/h) and the
  science region of a tier is its box minus the apron (512 tier: r < 0.7 Gpc/h of the 2 Gpc/h cube).
* **Engine change this needs (small):** the IR contribution as an INPUT field on the tier's coarse grid (with its cotangent returned),
  instead of an FFT of the tier's own coarse noise.
* **Gates this adds:** (a) inner tier in the outer IR field vs the same region of an all-fine big box (the step 5 gate, now well
  defined: one 2 Gpc/h 512-tier box inside a 4 Gpc/h 256-tier box vs ... a 4 Gpc/h box at the 512 tier is 64 tiles: affordable once);
  (b) the apron width (error vs distance to the inner box's face); (c) the cross-tier gradient (float64, small boxes on the CPU).

**Step 2, parameter layer, 8 MPI ranks (job 61722561, float64):** slab and block (4, 1, 2) frames -- `to_eps` vs the periodic global
synthesis 2e-16 / 0.0, adjoint identity summed over ranks 1.7e-16 / 1.8e-16, a dropped level 4e-16 / 0.0. PASS.

**14.2's engine change, built: external IR fields, OPT-IN `HYPPM_IC_IR_EXT=1`** (with `HYPPM_IC_IR=1`; 512 tier / two-level IC only so far).
`fftfree_ic_chunked.IR_EXT["fields"]` = (delta, phi) on the model's F = 4 coarse grid, set by the caller before a forward; they are added to
the band level's (cd, cp) outside the compiled operator at every site; the adjoint leaves their cotangent in `IR_EXT["ct"]` for the caller's
root transpose. Gates (CPU, float32): feeding the fields the internal path would compute reproduces its IC fields to 1.3e-8 (delta_L) /
8.9e-7 (psi_1) rel rms (`gate_ic_ir.py`, `GATE_SAVE`); the adjoint with the root's transpose applied to the returned cotangent closes the
dot test at 6.0e-6 (linear outputs) and psi_2's exact central difference at 1.4e-5 (`gate_ic_adjoint.py`; the internal path: 6.5e-6 / 1.4e-5).

**A bug in the fold removal, found by its own gate (job 61722394) and fixed:** the first `_crop_local` cropped whenever the frame was
sharded. With ONE process on a whole axis the extended array aliases onto itself (a window cell sits at (g - o + H) mod N) and core cells
land in halo slots; the crop dropped them -- the one-process reference read galaxy std 1.77 instead of 2.16 and the 8-rank run "differed"
from it by 0.76 rel rms. The crop / zero pad are now used only when n + H <= N along every extended axis (every multi-process layout);
otherwise the regular fold / unfold. Re-gated: job 61722946.

**Where the 25-rank tile's time goes (job 61722395, `slurm/bench_layer_tile.sbatch`, hyperion, 5 x 5 x 1 Gpc/h of C = 512 + B 16 tiles, HEFT,
one GPU per rank, warm pass, slowest rank / rank 12's sections):**

| arm | forward | gradient |
|---|---|---|
| jax (jax.distributed, device fold; 2026-11-19: 20.8 / 21.4) | 20.7 s | 21.0 s |
| **mpi** (`LH_TRANSPORT=mpi`) | **19.1 s** | **20.9 s** |

MPI under the same frames costs nothing (slightly less). Sections (MPI arm; the JAX arm within 10%): forward -- `f.fold` 5.0 s (the output
halo fold: gone under local painting), **`f.solve` 4.1 s** (NOT the local Dirichlet solves: the (N_P, whole coarse grid) long-range source
array, 1.7 GiB per rank, completed by a global allreduce), the tile itself `f.lc` 2.5 s, the IC's global coarse stage `ic.coarse1` + `2`
3.1 s, `f.unfold` 1.1 s (noise halo), `ic.pass1` 0.9 s; gradient -- `b.solve` 5.1 s (the same array's adjoint), `b.split_pn` 4.4 s (the
lean 3-call backward), `ica.coarse1_b` + `2_b` 5.9 s, `b.unfold` 1.5 s (cotangent halo: gone under local painting), `b.fold` 0.8 s. So of
~20 s per tile, 2.5 s forward is the N-body + painting; the removable communication is fold (5 s), the long-range source's global form
(4 s + 5 s) and the global coarse stage (3 s + 6 s).

**Long-range source on a coarse frame, OPT-IN `LH_LR_FRAME=1` (built 2026-11-21; "the open work is its FORM", section 11).** The 2LPT
long-range source is accumulated on the rank's block of the coarse grid extended by a halo (the fine frame's class on the coarse lattice;
halo = the largest overhang of the rank's deposit and source windows, 26 coarse cells at C = 512), then completed by `lr_sync`: fold the
halo onto its owners, subtract the box mean (N_P scalars through `dist.allreduce`), refill the halo. `lr_sync` is symmetric (pre o post), so
the backward applies the same function to the cotangent. The (N_P, whole coarse grid) array and its allreduce are gone, forward and
backward; nothing else changes (cp / c2 are still read from the IC's global coarse arrays). Gates: one process on the CPU vs the global
array (running), 8 MPI ranks vs one process and the 25-rank layer's timing (queued next).

**Step 1b's design number -- the band level per tile (job 61722507, `tests/diffpm/band_window_check.py`, the production operator with the
IR level on: 13 screened poles + compact kernel + BAO kernels, applied periodically on each tile's window = core + margin, vs once on the
whole 2 Gpc/h periodic coarse box; whole box, error rms over the TOTAL field's rms).**

| tile core (coarse cells) | margin 16 (125 Mpc/h) | margin 32 (250 Mpc/h) | margin 48 (375 Mpc/h) | expected at 32 |
|---|---|---|---|---|
| 128 (1 Gpc/h): delta / psi | 3.3e-4 / 6.4e-3 | 1.7e-5 / **3.0e-3** | 4.0e-6 / 1.2e-3 | psi <= 1e-3 (IR4: 6.3e-4) |
| 64 (0.5 Gpc/h): delta / psi | 4.7e-4 / 1.6e-2 | 2.3e-5 / 8.0e-3 | 6.2e-6 / 3.6e-3 | |
| time per window, float32 (C = 128 core: 160^3 / 192^3 / 224^3) | 0.40 s | 0.66 s | 1.26 s | <= 0.6 s forward |

float32 = float64 to the printed digits. **The density passes easily; the displacement MISSES the 1e-3 target by 3x at the planned
32-cell margin** (and the time is at the edge). Per shell the psi error sits at the LOWEST k of the box (k < 0.01: band-power ratio off by
2e-2 .. 2e-3; ~1e-4 at k = 0.02-0.1) -- the band T (1 - S) with a Gaussian S still holds ~(k / k_s)^2 of T at low k, and a window cannot
hold modes longer than itself. (The O(1) ratios at k >= 0.15 are relative to a band field that has almost no power there; the absolute
split by shell was not printed: added.) IR4's 6.3e-4 was measured against a reference with the same IR field over an interior, not the
whole box including its lowest shells. Next: a split with a higher-order zero at k = 0, 1 - S_2 = (1 - S)^2 (band leak ~ (k / k_s)^4),
`HYPPM_IC_IR=2`: refit, re-gate the IC (gate_ic_ir) and rerun this check.

**Fold removal, re-gated (job 61722946) -- forward right, and a SECOND bug found in the gradient, fixed:** 8 MPI ranks with local painting
vs the one-process local-painting reference: g 1.83e-5, m 1.45e-5 (and 1.88e-5 / 1.58e-5 with the IR level on) -- the forward passes.
The noise gradient differed by 0.18 rel rms: `fold` is also the function that folds the NOISE GRADIENT and the IC-field cotangents, whose
halos are not zero, and the crop had replaced it for every array. The crop now applies to the painted outputs only (`fold(a, painted=True)`).
Re-gated in job 61723371 (with the coarse-frame long-range source). Two bugs in one small change, both caught only because the gate
compared against a reference that takes the OTHER code path -- keep that property in every gate of this work.

**The order-2 split, `HYPPM_IC_IR=2` (fits tag `..._ir2`; `irlevel.split_S(order=2)`: IR share 1 - (1 - S)^2, band (1 - S)^2 T), job 61723251.**
Fit errors at dx = 1.953 (dir-avg / all directions): delta 3.0e-4 / 3.5e-4, phi 3.6e-4 / 3.4e-3 (Gaussian split: 3.5e-4 / 3.5e-4, 5.9e-4 / 2.4e-3); 13 poles.

| band level per tile, error rms / TOTAL rms (whole 2 Gpc/h box) | Gaussian split | **order-2 split** | target |
|---|---|---|---|
| 1 Gpc/h tiles, margin 32 cells (250 Mpc/h): delta / psi | 1.7e-5 / 3.0e-3 | **7.4e-6 / 1.7e-4** | psi <= 1e-3 |
| ... margin 16 / 48 cells: psi | 6.4e-3 / 1.2e-3 | 5.7e-3 / 5.2e-5 | |
| 0.5 Gpc/h tiles, margin 32 cells: delta / psi | 2.3e-5 / 8.0e-3 | 1.0e-5 / 4.5e-4 | |
| time per window, float32: 160^3 / 192^3 / 224^3 (96^3 / 128^3 / 160^3 for the small tiles) | 0.40 / 0.65 / 1.26 s | the same (0.08 / 0.21 / 0.39 s) | <= 0.6 s |

| production IC vs FFT (`gate_ic_ir.py`, 512^3, 8 tiles) | IR off | Gaussian split | order-2 split | criterion |
|---|---|---|---|---|
| delta_L worst dP / 1 - r | 3.61e-4 / 3.1e-7 | 3.65e-4 / 6.1e-7 | 3.63e-4 / 2.3e-6 | 1e-3 / 1e-4 |
| psi_1 worst dP / 1 - r | 2.94e-4 / 5.6e-5 | 5.56e-4 / 5.9e-5 | **4.42e-4 / 9.7e-5** | 1e-3 / 1e-4 |

Reading. (1) With the order-2 split the per-tile band level passes at the planned 32-cell margin with a factor 6 to spare (1.7e-4), and
at 0.5 Gpc/h tiles too (4.5e-4); a 16-cell margin does not pass with either split. (2) My first reading of WHERE the Gaussian split's
error sat was wrong: by absolute error power it is spread over k = 0.03-0.2 (12-20% per shell), only 1-3% in the lowest shells. The
mechanism consistent with both facts: each window gets the long-wave part of the band slightly differently, and the mismatch appears as
steps at the tile faces, i.e. at every k. (Interpretation; what is measured is that removing the low-k leak removes the error.)
(3) The price: the IR share now reaches higher k, and psi's 1 - r at k = 0.14-0.26 (the IR lattice's prolongation images) rises to
9.7e-5 -- INSIDE the 1e-4 criterion by 3%. Too close: next is k_s (0.025 instead of 0.03 pulls the IR share away from its Nyquist) or a
higher-order prolongation for the IR field; not done. (4) Time: 0.65 s per 192^3 window is at the 0.6 s target, but the tile's long-range
window also reads cp / c2 further out (~240^3 for C = 512): ~1.3 s forward expected, against 3.1 s for the global stage at 25 ranks.

**`LH_LR_FRAME=1`, first gate (CPU, one process, block frame, 2 x 2 x 2 of C = 64 + B 16, DM only, float32; `results/gate_block_frame_lrf_cpu_1_vs_lrf_cpu_0.json`):**
the coarse-frame source (block 32^3 + halo 24 -- the self-aliasing one-process case) vs the global array: fields 8.1e-6 rel rms, noise
gradient 1.3e-4 (this harness's run-to-run floor: 6.6e-6 / 4.3e-4). PASS. 8 MPI ranks and the 25-rank timing: jobs 61723371 / 61723372.

**k_s for the order-2 split:** the band fit degrades as k_s falls (phi dir-avg 3.6e-4 at 0.03, 5.8e-4 at 0.025, 1.2e-3 at 0.02 with 13 / 14 / 15
poles): 0.02 is out; 0.025 is being gated (job 61723481) against 0.03's marginal psi 1 - r.

**`LH_LR_FRAME=1` and the fold fix on 8 MPI ranks (job 61723371, 2 x 2 x 2 of C = 128 + B 16, HEFT, block frame, vs a ONE-process reference
on the other code path; rel rms g / m / noise gradient; floor 6.6e-6 / -- / 4.3e-4):**

| 8 MPI ranks | vs one process | result |
|---|---|---|
| coarse-frame long-range source (block 32^3 + halo 24 of the 64^3 coarse grid) | defaults (global array + allreduce) | 1.84e-5 / 1.46e-5 / 6.25e-4 |
| + local painting (fold = crop for painted outputs only) | local painting, regular fold | 1.83e-5 / 1.46e-5 / 6.83e-4 |

Both at the level of the plain multi-process gate (1.83e-5 / 1.45e-5 / 6.3e-4). So on MPI ranks the model now runs with NO output halo
exchange and NO global long-range array; what still crosses processes: the noise halo (pre / post), the IC's coarse noise and coarse
fields (`glo`, `cd`, `cp`, `g2`, `c2` and their cotangents through the job-wide split + allreduce), N_P + a few scalars.

**Order-2 split at k_s = 0.025 (`HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025`, fits tag `..._ir2_ks0250`, 14 poles screened 5 .. 120 Mpc/h; job 61723481).**

| | k_s = 0.03 | **k_s = 0.025** |
|---|---|---|
| IC vs FFT, delta_L: worst dP / 1 - r | 3.63e-4 (k = 0.40) / 2.3e-6 | 6.33e-4 (the LOWEST shell, k = 0.008; 3-4e-4 to k = 0.025, <= 9e-5 above) / 4.7e-7 |
| IC vs FFT, psi_1: worst dP / 1 - r | 4.42e-4 / 9.7e-5 (k = 0.17) | **1.94e-4 / 5.8e-5** (k = 0.61: the fine level's floor, as with no IR level; 2e-5 at k = 0.17) |
| band level per tile, margin 32 cells, psi error / total: 1 Gpc/h / 0.5 Gpc/h tiles | 1.7e-4 / 4.5e-4 | 2.9e-4 / 6.2e-4 |
| ... margin 48 cells | 5.2e-5 / 2.0e-4 | 7.1e-5 / 2.4e-4 |

k_s = 0.025 removes the IR lattice's prolongation images from psi (1 - r back at the no-IR floor) and halves psi's power error, at the price
of delta_L's lowest shells (6e-4 on shells of 6-20 modes; inside the 1e-3 criterion, above my 5e-4 expectation) and a slightly longer band
(per-tile error 2.9e-4 instead of 1.7e-4; still 3x inside the target). **Candidate for the per-tile stage: order 2, k_s = 0.025, margin 32
coarse cells.** Not a default.

**The 25-rank layer with the new paths (job 61723372, same benchmark as 61722395, warm pass, slowest rank):**

| arm | forward | gradient | what changed in rank 12's sections |
|---|---|---|---|
| jax (the 2026-11-19 defaults) | 20.7 s | 21.0 s | -- |
| mpi | 19.1 s | 20.9 s | -- |
| mpi + `LH_PAINT_LOCAL=1` | 15.7 s | 19.8 s | `f.fold` 5.0 -> 2.2 s (what is left is the device-to-host copy of the six output fields), `b.unfold` 1.5 -> 0.6 s |
| **mpi + `LH_PAINT_LOCAL=1` + `LH_LR_FRAME=1`** | **12.0 s** | **15.5 s** | `f.solve` 3.6 -> 0.2 s, `b.solve` 5.1 -> 1.2 s (the rest: the allreduce of the cp / c2 boundary cotangents) |

1.7x / 1.35x against the defaults; a tile alone is 4.9 / 8.1 s. What remains per tile at 25 ranks (forward / gradient): the IC's global
coarse stage 3.0 / 5.8 s; the lean 3-call backward `b.split_pn` 4.4 s (chosen by `plan_mem`; not re-examined now that 1.7 GiB of device
memory per rank is free); the output copy to the host `f.fold` 2.2 s (the GPU-resident driver removes it); the noise halo `f.unfold` 1.0 s
/ `b.fold` 0.9 s; `b.solve` 1.2 s; and the tile's own work (`f.lc` 2.5 s, IC windows + pass 2 ~2 s, backward ~2 s).

**Step 1b is NOT needed for the R = 5 target under 14.2's nesting, and its cost is now known.** The per-rank form of the coarse stage (each
rank's coarse block + read halo ~28 + margin 32 as one periodic window, noise halo by exchange, output private, cotangent folded) costs
the operator on a ~250^3 window per C = 512 tile, ~7x the work of that tile's share of the global operator (~2-4 s forward by the measured
window times) -- about what the global split costs today at 25 ranks. It wins only where the global coarse grid is large (one uniform
32 Gpc/h box: 1024^3 coarse). With nested tier boxes every tier's own coarse grid is <= 384^3 on <= 27 ranks, where the existing job-wide
split is affordable. So 1b is deferred to the large-cube target; its design numbers (order-2 split, k_s 0.025, margin 32) stand.

**14.2's first gate -- a nested box at the IC level (job 61724016, `investigations/gate_nested_ic.py`, 512 tier, order-2 split, k_s 0.025):**
a 0.5 Gpc/h inner box (256^3, its noise = the outer noise on its region, periodic only as bookkeeping) inside a 1 Gpc/h outer periodic box
(512^3), which is also the exact reference. Error rms / TOTAL rms by distance to the inner box's nearest face:

| distance to the face (Mpc/h) | 0-16 | 31-62 | 94-125 | 156-188 | 188-219 | 219-250 |
|---|---|---|---|---|---|---|
| OUTER IR fields (`HYPPM_IC_IR_EXT=1`): delta / psi | 2.3e-1 / 4.8 | 1.7e-2 / 1.3e-1 | 3.1e-3 / 2.3e-2 | 2.4e-3 / 9.4e-3 | 2.2e-3 / 4.5e-3 | 1.9e-3 / 2.2e-3 |
| the inner box's OWN IR level: delta / psi | 2.3e-1 / 8.4e-1 | 7.9e-3 / 4.8e-1 | 2.0e-3 / 2.5e-1 | 1.1e-3 / 1.4e-1 | 1.1e-3 / 1.1e-1 | 1.1e-3 / 9.4e-2 |

Reading. (1) The outer IR field is what makes nesting possible at all: without it the displacement is wrong by 10-25% of its rms
everywhere in the box (affine-removed 6.7e-2); with it psi's error falls by ~2x per 31 Mpc/h and is 2.2e-3 at the centre, 250 Mpc/h in --
not yet at 1e-3 inside this small box, so the apron is at least ~300 Mpc/h (a 1-in-2 Gpc/h pair is queued to follow it to 500 Mpc/h).
(2) delta's error stops falling at ~2e-3: a plateau, i.e. not an edge effect. Cause (read, then fixed; to be confirmed by the rerun): the
IC stage removes the BOX MEAN of delta_L and psi_1, which for a nested box is physical (the outer box's long modes over it). Under external
IR fields the means are no longer removed (`_NOMEAN`). Rerun: job 61724163.

**14.2's nesting gate at the IC level, second round (job 61724163; no box-mean removal under external IR fields; `results/gate_nested_ic_*.json`).**
Error rms / TOTAL rms by distance to the inner box's nearest face, inner box with the OUTER box's IR fields:

| distance (Mpc/h) | 31-62 | 94-125 | 156-188 | 219-250 | 250-281 | 281-312 | 312-375 | 438-500 |
|---|---|---|---|---|---|---|---|---|
| **1 Gpc/h in 2 Gpc/h**: delta | 1.6e-2 | 2.8e-3 | 6.3e-4 | 1.6e-4 | 6.1e-5 | 2.1e-5 | 6.1e-6 | 1.1e-6 |
| ... psi | 1.3e-1 | 1.9e-2 | 6.5e-3 | **9.7e-4** | 3.1e-4 | **1.3e-4** | 8.5e-5 | 2.3e-5 |
| 0.5 Gpc/h in 1 Gpc/h: delta / psi | 1.7e-2 / 1.3e-1 | 2.9e-3 / 2.3e-2 | 1.3e-3 / 9.4e-3 | 6.1e-4 / 2.2e-3 | | | | |
| 1 in 2 with the inner box's OWN IR level: psi | 4.2e-1 | 2.5e-1 | 1.7e-1 | 1.3e-1 | 1.2e-1 | 1.1e-1 | 1.0e-1 | 9.6e-2 |

**The IC nests.** With the outer IR field the inner box reproduces the outer box's linear fields to 1e-3 in psi beyond 250 Mpc/h from its
faces and to ~1e-4 beyond 300 Mpc/h (inner half of the 1 Gpc/h box: delta 3.7e-5, psi 2.0e-4, and nothing left in the bulk or affine
parts: bulk shift 2e-4 Mpc/h); with its own IR level it is wrong by 10% at any depth. The mean fix is confirmed (delta's plateau is gone).
**Apron: 250 Mpc/h for 1e-3, 300 Mpc/h for ~1e-4** -- 128 / 154 cells at the 512 tier. Adjoint with the means kept: dot test 1.7e-5, psi_2
1.4e-5.

**The 25-rank layer, two more arms (job 61724037):** fused backward forced (`LH_BWD_SPLIT=0 LH_LCCACHE_PARK=0`): 11.7 / 14.9 s (fits; a
small gain over 12.0 / 15.5 -- the lean backward was not the 4.4 s it looked like in the section list); with `HYPPM_IC_IR=1`: 12.0 / 15.6 s
(the 13-pole band operator does not shorten the global coarse stage: its cost there is communication, not solves).

**Nesting through the full forward (job 61724177), first run: the external-IR arm CRASHED on the GPU** (`CUDA_ERROR_ILLEGAL_ADDRESS` while
retrieving a branch index, inside the forward); the internal-IR arm ran and is as wrong as its ICs say (matter 1 - r 0.11 at the centre of
the 0.5 Gpc/h box). Absolute check of the reference: sigma(delta) 2.52, skewness +20.3, max 472. Being reproduced on the CPU.

**Nesting through the full forward, second run (job 61724717; external IR fields tapered to zero over the outermost 12 coarse cells = 94 Mpc/h
of the inner box, `irlevel.taper_box`; DM only, lightcone matter in real space, same observer; `results/gate_nested_fwd_*.json`).** No
crash with the taper (consistent with my reading of the first run -- the cropped field jumps across the inner box's wrap and throws face
particles out of their tiles -- though not a proof of it). Inner box vs the outer periodic box, per CELL (all scales), by distance to the
inner box's nearest face; absolute check of the reference: sigma(delta) 2.21, skewness +18.9, max 753.

| distance (Mpc/h) | 94-125 | 125-156 | 188-219 | 219-250 | 250-312 | 312-375 | 375-438 | 438-500 |
|---|---|---|---|---|---|---|---|---|
| 1 Gpc/h in 2 Gpc/h: rel rms | 2.5e-1 | 7.0e-2 | 1.8e-2 | 9.6e-3 | 5.6e-3 | 3.6e-3 | 2.8e-3 | 2.3e-3 |
| ... 1 - r | 3.2e-2 | 2.4e-3 | 1.7e-4 | 4.6e-5 | **1.6e-5** | 6.6e-6 | 4.1e-6 | 2.6e-6 |
| ... mean ratio - 1 | -1.3e-3 | +2.4e-4 | +1.3e-4 | +5.4e-5 | +1.6e-5 | +2.9e-5 | +3.5e-5 | +5.4e-5 |
| 0.5 in 1, taper 12 / 24 cells: 1 - r at 219-250 | 7.7e-5 / 2.4e-4 | | | | | | | |
| 0.5 in 1 with the inner box's own IR level: 1 - r at 219-250 | 1.1e-1 | | | | | | | |

**The nested box reproduces the evolved field**: cell-level 1 - r is 1.6e-5 beyond 250 Mpc/h from the faces and 2.6e-6 at the centre (the
mosaic's own seam level is ~1e-5). The taper zone costs ~125 Mpc/h (1 - r 2e-3 at 125-156); a 24-cell taper is worse everywhere in a small
box -- keep 12. What does NOT fall fast is the cell-level rel rms (5.6e-3 at 250-312, still 2.3e-3 at the centre, 500 Mpc/h in): a slowly
decaying, long-range difference, ~10x what the linear fields' error there (psi 2e-5 .. 8e-5 of its rms) would give. Suspect (not shown):
psi_2's coarse Poisson level, which has no IR split and is the inner box's own periodic solve. Being measured (psi_2 by distance, job
below). These are real-space diagnostics on a sub-volume, not k-resolved accuracy claims; the k-resolved gate needs the whole nested
layout and comes with the tier harness.

**The slow tail is psi_2 (job 61724826), and psi_2 gets the IR split.** psi_2 of the nested box against the outer box, error over ITS OWN rms
(3.96 Mpc/h bare) by distance to the inner face: 7.5e-3 at 250-281, 4.0e-3 at 312-375, 2.5e-3 at 438-500 Mpc/h (inner half 5.6e-3) -- a slow
decay, ~100x psi_1's error at the same depth (2.3e-5), and in displacement units ~17x: it explains the full forward's residual. Cause as
suspected: psi_2's coarse Poisson level (1 / k^2 on the restricted S2) had no IR split, so a nested box solved it periodically on itself.
**Built (2026-11-21):** with `HYPPM_IC_IR` on, `fits_build` refits `F["c2"]` to the BAND 1 / k^2 (1 - S) (14 poles; fit error 1.2e-4 dir-avg,
2.6e-3 all directions) and the long band comes from `irlevel.make_on_coarse2` (the restricted S2 two coif3 levels down, one FFT with
1 / k^2 S, prolonged), or, under `HYPPM_IC_IR_EXT=1`, from the caller's `IR_EXT["fields2"]` (cotangent left in `IR_EXT["ct2"]`). The fits
made before today under the `_ir*` tags were deleted and rebuilt (they had the unsplit c2). Adjoint (CPU, C = 64): linear dot test
3.6e-5 / 3.2e-5 (internal / external; above my 2e-5 expectation, inside the gate's 1e-4), psi_2's exact central difference 9.4e-6 / 9.3e-6.
Nesting reruns with it: jobs 61725204 (IC level, and the check that the split leaves a periodic box's own fields unchanged) and the
full-forward job submitted with it.

**Nesting with psi_2's IR split (jobs 61725204 IC level, 61725304 full forward; 1 Gpc/h inner box in a 2 Gpc/h outer box, 512 tier, order-2
split, k_s 0.025, external fields tapered over 94 Mpc/h).**

| distance to the inner face (Mpc/h) | 156-188 | 219-250 | 250-281 | 281-312 | 312-375 | 375-438 | 438-500 |
|---|---|---|---|---|---|---|---|
| psi_2, error / its own rms: before -> **with the split** | 2.7e-2 -> 6.9e-3 | 1.1e-2 -> 2.1e-3 | 7.5e-3 -> **1.0e-3** | 5.5e-3 -> 3.8e-4 | 4.0e-3 -> **1.0e-4** | 2.9e-3 -> 2.9e-5 | 2.5e-3 -> 2.1e-5 |
| psi_1, error / total rms (unchanged) | 6.5e-3 | 9.7e-4 | 3.1e-4 | 1.3e-4 | 8.5e-5 | 3.8e-5 | 2.3e-5 |
| evolved matter, cell-level 1 - r: before -> **with the split** | 6.9e-4 -> 6.0e-4 | 4.6e-5 -> 3.3e-5 | 1.6e-5 -> **1.0e-5** (250-312) | | 6.6e-6 -> **3.8e-6** | 4.1e-6 -> 1.7e-6 | 2.6e-6 -> **6.6e-7** |
| evolved matter, cell-level rel rms, with the split | 3.5e-2 | 8.1e-3 | 4.5e-3 (250-312) | | 2.8e-3 | 1.9e-3 | 1.1e-3 |

psi_2 now nests like psi_1 (inner half 6.0e-4 of its rms instead of 5.6e-3), and the evolved field follows: 1 - r is 1e-5 at 250-312 Mpc/h
from the faces and 7e-7 at the centre (4x better there; rel rms^2 ~ 2 (1 - r), so the two rows say the same thing). **Nested-box
apron for the 512 tier, from the full forward: ~250 Mpc/h for cell-level 1 - r <= 3e-5, ~300 Mpc/h for <= 1e-5** (of which ~125 Mpc/h is
the taper zone). Check that the split leaves a PERIODIC box's own fields alone (outer 512^3, IR level off vs the order-2 split, same
noise): rel rms delta 1.2e-4, psi_1 1.9e-3, psi_2 3.4e-3 -- the size of the two operators' own fit errors against the exact target
(each passes the FFT gate separately), not zero: switching the IR level on is a ~1e-3-level operator change, hence pinned per run.

**State of 14.2 after this:** the IC stage and the full forward of a nested box are right beyond the apron, with (a) the outer box's IR
fields for delta / phi and for phi_2, tapered at the inner faces, (b) no box-mean removal, (c) the order-2 split at k_s 0.025. Still to
build for the graded lightcone: the tier harness itself (one tier per process group on MPI; the root computing and sending the IR fields
and receiving their cotangents; the finer tier's scaling coefficients from the coarser tier through `WaveletParams`), external IR
fields at the 256 and 128 tiers (only the 512 tier's coarse-grid layout is wired), the apron mask in the likelihood, and the k-resolved
gate of the assembled layout. A coarser OUTER tier (the real case) has not been tested: every nesting gate so far used the same tier for
both boxes.

**Regression at the defaults after all of section 14's engine changes (2026-11-21):** `tests/diffpm/test_cpu_suite.py` in hyperion, 15 / 15
(`/pscratch/.../hyperion_cpu_suite_1121.log`). Every new path is opt-in; no default moved.

**Nesting with a COARSER outer tier, IC level (job 61726364; `gate_nested_xtier.py`, `irlevel.from_ir_lattice`).** Universe: a 2 Gpc/h box.
Coarse tier = 256 per Gpc/h (512^3). The 512-tier noise is `wavelet.synthesize(coarse noise, [new details])` (1024^3; its restriction
returns the coarse noise to 2.4e-6, float32). The ROOT computes the 512-tier inner box's IR fields from COARSE-tier inputs only: the
coarse noise restricted three levels to the 31.25 Mpc/h lattice, and the coarse tier's OWN 2LPT source (its coarse-grid g2 on 15.6 Mpc/h)
restricted one more level x 2^(3/2).

| | result |
|---|---|
| root's fields from the coarse tier vs the all-fine box's own, rel rms: delta / phi / phi_2 | 4.6e-7 / 3.8e-7 / **1.3e-3** |
| 1 Gpc/h inner 512-tier box, psi_1 error / total rms at 250-281 / 312-375 / 438-500 Mpc/h: coarse-tier root | 3.7e-4 / 1.1e-4 / 2.1e-5 |
| ... same-tier root (control) | 3.7e-4 / 1.1e-4 / 2.1e-5 (identical to the printed digits) |
| psi_2 error / its own rms at 250-281 / 312-375 / 375-438 / 438-500: coarse-tier root | 1.1e-3 / 1.3e-4 / 8.2e-5 / 6.8e-5 |
| ... same-tier root (control) | 1.1e-3 / 1.1e-4 / 5.9e-5 / 4.7e-5 |
| inner half: delta / psi_1 / psi_2, coarse-tier root (same-tier root) | 4.8e-5 / 2.3e-4 / 6.83e-4 (4.8e-5 / 2.3e-4 / 6.81e-4) |

**The assumption 14.2 rests on holds at the IC level.** For the linear fields the coarser root is exact (the wavelet identity). For
psi_2 the coarse tier's 2LPT source lacks the fine tier's small-scale mode coupling, and its long band differs by 1.3e-3 -- which
costs the nested box ~2e-5 of psi_2's rms in its interior (6.8e-5 instead of 4.7e-5 at the centre), far below the apron's own error.
Not yet tested: the same through the full forward, and with the fine tier's noise coming from `WaveletParams` on frames instead of a
file.

**A 1024-per-Gpc/h box nested in the 512-tier universe, through the FULL forward (2026-11-21; `visualizations/make_data_lightcone_hr.py`,
jobs 61746067 / 61746068 root, 61746481 standalone, 61746482 nested).** Built for the cube visualization's 25 h^-1 Mpc zoom; the first use of
a tier finer than 512 and the first cross-tier full forward. Inner box: 0.5 h^-1 Gpc, one C = 512 tile at dx 0.977 (B 16, G 32 cells =
31.25 h^-1 Mpc), 2LPT from a = 0.05, 16 steps, 1x mesh, DM only; `diffpm.Config` with 1024 added to `N_PER_GPC` at run time (not a
production tier). Universe: the 5 x 5 x 1 h^-1 Gpc 512-tier mosaic of the visualizations (seed 0). Findings, each needed to make it run:
* **IC fits at dx 0.977 build and fit the windows** (fine halo 29 = HF, psi_2 24; fit errors 1.5e-4 .. 3e-3; ~8 min per tag on a CPU).
  **The engine's BAO level refuses LB = 3** (`fftfree_ic_chunked.make`: built for LB 0..2), so the 1024 box runs a TWO-level IC with
  the IR split (`HYPPM_IC_LEVELS=2 HYPPM_IC_IR=1`; the 2-level IR fit gives k_s 0.06 and an IR lattice of 15.6 h^-1 Mpc = 2 + 2 levels).
  At 1024 the 3.9 h^-1 Mpc coarse grid carries the BAO oscillation itself (the warning against a coarse BAO was for 15.6 h^-1 Mpc).
  External IR fields need exactly this (their assert is `BAO is None or LB == 2`).
* **Noise:** the universe's 512-tier noise on the coefficient window (wrapped), + one level of seeded coif3 details,
  `wavelet.synthesize_window` on the box: restriction back to the universe's noise 1.6e-6 (float32). Run on the CPU backend: on the GPU
  the window synthesis hit CUDA_ERROR_ILLEGAL_ADDRESS (266^3 inputs). Any DEVICE gather over the 2560 x 2560 x 512 universe noise
  (3.4e9 > 2^31 elements) overflows 32-bit offsets (also an illegal address): cut windows on the host.
* **Root:** e_ir = the universe noise restricted 3 coif3 levels (CPU); e2_ir = the universe's coarse-grid g2 (7.8 h^-1 Mpc, from its IC
  stage) restricted 1 level x 2^(3/2) (gate_nested_xtier's convention); `irlevel.from_ir_lattice` on the universe's 1024 coarse grid
  (1280 x 1280 x 256, CPU), cut to the box (coarse start = box start / 4: the box starts on an EVEN base cell) and tapered over 24 coarse
  cells (94 h^-1 Mpc). The 512-tier model and the root's big arrays do not fit one node's host memory together (OOM at 235 GB): two steps.
* **Result**, the box's delta_L vs the universe's (one FFT with CAMB on the universe's noise) on the same cells, interior >= 125 h^-1 Mpc
  from the faces, Gaussian-smoothed at R = 4 / 8 / 16 h^-1 Mpc, rel rms: **nested 8.4e-4 / 1.0e-3 / 1.4e-3**; standalone (its own IR
  level, same operators) 1.0e-2 / 1.8e-2 / 3.7e-2 -- the external IR fields reproduce the universe's large scales 25x better at R = 16.
  sigma_8 over the interior: universe 0.8329, nested 0.8334, standalone 0.8333; over the WHOLE box the nested one reads 0.8075 (the
  taper zone, inside the apron). Evolved slices of the zoom (25 h^-1 Mpc at z ~ 0.08, 0.05 h^-1 Mpc pixels): skewness 16, max delta 159.
  Cost: one tile forward 44 s (+ build / IC ~2 min) on one A100-80GB, resident layout planned at 61 GiB.
Not done: an evolved-field gate of the cross-tier box against an all-1024 reference, the cross-tier gradient, and the 1024 tier's own
gates (force kernels at dx 0.977, steps / start convergence) -- this is a visualization, not a production tier.

## 15. The P3M option (2026-11-21) -- BUILT, gated, OPT-IN (`LH_PP`)
Choices and formats (details and every measurement: P3M_HALO_CORRECTION_DESIGN.md sec 14):
* **Force:** convf (1x mesh) + a compact pair correction Delta_F(r) = F_Newton,eps - F_mesh pair (the convf operator's MEASURED, orientation-averaged
  pair force; tapered by a C^1 smoothstep from 0.6 r_cut to r_cut). All evolved particles of the tile inside its lattice frame, all pairs within
  r_cut = 2 dx, applied at the step's midpoint (BullFrog's kick), so the reversible reverse scan stays exact. Softening eps = 0.15 dx.
* **Kernel:** `hyppm/gravity/p3m.py` (Pallas/Triton): cell list (cell = r_cut, argsort + searchsorted), neighbour rows as contiguous z-runs,
  (8, 4) tiles, 1 warp; G = Delta_F / r as per-interval cubic-Hermite coefficients (C^1: the VJP is the exact derivative), rsqrt, x-only VJP.
* **Table format:** `results/pp_pairforce_dx{dx:.4f}.json` (rows of r, F_PM_pair, std; gm_analytic), measured by `investigations/pp_phase0_pairforce.py
  PP_DX=dx` for the tile's operator at that spacing: 1.9531 (512 tier), 3.9062 (256), 7.8125 (128), 0.9766 (1024 lattice). A new operator
  (other split / soft / CICC switches) needs its own table.
* **Switches / pins:** `LH_PP` = "0" (default) | "1" (= "0.15:2") | "eps:rcut" in dx; pinned in pm_order.json as "pp" (explicit form); refused
  unless the chunk force is 1x convf on the open tile; refused with LH_BWD_FCACHE. `LH_PP_GRAD=eps` (opt-in, recorded, not pinned): softened
  adjoint, a biased surrogate (tiling-invariant, but HMC acceptance 2-20%); not for HMC.
* **Recommended dynamics with it:** 16 steps uniform in D from 2LPT at a = 0.05 (`LH_NP=16 CH_A_INI=0.05`); 24-32 steps when power at k > 0.5
  matters. Cost (C = 512 + 16, one A100): DM 18.7 / 34.9 s fwd / grad (1x / 16 without pairs 5.8 / 10.1; 2x / 16 16.7 / 39.8); full HEFT + IC
  21.9 / 37.8 s; +5 GiB peak.
* **Gates:** kernel vs brute force (gate_p3m.py), tile FD (gate_lc_grad_fd_smooth.py), mosaic seams (gate_lc_speed_equivalence.py, SNAPSHOT=1),
  HMC energy (gate_lc_p3m_hmc.py) -- results/gate_p3m*.json, gate_lc_*p3m*.json, gate_lc_p3m_hmc.json.
* **Known:** with the default LH_DEVCACHE a second forward(keep=True) after grad_through in one process crashes (CUDA illegal address), with or
  without LH_PP; LH_DEVCACHE=lite works. Not chased.

## 16. CUDA robustness, compile-cache hygiene and IC / P3M acceleration (2026-11-21, fresh node)

User: "focus on optimizing the matrix algebra and integration with the IC and LPT steps; leverage convolution and GPU-accelerated
matrix/tensor operations wherever possible. Get everything CUDA ready and fix cache issues." All numbers: C = 512 + 16 tile, G = 16, HEFT,
one A100-80GB, default device cache, warm, `results/bench_c512_switches_2026-11-21.json` (run-to-run scatter ~ +-0.15 s at 1x / 8).

### 16.1 Fixed (default, no switch)

* **CUDA_ERROR_ILLEGAL_ADDRESS from the Triton CIC / TSC kernels** (`hyppm/pm_pallas.py`, on by default on GPU since 2026-11-16): the cell
  index was wrapped ONE period (valid for i in [-res, 2 res)); a state whose particles end further out -- an HMC proposal at a large
  step, a garbage input -- read outside the mesh and killed the process (XLA's own gathers clamp, so `PG_PALLAS=0` survived). This was
  the "cache crash" of the P3M HMC test (sec 15) and of the 1024-tier visualisation jobs of the same day. Now a full modulo plus a
  finite-position guard; same speed, values unchanged. Gate `investigations/gate_kernel_robust.py` (noise x1 .. x1e5, inf, nan;
  `results/gate_kernel_robust.json`): before, x30 crashed; now every case returns, a non-finite noise raises a catchable
  AssertionError ("particles never crossed the light shell").
* **Persistent compile cache invalidated by unrelated edits** (`hyppm/jaxcache.py`, installed from `hyppm/__init__`): jax hashes the
  StableHLO with debug info stripped, but a Pallas Triton kernel travels as a serialized Triton module inside the custom call's
  backend_config string WITH its locations -- up to 10 frames of the Python call stack. Editing any file on a kernel's call path re-keyed
  nearly every tile program. The patch strips the Triton module's locations before serialization (same pass jax uses). After an unrelated
  line shift in lightcone_hmc_mosaic.py: build / first forward / first gradient 228 / 79 / 130 s -> 65 / 44 / 68 s (every program from
  the cache). Opt out `HYPPM_TRITON_STRIP_LOC=0`.
* **The memory planner's memo** (`LH_PLAN_CACHE=1`, default): `plan_mem` lowered five full chunk programs per build only to read their
  memory plans (~12 s of tracing each, even with the compiles cached). Memoised on disk (`$SCRATCH/hyppm_plan_cache/`) under (engine source
  hash, settings layer + engine-prefixed environment, geometry, device kind, jax): warm build 64 -> 28 s; any code edit re-plans.

Not changed, measured: caching sub-2 s programs too (`jax_persistent_cache_min_compile_time_secs` 0): no gain (first calls 39 / 66 vs
39 / 68 s). What remains of a warm relaunch (~40 + ~65 s first forward / gradient) is TRACING the unrolled IC programs (the IC adjoint
alone ~60 s under a profiler); removing it needs AOT export of the programs (jax.export does not cover pmap) -- not attempted.
No TF32 anywhere it matters: the paint_gather block einsums are bit-identical under default vs highest matmul precision
(`results/gate_tf32_gathers.json`); every other float32 contraction of the engine already passes precision=HIGHEST.

### 16.2 Built, gated, exact up to float32 summation order -- DEFAULT since 2026-11-21 (user: "Set these both on by default")

`HYPPM_MG_SYMT` default 1; `SEPCONV_PALLAS` default `auto` (= 1 on a GPU backend, 0 elsewhere: Triton); `LH_PP_CACHE` default `auto` (= on
with LH_PP on a GPU in a device mode). Measured with nothing set: C = 512 1x / 8 4.84 / 7.06 s, pp16 21.10 / 28.94 s. A forward with
keep=False uses a second program without the pair cache (`fwd_nc`), so plain forwards do not pay the host transfers. Not pinned (exact).

| switch | what | C = 512 effect | gate |
|---|---|---|---|
| `HYPPM_MG_SYMT=1` | the IC coarse multigrid's VJP = the forward map: the fixed-count Jacobi V-cycle from zero is SYMMETRIC (same pre / post smoother, R = P^T / 2, sum_j (I - MA)^j M), so its exact transpose is one more forward application instead of jax's transpose of the fori_loop | coarse adjoints 0.56 + 0.43 -> 0.47 + 0.31 s; gradient -0.2 s | `gate_ic_adjoint.py` at the default's level (linear 1.0e-5 vs 1.1e-5, psi_2 1.5e-6 vs 7.5e-7; `results/gate_mg_symt.json`) |
| `SEPCONV_PALLAS=1` (existing, re-measured; now scoped: `ic`, `icT`, `pgd`) | Pallas separable passes on the major axes | 1x8: fwd +0.15, grad -0.65 s; with MG_SYMT 4.79 / 7.19 vs 4.70 / 7.98 (-5% fwd + grad, -10% grad), peak unchanged | values 1.5e-7 vs XLA |
| `LH_PP_CACHE=1` (P3M only) | the forward scan streams each step's pair acceleration to PINNED HOST memory (scan output with jax.memory.Space.Host, ~24 GB/s; 2.3 GB per step); the reverse scan rebuilds the step from it and runs only the pair VJP kernel (`p3m.f.vjp_only`) | pp16: 19.9 / 37.1 -> 21.0 / 30.4 s; with the two above 21.2 / 29.0 s (-12% fwd + grad); device peak unchanged, +37 GB pinned host per tile | `gate_pp_cache.py` (C = 128: vs the default 2.6-3.0e-3 = inside the default's OWN rerun spread 3.9e-3; cached reruns 6.5e-4); HMC energy gate dH identical to the default at every step size (`gate_lc_p3m_hmc.json` pp_e015_ppc / _rerun) |

The P3M gradient's run-to-run spread (atomic-add order, amplified through the reverse reconstruction) is 3.9e-3 at C = 128 with the
default reverse and 6.5e-4 with the cache; at C = 512 the cached |g|^2 is 0.5% below every default run and reproducible to 0.02% (the
default's own scatter 0.3%) -- consistent with the recomputed pair force at the reconstructed positions adding noise, not proven (FD
checks are noise-limited at this level in float32).

### 16.3 Tried, negative (not kept)

* `LH_IC_PSIDEV=1` (existing: the pass-2 adjoint from parked psi, no forward recompute): no gain on the cascade (8.04 vs 7.95 s grad),
  +3.2 GiB. The pass-2 adjoint's cost is the transposed convolutions themselves.
* In-place transposed passes (`pallas_conv.conv_acc_into` in sepconv_cascade.transpose): 229 -> 154 ms per pass-2 slab in isolation, no
  end-to-end gain and +8 GiB peak (XLA materialises the aliased accumulators). Reverted.
* Fusing the cascade forward's last pass into its accumulation / offset reads instead of crops: bit-identical, no gain (XLA already
  avoided the crop copies). Reverted.
* `LH_BWD_FCACHE=1` (existing) at C = 512: -0.6 s grad, +0.45 s fwd, +5.3 GiB: net -0.15 s.

### 16.4 Very-high-resolution boxes with P3M: the pair kernel's per-cell grid (2026-11-21, user: "look into speeding up forward for very
high res boxes like 100 Mpc/h at 512^3 particles with many steps and P3M")

Setup: one open C = 512 tile at dx = 0.1953 Mpc/h (a (100 Mpc/h)^3 core, 512^3 particles; `investigations/bench_hires_box.py`, snapshot
mode to z = 0, `HYPPM_IC_LEVELS=2`), LH_PP=1, 32 steps from a = 0.05. Absolute state of the evolved field: sigma(delta) 13.6-13.9, skewness
+95 / +110, max delta 6.6e3 / 7.4e3, 1.0-1.1% of cells above delta = 10 (pairs / mesh only) -- a z = 0 field.

* **Cost:** mesh only 10.5 s per forward (0.33 s / step); with pairs 665 s warm (per-cell kernel). On the final state one pair call took
  132 s: 11,616 candidate partners per particle, 96% of them from the top 1% of cells, the densest 0.39 Mpc/h cell holding 36,597
  particles (`investigations/hires_pair_profile.py`, `results/hires_pair_profile.json`).
* **Cause and fix (`PP_TILEGRID=1`, default):** the kernel's grid was ONE PROGRAM PER CELL, each looping serially over its own i-tiles on
  one warp -- a dense cell ran alone at the tail. The grid now runs over a flat tile list (`p3m.tile_list`: (cell, first particle, cell
  end) per 8-particle tile, static length N/8 + 1 + min(N, nc^3)). Bit-identical (forward and VJP differences exactly 0); a = 0.5 state
  52.0 -> 7.9 s (x6.6), z = 0 state 129.8 -> 11.4 s forward (x11.4), 160.1 -> 16.5 s forward + VJP (x9.7).
* Tried, neutral after the fix: tile shapes (8x4 .. 64x8, 1-8 warps: 3.3-4.3 s, 8x4 / 16x4 best); sub-cells `PP_SUBCELL=2|3` (searched
  volume 27 -> 15.6 / 11.5 r_cut^3, trimmed z-runs per row): 3.44 / 3.52 / 4.25 s -- the kernel is not candidate-bound but latency-bound
  in its serial j-loop. PP_SUBCELL stays 1 (bit-identical to before).
* **Fits at this tier, NOT validated:** the coarse IC fit OOM-killed the host (rmax = 200 Mpc/h = 256 coarse cells; fixed: rmax capped at
  51.2 coarse cells inside `multilevel.fit_coarse`, and its phase-matrix product blocked over k -- the 512 / 1024 tiers' fits unchanged),
  but the capped fit's coarse errors are 2.6e-2 (delta) / 3.0e-2 (phi) / 2.1e-1 (psi_2) vs ~2e-4 at the production tiers: the kernel
  radius and pole range must follow the box at dx << 1 Mpc/h. Speed numbers are unaffected; no accuracy claim at this tier until refit.
* Pair table for the tier: `results/pp_pairforce_dx0.1953.json` (pp_phase0_pairforce.py, PP_DX=0.1953125).
* Production tier (dx 1.95, pp16, C = 512): tile grid 20.80 / 28.00 s fwd / grad vs the per-cell grid 21.11 / 29.31 s -- no regression.
* OPEN when the node ended: the end-to-end 32 / 64-step 100 Mpc/h forward with the tile grid (per-cell: 665 s warm at 32 steps; logs
  HB_pp_np32_tg / HB_pp_np64_tg in /pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/logs), and the NUM_STAGES pipelining sweep.
  Next levers, in order: a box-following IC refit for dx << 1 Mpc/h; pipelined / larger-occupancy j-loops for dense tiles; a tree
  (multipole) treatment of the dense cells' far partners within r_cut (the classic TreePM answer to Sum n_c^2).

### 16.5 The FFT-free IC at tiers finer than 1024 per Gpc/h (2026-11-21, user: "Continue with the IC treatment and preparation for HR tests")

At dx = 0.1953 Mpc/h (a (100 Mpc/h)^3, 512^3 tile) three things were wrong with the kernel fits, each fixed without changing the 512 tier:

1. **Host OOM in the coarse fit:** `multilevel.fit_coarse` built a dense cos(k . x) matrix over a 200 Mpc/h ball (256 coarse cells: 60-268 GiB).
   Now the radius is capped at `rmax_cells` = 51.2 coarse cells (200 Mpc/h at the 1024 tier, 400 at 512: both unchanged) and the product is
   blocked over k (2 GiB blocks; same rows).
2. **psi_2's coarse Poisson fit used unscaled knots** (`lpt2.fit_poisson_coarse` dr = 6, screen_min = 5 Mpc/h at every spacing, while cd / cp
   scale them with s = 1.953 / dx): 7 B-splines across the kernel at dx = 0.195. Now `dr = 6 / s, screen_min = 5 / s` in both fits_build calls.
   Coarse psi_2 error 0.23 -> 5.6e-5 (dir-avg) at dx = 0.195; **at the 1024 tier 1.48e-3 -> 4.9e-5** (built in a test directory,
   `/pscratch/.../diffpm_ic_fits_c2test`; the cached 1024 fits in use were NOT replaced -- rebuilding them changes that tier's psi_2 by
   this much: a user decision, pin the spectrum tag if runs depend on it). s = 1 at 512: unchanged.
3. **The coarse kernel cannot carry the long band** once its radius is capped (the BAO oscillation is a ~100 Mpc/h feature): coarse fit
   2.6e-2 / 3.0e-2 (delta / phi), located at k = 0.06-1 (`investigations/ic_fine_tier_fit.py`; restricting the fit to the box's own k range
   only moves it to 2.0e-2). The box-following treatment is the IR level (`HYPPM_IC_IR`, sec 14): the long band by one FFT at 16 dx, which
   follows the tier (k_s = 0.03 s). Gate = the production IC vs the FFT of the same noise with the exact CAMB target
   (`gate_ic_production_fft.py`, C = 512, whole periodic domain; bar 1e-3 in P, 1e-4 in 1 - r):

| fits at dx = 0.1953 | worst |P / P_ref - 1| in band | at k | 1 - r | |
|---|---|---|---|---|
| no IR level | 1.1e-2 | 0.12 | 2.2e-4 | FAIL |
| IR order 1, k_s 0.3 | 1.3e-3 | 0.12 | 6.1e-6 | FAIL |
| IR order 1, k_s 0.5 | 1.8e-3 | 1.56 | 1.1e-4 | FAIL |
| IR order 1, k_s 0.8 | 1.3e-2 | 1.56 | 6.6e-3 | FAIL (near the IR lattice's Nyquist 1.0) |
| **IR order 2 (`HYPPM_IC_IR=2`), k_s 0.3** | **7.1e-4** | 0.29 | **3.0e-6** | **PASS** |

**Use `HYPPM_IC_IR=2` at tiers finer than 1024 per Gpc/h** (and `HYPPM_IC_LEVELS=2`: no BAO level there). Absolute check in the tile
(`bench_hires_box.py`, snapshot to z = 0): sigma_8 / band-limited 0.987, P_field / P_target within the mode-count scatter in every band.
Records `results/gate_ic_production_fft_n5120_c512_*.json`, `results/ic_fine_tier_fit.json`.

### 16.6 The P3M pair graph: where the redundancy is, and what pruning it buys (2026-11-21, user: "Can we define the computational flow of
information along the P3M graph and prune redundancies for speed at scale?")

The pair correction is a graph: A_i = sum over edges (i, j), |x_ij| < r_cut, of G(r_ij) x_ij. In a dense core of n particles nearly every
pair is an edge, n^2 of them; at dx = 0.195, z = 0, the top 1% of cells carry 96% of the edges. Three kinds of redundancy, measured:

1. **Serialised flow (FIXED, 16.4):** one program per cell made a 36k-particle core one warp's serial loop: the tile grid, x10-11.
2. **Every edge computed twice (Newton's third law) -- NEGATIVE on the GPU:** a half-shell tile kernel (`p3m._call_half`, `PP_P3M_HALF=1`,
   opt-in; each unordered pair once, the j side by one atomic per column block) is exact (1.1e-6 vs full, momentum 1.7e-9) but slower:
   dense state 3.44 -> 4.9-5.4 s forward, uniform 0.087 -> 0.14-0.33 s. The atomic reactions (contended in dense cells) cost more than the
   halved arithmetic.
3. **Compressible blocks (approximate) -- a 2-3x ceiling here:** `investigations/pp_graph_compress_model.py` (z = 0 state, the densest cells):
   sources grouped in sub-cells of side h, a group well separated from the target (opening theta) acting through a multipole.
   Particle-multipole at quadrupole order: 0.59 / 0.45 of today's work (h = r_cut / 4, theta 0.5 / 0.7), WORSE at finer groups (1.24 at
   r_cut / 8: each target pays for many sparse groups). Group-group (FMM-like M2L, one transfer per group pair): 0.47 / 0.30 at r_cut / 4,
   ~0.95 at r_cut / 8. The separation range inside r_cut = 2 dx is too short for a deep hierarchy to pay, and a differentiable version
   needs a smooth (C^1) opening blend so HMC does not see force jumps -- an extra direct band. Not built.
4. **The structural redundancy -- the lever:** the graph exists because the 1x mesh is soft to 2 dx. On the 2x mesh the correction needs
   r_cut = 2 fine cells: every core carries 8x fewer edges. Estimate at dx = 0.195, z = 0: pair call 11.4 -> ~1.5 s + ~1.1 s / step for the
   2x mesh = ~2.6 vs ~11.7 s per late step (~4x), with better phases. Needs a pair table measured on the 2x (pyramid) force and LH_PP
   wired into the pyramid path (today asserted against). Recommended next build.

### 16.7 HR-test preparation at dx = 0.1953: step convergence and cost (2026-11-21)

Same tile, noise and ICs (`HYPPM_IC_IR=2`, IC vs FFT gate passed), LH_PP=1 with the tile-grid kernel, snapshot to z = 0, 2LPT at a = 0.05,
steps uniform in D; fields compared with the 256-step run, k-resolved (`investigations/hires_step_convergence.py`,
`results/hires_step_convergence.json`):

| steps | T at k 0.54 / 0.85 / 2.1 / 5.2 / 12.8 | 1 - r at k 2.1 | sigma(delta) / max delta | forward (first call) |
|---|---|---|---|---|
| 32 | 0.990 / 0.976 / 0.903 / 0.779 / 0.674 | 5.7e-3 | 13.6 / 6.2e3 | 208 s |
| 64 | 0.996 / 0.990 / 0.958 / 0.898 / 0.846 | 1.4e-3 | 15.5 / 1.1e4 | 401 s |
| 128 | 0.999 / 0.998 / 0.990 / 0.975 / 0.964 | 1.2e-4 | 16.9 / 1.5e4 | 745 s |
| 256 | reference | | 17.3 / 1.7e4 | 1392 s |

Second-order convergence (the k = 2 deficit 4.2% -> 1.05% from 64 to 128 steps), so 256 is ~0.3% from converged there. For HR tests at
this spacing: 32 steps hold 1% in power only to k ~ 0.5 h/Mpc, 128 to k ~ 2, 256 to k ~ 5-10. The fraction of cells above delta = 10 is
1.05-1.09% at every step count: the halo population is in place by 32 steps; the cores keep sharpening. Absolute IC check in every run:
sigma_8 / band-limited 0.987. Warm forward with pairs: 134.5 s at 32 steps, 298 s at 64 (16.4).

### 16.8 P3M on the 2x (pyramid) mesh: built, gated, measured -- OPT-IN, no default changed (2026-11-21/22, user: "try on the 2x mesh,
document and validate with memory and time needs")

**What was built.** `LH_PP` now runs on the 2x mesh too (`LH_MF=2`, the pyramid force): `lc_convf` loads `results/pp_pairforce_dx{DX}_mf2.json`
and `LH_PP=1` means eps 0.15 dx, r_cut **1.5 dx** there (`LH_PP_RCUT2X`; stamped explicitly per run, e.g. "0.15:1.5"); the 1x meaning is
unchanged ("0.15:2", same table as before). The pyramid's pair force is MEASURED THROUGH THE BUILT TILE (`investigations/pp_pairforce_tile.py`:
every particle but the pair parked outside the frame, F_pair = accel_B(A in) - accel_B(A parked), everything else cancels exactly); the
method reproduces the convf re-implementation's table (`pp_phase0_pairforce.py`) to 0.997-1.000 at r < 1 dx on both spacings. Tables:
`pp_pairforce_dx{0.1953,1.9531}_mf{1,2}.json`. The model now exposes `Mdl["lc"]` (accel_mesh, pp_force, frame) for such measurements.

**Where each mesh reaches Newton** (radial pair force vs softened Newton, eps 0.15 dx): the 2x mesh is within 1-6% from 1 dx out
(ringing: +6% at 1 dx, -6% at 1.3, +4% at 1.7, +1-2% at 1.9 dx), the 1x mesh is 58% of Newton at 1 dx and -4% at 1.5 dx -- so the 2x
correction needs r_cut ~1.5 dx, NOT 1 dx: (1.5 / 2)^3 = 2.4x fewer edges than the 1x option, not the 8x estimated in 16.6.

**Force-law gate** (`investigations/gate_pp_forcelaw.py` -> `results/gate_pp_forcelaw.json`; the tile's TOTAL force, mesh + pairs, vs
Newton with the analytic G m; rms of F / F_N - 1 per band):

| configuration | 0.2-1 dx | 1-1.5 dx | 1.5-2 dx | 2-4 dx | max |
|---|---|---|---|---|---|
| 1x + pairs (r_cut 2 dx; the existing option) | 0.013 | 0.045 | 0.044 | 0.042 | 0.066 |
| 2x, no pairs | 0.58 | 0.028 | 0.030 | 0.012 | 0.90 |
| **2x + pairs, r_cut 1.5 dx** | 0.019 | 0.018 | 0.030 | 0.012 | 0.038 |
| 2x + pairs, r_cut 2 dx | 0.020 | 0.013 | 0.022 | 0.012 | 0.033 |

Beyond 1 dx the 2x + pairs force is closer to Newton than the 1x option everywhere (the 1x mesh rings +-5% at 2-3 dx, outside its cut).
**Gradient:** the HMC energy gate (C = 128, sigma 1, L 10) gives dH on the 1x option's scale (step 0.002: +1.26 / +3.40 vs +0.84-1.00 /
+2.85) -- the exact adjoint drives HMC on the 2x mesh too. LH_PP_CACHE works on the pyramid path unchanged.

**Time and memory** (one A100-80GB; HEFT, 16 steps from a = 0.05, warm):

| tile | configuration | fwd | grad | peak | per Gpc^3 fwd + grad |
|---|---|---|---|---|---|
| C = 256 (dx 1.95), BFC | 1x + pairs | 2.96 s | 4.16 s | 17.9 GiB | 57 s |
| | 2x, no pairs | 2.26 s | 4.27 s | 17.1 GiB | 52 s |
| | 2x + pairs | 4.05 s | 6.37 s | 17.7 GiB | 83 s |
| C = 512 (dx 1.95), platform | 1x + pairs (16.2) | 21.1 s | 28.9 s | 60.0 GiB | 50 s |
| | 2x, no pairs | 18.6 s | 41.5 s | lean layout | 60 s |
| | **2x + pairs** | -- | **OOM** | the split backward's N-body call asks for a 61.7 GiB temporary (planner: lean 82.4 > 78.4 GiB) | |
| C = 512 at dx 0.195 (100 Mpc/h), forward only, 32 steps | 1x mesh only | 10.5 s | | | |
| | 2x mesh only | 31.0 s | | | |
| | 1x + pairs (tile grid) | 134.5 s | | | |
| | **2x + pairs** | **116.1 s** | | | |

**Verdict.** On the 2x mesh the pair correction is shorter (r_cut 1.5 dx) and the total force law is better beyond 1 dx, and the gradient
is as usable. But it is NOT the ~4x speed lever estimated in 16.6: at the production spacing it is the most expensive of the three
(cells hold few particles, the pair kernel there is overhead-bound, and the 2x mesh costs its own), and at dx = 0.195 it is 14% faster
than the 1x option (2.4x fewer edges -> only 1.46x less pair time: 124 -> 85 s; the 2x mesh adds 20 s). For GRADIENTS at C = 512 it does
not fit one A100-80GB: use C <= 384 tiles (C = 256: 17.7 GiB). Recommended use: accuracy-first runs that want the 2x mesh's force law
below 2 dx with halo formation (2x + pairs), on C = 256 tiles; the 1x option stays the cheaper P3M. A cut for C = 512 memory, if wanted:
cache the forward's per-step sort permutation with the pair acceleration (LH_PP_CACHE), so the reverse step's pair VJP does not re-sort.

### 14.3 Nested tier boxes: confirmed (user, 2026-11-22: "Continue with the nested boxes") and built as one model

**Cross-tier nesting through the FULL forward (2026-11-22, interactive node; `gate_nested_fwd.py` with `NEST_EPS` / `NEST_FIELDS`).** The
2 Gpc/h universe of 14.1's cross-tier IC gate, all-fine 512-tier reference (64 tiles, absolute: sigma(delta) 2.21, skewness +19.0,
max 712); the 1 Gpc/h inner 512-tier box with the root's fields computed from the 256-TIER inputs only, and with the same-tier root:

| distance to the inner face (Mpc/h) | 156-188 | 219-250 | 250-312 | 312-375 | 375-438 | 438-500 |
|---|---|---|---|---|---|---|
| evolved matter, cell-level 1 - r: coarse-tier root | 8.7e-4 | 5.5e-5 | 1.6e-5 | 5.6e-6 | 2.4e-6 | 1.0e-6 |
| ... same-tier root | 8.7e-4 | 5.5e-5 | 1.6e-5 | 5.6e-6 | 2.4e-6 | 1.0e-6 |
| cell-level rel rms (both) | 4.2e-2 | 1.1e-2 | 5.7e-3 | 3.4e-3 | 2.2e-3 | 1.4e-3 |

Identical to the printed digits: a coarser outer tier as the root costs nothing measurable in the evolved field. The assumption 14.2
rests on holds through the dynamics.

**The nested model: `hyppm/lightcone/nested.py` (`Nested([TierSpec, ...])`), built 2026-11-22.** Tiers coarse to fine in ONE process, each
the existing engine in its own settings scope (`hyppm.settings.capture` / `restore`: a tier's scope is re-entered before every call,
because the engine still imports some modules lazily at call time). Parameters: `P[0]` = the outermost tier's white noise, `P[i]` = tier
i's detail coefficients (7, n / 2, n / 2, n / 2). Per child, two pure-JAX glue functions and their autodiff VJPs:
`noise(eps_parent, d)` = `wavelet.synthesize(parent noise on the child's box, [d])`, and `root(eps_parent, g2_parent)` = the three
external IR fields (the parent's noise restricted to the child's IR lattice; the parent's coarse 2LPT source restricted x 2^(3/2);
one FFT each with `irlevel.symbols_box` / `symbol2_box`; prolonged, cropped to the child's box, tapered over 12 coarse cells). The two
cross-tier cotangents: OUT of the child through `fftfree_ic_chunked.IR_EXT["ct"]`, `["ct2"]`; INTO the parent as an extra noise gradient
and through the new hook `fftfree_ic_chunked.EXTRA["g2_ct"]` (a cotangent on the parent's coarse 2LPT source). `Nested.masks(apron)` gives
each tier's science-region weights. External IR fields are now wired at the 256 / 128 tiers too (LB = 1 / 0: added after the compiled
coarse stage, cotangent = what its transpose feeds the pole solves).

| gate | result | expected |
|---|---|---|
| gradient vs finite differences, float64, CPU, 2 tiers (256 -> 512), `tests/diffpm/nested_grad_check.py`: d/dP[0] (outer noise), all fields / inner field only | 1.0e-6 / 1.5e-6 | <= 1e-5 |
| ... d/dP[1] (inner details), inner field only | 7.1e-7 | <= 1e-5 |
| ... d/dP[1], both fields, first run (h down to 1e-6 only: the finite difference had not converged, 3.5e-5); rerun to h = 1e-7 | (below) | |
| GPU, float32, tier 0 = 256 tier 2 Gpc/h (8 tiles C = 256), tier 1 = 512 tier 1 Gpc/h (8 tiles C = 256), `investigations/gate_nested_model.py`: tier 1's matter vs the ALL-FINE reference of the file-based path, cell-level 1 - r at 188-250 / 250-312 / 312-375 / 438-500 Mpc/h from the inner faces | 1.3e-4 / 1.6e-5 / 5.6e-6 / 1.0e-6 | the file-based gate's 1.6e-5 / 5.6e-6 / 1.0e-6: reproduced |
| absolute: sigma(delta), skewness, max -- tier 0 / tier 1 | 1.13, +7.9, 139 / 2.59, +22.1, 569 | strongly non-Gaussian |
| warm forward / gradient, both tiers, 16 tiles of C = 256, ONE A100 | **10.4 s / 20.7 s** (0.65 / 1.3 s per tile: the tiles' own cost, no measurable glue) | tile sum |
| build (two tiers: fits, plans, compiles, one warm pass each) | 727 s | -- |

**Nested model, further gates (2026-11-22).**
* Gradient, two tiers, rerun with h down to 1e-7 (`results/gate_nested_grad.json`): d/dP[0] 1.4e-7 (all fields) / 2.9e-8 (inner field
  only); d/dP[1] 8.9e-7 / 7.1e-7. PASS on every cross-tier path (the first run's 3.5e-5 was an unconverged finite difference).
* **k-resolved, the nested inner tier against the all-fine reference** (`gate_nested_model.py`; the same smooth window on both fields --
  the science region, apron 300 Mpc/h + a 60 Mpc/h ramp, 3.9% of the 1 Gpc/h box -- power and cross-power aggregated per shell):

  | k (h/Mpc) | 0.0125-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.8 | 0.8-1.2 | 1.2-1.61 |
  |---|---|---|---|---|---|---|---|---|---|
  | P ratio - 1 | +3.3e-4 | -7e-6 | +7.0e-5 | +6.2e-5 | +6.0e-5 | +6.3e-5 | +6.0e-5 | +6.8e-5 | +1.1e-4 |
  | 1 - r | 3e-8 | 2e-8 | 4e-8 | 1.2e-7 | 2.9e-7 | 7.4e-7 | 1.9e-6 | 4.3e-6 | 8.7e-6 |

  Inside the targets of the plan's mixed-tier gate (P <= 2e-4 with the lowest shell <= 1e-3, 1 - r <= 1e-5 at k <= 0.3) with room, to the
  Nyquist frequency. (A windowed comparison is a difference measure, not an absolute spectrum.)
* Three tiers (128 -> 256 -> 512; `NG_TIERS=3`): builds and runs; the 256 tier takes its external IR fields (LB = 1) from the 128 tier;
  gradient rows as they come in `results/gate_nested_grad_3tier.json` (first: d/dP[0], all fields, 6.4e-7).

**The cost of nesting that is NOT yet addressed: the apron.** With a 300 Mpc/h apron a tier's science region is (L - 600)^3 of its L^3 box:
6% of a 1 Gpc/h box, 34% of 2 Gpc/h, 61% of 4 Gpc/h. For r < 1 Gpc/h at the 512 tier the box must be 2.6 Gpc/h (e.g. 3 x 3 x 3 tiles of
C = 448: ~18 C = 512-equivalents instead of 8). Of the 300 Mpc/h, ~125 is the taper zone of the external IR fields; a taper-width
experiment is running.

## 17. TreePM, gradients along the tree, and the chaotic adjoint (2026-11-22, user: "experiment with using TreePM as an alternative to the 2x
mesh + pairs. Let gradients flow along the tree and manage runaway chaos by decomposing them and weighting them by their tree level")

### 17.1 A tree over the P3M correction on regular cells: fails, for a reason that holds for every split

Built: `hyppm/gravity/treepm.py` -- a two-level regular-cell tree for the short-range correction Delta_F: level 0 = the 27-cell block by the
direct P3M kernel (`p3m.make_p3m(..., cell=h)`: the cell decoupled from the cut), level 1 = every other cell within R as a centre-of-mass
monopole (+ quadrupole) with a first-order local expansion at the target cell, all dense cell-grid algebra (a scan over ~250 shifted grids),
so autodiff gives the exact gradient through P2M / M2L / L2P (gate `investigations/gate_treepm.py`: far-level VJP vs central differences
1e-6 .. 1e-10 in float64; near level vs brute force 2e-7). `level_weighted` scales each level's adjoint (stop-gradient blend).
**The far level is wrong by 70-180% of its own contribution**, and not by a bug: the correction kernel G = Delta_F / r decays far too fast
for cells of >= 1 dx. Unsoftened, the 1x mesh's error RINGS (+4.9 / -4.8 / +4.3% of Newton at 1.7 / 2.55 / 3.3 dx, period ~1.4 dx) -- a
sign change inside a 2 dx cell; softened (`SR_SOFT=r_s`, the HACC / Gadget construction) it is monotone, but

| r_s (cells) | Delta_F / F_N at 2 / 4 / 6 dx | below 1% beyond | G decay length at r = 2 r_s |
|---|---|---|---|
| 1.0 | -0.39 / -0.005 / 0 | 4.1 dx | 0.36 dx |
| 1.5 | -0.67 / -0.10 / -0.004 | 5.8 dx | 0.50 dx |
| 2.0 | -0.82 / -0.29 / -0.04 | 7.4 dx | 0.66 dx |
| 3.0 | -0.93 / -0.63 / -0.28 | 10.9 dx | 0.98 dx |

(tables `results/pp_pairforce_dx1.9531_soft{1.5,2.0,3.0}.json`). A split kernel's tail falls like exp(-r^2 / 4 r_s^2): its decay length
2 r_s^2 / r SHRINKS with distance, so the premise of a tree -- coarser nodes farther away -- does not hold for the split part; nodes must be
~r_s / 3 at every distance. With the mesh at the particle lattice r_s ~ the mean spacing, so such nodes hold several particles only inside
dense cores. (Gadget's TreePM works because its r_s ~ 1.25 mesh cells is many mean spacings in the regions where the tree is deep.)
Record of the physics side, unchanged: the softened split + pairs to 3-4 dx gives the same P / r / haloes as pairs to 2 dx (P3M doc 13).

### 17.2 Where the "runaway chaos" of the adjoint actually came from: state reconstruction, not the dynamics

At eps = 0.1 dx the exact adjoint had made HMC unusable (sec 14.3 / P3M doc 14). The reverse scan REBUILDS each step's earlier state from
the force recomputed at the rebuilt positions; with stiff pair forces in bound cores the rebuild error is amplified step by step. Measured
on the C = 128 tile (LH_PP = 0.1:2, 16 steps from a = 0.05; `gate_lc_p3m_hmc.py` sigma 1, L 10; `gw_grad_bands.py`):

| eps 0.1 dx, adjoint | HMC dH at step 1e-4 / 5e-4 / 1e-3 / 2e-3 (2 seeds) | gradient rerun-vs-rerun r at k 0.2-0.4 / 0.4-0.8 / 0.8-1.6 |
|---|---|---|
| exact, reconstructed states (no pair cache) | +0.6, +1.0 / +16, +12 / +26, +16 / +163, +112 | 0.850 / 0.693 / 0.567 |
| exact + LH_PP_CACHE (the forward's pair force; default since 2026-11-21) | +0.10, +0.08 / -1.4, -0.6 / +9.9, +6.8 / +38, +30 | 0.9998 / 0.9997 / 0.9997 |
| exact + LH_STATE_CACHE=1 (the exact start states, nothing rebuilt) | +0.07, +0.12 / -1.8, +0.7 / +8.4, +5.3 / +51, +40 | 0.9999 / 0.9998 / 0.9998 |

Without the cache the eps 0.1 gradient is dominated by amplified roundoff (two runs of the SAME computation correlate at 0.57 at high k);
with the pair cache it is reproducible to 3e-4 in every band, and the state cache agrees with it to 3e-4 (r 0.9997-1.0000): the pair cache
already removes essentially all of it. At eps 0.15 dx (production `LH_PP=1`) reruns now agree to < 1e-5 in every band (3.9e-3 without
the cache, 16.2). What is left at steps >= 1e-3 is the leapfrog on a genuinely stiff potential (a smaller step / a mass matrix), not a
corrupted gradient. `LH_STATE_CACHE=1` (opt-in, built 2026-11-22; the scan streams (x, pi) per step to pinned host, the reverse takes
them -- 2 x 12 n B per step; the slot is (B_k, APP, X, PI)) is the exact-trajectory adjoint; it measures equal to the pair cache.

### 17.3 Weighting the adjoint by level (the user's proposal): biased, and worse for HMC

`LH_PP_GW=w:r1:r2` (opt-in): the pair term decomposed by separation with a smooth partition of unity in r, the adjoint of the tight level
(r < r1, the bound-core pairs) scaled by w, smoothstep to exact at r2; the forward exact. At eps 0.1 dx with the pair cache:

| level weighting | HMC dH at step 1e-4 / 5e-4 / 1e-3 / 2e-3 | vs the exact gradient: r / amplitude at k 0.2-0.4 / 0.8-1.6 |
|---|---|---|
| exact | +0.10 / -1.4 / +9.9 / +38 | 1 / 1 |
| w 0.5, r < 0.5 -> 1 dx | +1.5, +3.3 / +11, +16 / +32, +27 / +59, +49 | 0.60 / 0.53, 0.26 / 0.11 |
| w 0, r < 0.5 -> 1 dx | +2.1, +4.0 / +14, +20 / +42, +37 / +79, +74 | -- |
| w 0.25, r < 1 -> 2 dx | +2.2, +3.9 / +15, +21 / +43, +38 / +85, +80 | -- |

The tight pairs carry most of the gradient's small-scale content; discounting them leaves a strongly biased surrogate whose energy error grows
in proportion to the step from the smallest step on -- worse than the exact adjoint everywhere. Same lesson as the softened adjoint (14.3).
Gradient flow per level is useful as a DIAGNOSTIC (where the gradient lives), not as a damping.

### 17.4 Where a tree DOES compress: inside dense cores (measured; kernel not built)

`investigations/dense_core_tree_model.py` (dx = 0.195 Mpc/h, z = 0 state, production table, targets of sampled cells, sources = their
27-cell block): sub-cells of side s, adjacent sub-cells summed directly, every other one as a monopole at its centre of mass evaluated at
the particle. Against the exact correction:

| sub-cell | force error (rms / exact), monopole | + quadrupole | work vs direct (monopole) |
|---|---|---|---|
| 0.5 dx, densest 8 cells (occupancy 36k) | 2.7% | 9.5% | 0.086 |
| **0.25 dx, densest 8** | **0.78%** | 0.92% | **0.081** |
| 0.125 dx, densest 8 | 0.56% | 0.096% | 0.33 |
| 0.25 dx, occupancy 14k / 5.7k / 1.4k / 195 (ranks 1e2 / 1e3 / 1e4 / 1e5) | 0.58 / 0.60 / 0.53 / 0.53% | -- | 0.15 / 0.18 / 0.22 / 0.45 |

At z = 0, 96% of the pair candidates sit in cells above occupancy ~140: a sub-cell tree applied to cells above a few hundred particles should
cut the pair work 3-5x at ~0.5% of the correction (a tuned kernel likely realises 2-3x of it) -- the high-resolution boxes' lever; at the
production spacing (~8 per cell) nothing. **Smoothness, measured** (`investigations/dense_core_tree_smooth.py`: one target moved continuously through a core of occupancy rank 50,
sub-cells 0.25 dx): the HARD switch makes the force error jump by 7.6e-3 of |F| at sub-cell crossings -- as large as the exact force's own
change per path step, a true discontinuity that HMC would see. A C^1 BLEND -- a source sub-cell at centre-of-mass separation d (in sub-cell
sides) counted b(d) direct + (1 - b) monopole, b a smoothstep from 1 at d = 1 to 0 at d = 2 -- gives error 0.48% (better than hard), the
largest step-to-step jump of the error 2.1e-4 (36x smaller, continuous at path resolution) at the SAME work (0.083 vs 0.081). Wider blends
(1.5-3, 2-4) are smoother still (1.3e-4, 8.4e-5) but less accurate (0.86-0.89%) and dearer (0.10-0.12). The blend weight is a smooth
function of the source centre of mass, so the scheme is differentiable everywhere and its gradient flows through the sub-cell moments to
every member. **Design to build** (not built): P3M tiles in cells above an occupancy threshold switch to the sub-cell scheme -- particles
Morton-sorted by sub-cell inside dense cells (`pp_list.build_sub`), per dense cell the 8^3 sub-cell (M, com) and their particle ranges; a
target tile loops the 27 source cells' sub-cells, accumulating b * direct over a sub-cell's range and (1 - b) * monopole; the VJP adds
d/dx_target directly and the source side through d com / d x_j = 1 / M (one cotangent per sub-cell, scattered to its members).

### 17.5 Verdict

TreePM as "an alternative to the 2x mesh + pairs" does not pay here: a regular tree cannot represent the split kernel at the mean spacing,
and where trees work (Gadget) the split is many spacings. The gradient-chaos problem the level weighting was meant for was mostly state
reconstruction, already fixed by the pair cache (now default); level weighting itself is a biased surrogate. The one place a tree pays is
the dense cores of very-high-resolution boxes (17.4), as an accelerator of the P3M near field.

**What sets the apron (2026-11-22, `nested_ic/run_taper.sh`: the 1-in-2 Gpc/h IC nesting gate at taper widths 4 / 6 / 8 / 12 coarse cells).**
Beyond ~94 Mpc/h from the inner faces the error profile is IDENTICAL for every taper width (psi / total: 2.1e-2 at 94-125, 7.8e-3 at
156-188, 1.2e-3 at 219-250, 1.4e-4 at 281-312; delta the same), and inside it only the first ~60 Mpc/h change. So at the IC level the
apron is the RANGE of the tier's own operators evaluated on its periodic frame (the band level's screened poles, to 120 Mpc/h at
k_s = 0.025; the BAO kernels, 200 Mpc/h), not the taper. The lever is a shorter-range band level: **`HYPPM_IC_IR_LEV=1`** (built,
opt-in; fits tag `..._l1`) puts the IR lattice ONE coif3 level below the coarse grid (8 dx instead of 16 dx) so that k_s can double at
the same k_s x h_ir -- `HYPPM_IC_IR_KS=0.05`: 11 poles screened 5 .. 60 Mpc/h, band fit errors 2.2e-4 (delta) / 2.7e-4 (phi) / 4.3e-5
(psi_2) dir-avg, the IR FFT 8x larger (still small: 128^3 for a 2 Gpc/h outer box). `nested.Nested(ir_lev=)` and the glue follow the
recipe's `levels_ir`. Its IC-vs-FFT gate and its apron profile are queued (`nested_ic/run_irlev.sh`).

**Nested model, refactor and more gates (2026-11-22).**
* The long band's glue now reads the parent's COARSE noise (`icc["glo"]`, the IC's own restricted noise on its W grid) instead of
  restricting the parent's fine noise again, and returns its cotangent through a second hook, `fftfree_ic_chunked.EXTRA["glo_ct"]`. Same
  maths (restrict(eps, n) = restrict(glo, n - lw)); cheaper; and everything the glue needs from the parent is then an array EVERY rank
  of a multi-process run already holds whole. Gradient re-gated on it, two tiers: 1.4e-7 / 8.9e-7 (all fields, P[0] / P[1]),
  2.9e-8 / 7.1e-7 (innermost field only). PASS.
* Three tiers, 128 -> 256 -> 512 (`NG_TIERS=3`, `results/gate_nested_grad_3tier.json`): d/dP[0], P[1], P[2] = 1.1e-7 / 6.7e-7 / 1.7e-6
  (all fields), 7.5e-8 / 2.8e-8 / 8.3e-6 (innermost field only). PASS (bound 1e-5): the chain of cross-tier cotangents and the external
  IR fields at the 256 tier (LB = 1) are exact.
* **Several processes: `Nested(..., grid=)` under `LH_DIST=1 LH_TRANSPORT=mpi`.** Every rank builds every tier, each tier's mosaic sharded
  over all ranks by the same process grid (`shard.BlockFrame`); a rank's parameters are its owned blocks (`param_shapes` /
  `param_origins`). With concentric boxes and an even grid a rank's block of a child lies inside its own block of the parent (asserted),
  so the wavelet glue is rank-local (`wavelet_params.WaveletParams` on the child's frame; only its 12-cell coefficient halo crosses
  ranks) and the long band is computed by every rank from the parent's whole coarse arrays -- no new communication. First run: 4 MPI
  ranks x 1 GPU inside the interactive allocation (`srun --overlap -n 4 --gpus-per-task=1`), two tiers of 2^3 tiles of C = 128
  (`tests/diffpm/nested_mp_check.py`); comparison with one process: below.

**The other interface: a 256-tier box nested in a 128-tier box (2026-11-22, `investigations/gate_nested_layout.py NL=256in128`; tier 0 =
128 per Gpc/h on 4 Gpc/h, tier 1 = 256 per Gpc/h on the centred 2 Gpc/h, 8 tiles of C = 256 each; reference = the ALL-256 box, 64 tiles,
by the file-based path; `results/gate_nested_layout_256in128.json`).** Absolute: tier 0 sigma(delta) 0.475, skewness +2.4, max 24 (a
7.8 Mpc/h mesh over a deep lightcone); tier 1 1.13, +7.9, 157.

| distance to the inner face (Mpc/h) | 188-250 | 250-375 | 375-500 | 500-625 | 625-750 | 875-1000 |
|---|---|---|---|---|---|---|
| tier 1 matter vs all-256, cell-level 1 - r | 1.8e-3 | 1.5e-4 | 3.9e-6 | 3.1e-7 | 1.1e-7 | 6.0e-8 |

| windowed, per k shell | 0.006-0.0125 | 0.0125-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.8 |
|---|---|---|---|---|---|---|---|---|
| apron 300 Mpc/h (30% of the box): P - 1 / 1 - r | +3.8e-4 / 1.4e-5 | -3e-5 / 2.5e-6 | -1.7e-4 / 3e-7 | -1.8e-4 / 3e-7 | -1.9e-4 / 9e-7 | -1.9e-4 / 2.3e-6 | -1.8e-4 / 5.6e-6 | -1.9e-4 / 1.4e-5 |
| apron 450 Mpc/h (14%): P - 1 / 1 - r | +1.3e-4 / 1.2e-6 | -1.7e-4 / 1e-7 | -2.1e-4 / 2e-8 | -2.1e-4 / 1e-8 | -2.1e-4 / 3e-8 | -2.1e-4 / 8e-8 | -2.1e-4 / 2e-7 | -2.1e-4 / 5e-7 |

Reading. The 256 tier nests in the 128 tier as the 512 tier nests in the 256 tier, with an apron about 1.5x wider in Mpc/h (the band
level's range scales with the cell: 1 - r <= 1e-5 beyond ~375 Mpc/h instead of ~300). The flat -2e-4 in power at every k is, I
believe, my normalisation (each field divided by its OWN mean -- the nested box's mean includes its apron -- so a ~1e-4 mean offset
appears as a constant power ratio); not verified, the script now needs the fix. Warm cost, two tiers (16 tiles of C = 256), one A100:
14.7 s forward / 24.8 s gradient (128-tier tiles are ~2x a 256- or 512-tier tile: their BAO kernels act on the fine grid).

**The IR lattice one level finer, `HYPPM_IC_IR_LEV=1 HYPPM_IC_IR_KS=0.05` (2026-11-22; `nested_ic/run_irlev.sh`).**

| | lev 2, k_s 0.025 (16 dx) | **lev 1, k_s 0.05 (8 dx)** |
|---|---|---|
| IC vs FFT (`gate_ic_ir.py`, 512^3): delta_L worst dP / 1 - r | 6.33e-4 / 4.7e-7 | **3.59e-4 / 4.2e-7** |
| ... psi_1 worst dP / 1 - r | 1.94e-4 / 5.8e-5 | **1.91e-4 / 5.6e-5** (the fine level's own floor at k = 0.61) |
| nested 1-in-2 Gpc/h, IC level, psi_1 error / total at 94-125 / 125-156 / 156-188 / 188-219 / 219-250 Mpc/h from the inner face | 2.1e-2 / 1.4e-2 / 7.8e-3 / 3.3e-3 / 1.2e-3 | 1.3e-2 / **8.1e-4** / 3.1e-4 / 6.7e-5 / 3.7e-5 |
| ... delta_L | 2.9e-3 / 1.1e-3 / 7.7e-4 / 4.5e-4 / 2.0e-4 | 9.6e-4 / 1.5e-4 / 6.5e-5 / 2.1e-5 / 4.0e-6 |
| ... psi_2 / its own rms | 1.9e-1 / 3.5e-2 / 8.1e-3 / 4.1e-3 / 2.5e-3 | 1.5e-1 / 9.4e-3 / 3.4e-3 / 5.1e-4 / 6.1e-5 |

Better on the periodic box's own accuracy (delta_L back at the no-IR level) AND the nested box reaches 1e-3 in psi_1 at ~125 Mpc/h from
its faces instead of ~235 Mpc/h: with the shorter band level the apron is now set by the 94 Mpc/h TAPER zone (12 coarse cells), so the
taper width matters again (a 6-cell run follows). Full-forward confirmation (needs an all-fine reference with the same operator) and the
three-tier run on it: `nested_ic/run_lev1.sh`. This is the candidate IR configuration for nested tiers.

**Several processes, gated (2026-11-22): 4 MPI ranks x 1 GPU vs ONE process (the other code path, on the CPU backend), two tiers of 2^3
tiles of C = 128, the same global parameters and cotangents (`tests/diffpm/nested_mp_check.py`, `results/gate_nested_mp_mp4_vs_one.json`),
rel rms of the assembled arrays:** tier-0 field 8.2e-6, tier-1 field 3.0e-5, gradient w.r.t. P[0] 3.3e-4, w.r.t. P[1] 8.6e-4 -- the
float32 run-to-run class of the multi-process gates (fields 7e-6 .. 2e-5, gradient 4e-4 .. 8e-4), here across GPU and CPU arithmetic as
well. The multi-rank nested model computes the same thing.

**The finer IR lattice through the FULL forward (`nested_ic/run_lev1.sh`; tier 0 = 256 tier 2 Gpc/h, tier 1 = 512 tier 1 Gpc/h,
`Nested(ir_lev=1, ks=0.05)`, taper 12 cells; all-fine reference rebuilt with the same operator; `results/gate_nested_model_lev1.json`).**

| distance to the inner face (Mpc/h) | 125-156 | 156-188 | 188-219 | 219-250 | 250-312 | 312-375 | 438-500 |
|---|---|---|---|---|---|---|---|
| cell-level 1 - r, IR lattice 16 dx (k_s 0.025) | 2.0e-3 (125-188) | | 1.3e-4 (188-250) | | 1.6e-5 | 5.6e-6 | 1.0e-6 |
| **IR lattice 8 dx (k_s 0.05)** | **6.8e-4** | 2.0e-4 | 8.2e-5 | 4.1e-5 | 1.6e-5 | 4.7e-6 | 1.0e-6 |

| windowed, per k shell (P - 1 / 1 - r), IR lattice 8 dx | 0.0125-0.025 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.8 | 0.8-1.2 | 1.2-1.61 |
|---|---|---|---|---|---|---|---|---|
| **apron 150 Mpc/h** (science = 26% of a 1 Gpc/h box) | -2e-5 / 1e-7 | -4e-5 / 3e-7 | -2e-5 / 1.1e-6 | -3e-5 / 3.1e-6 | -3e-5 / 7.8e-6 | -2e-5 / 2.0e-5 | -8e-6 / 4.7e-5 | -4e-5 / 9.3e-5 |
| apron 200 Mpc/h (16%) | -6e-5 / 5e-8 | -2e-5 / 1e-7 | -3e-5 / 4e-7 | -3e-5 / 1.2e-6 | -3e-5 / 2.9e-6 | -2e-5 / 7.5e-6 | -7e-6 / 1.7e-5 | -1e-5 / 3.4e-5 |
| apron 300 Mpc/h (3.9%) | +1e-4 / 2e-8 | -4e-6 / 3e-8 | -6e-6 / 1e-7 | -1e-5 / 3e-7 | -8e-6 / 7e-7 | -4e-7 / 1.7e-6 | +2e-5 / 3.9e-6 | +5e-5 / 7.8e-6 |

**With the 8 dx IR lattice a 150 Mpc/h apron passes the mixed-tier targets (P <= 2e-4, 1 - r <= 1e-5 at k <= 0.3) with room -- power
within 4e-5 at every k to the Nyquist frequency, 1 - r 3e-6 at k = 0.2-0.3 and 8e-6 at 0.3-0.5.** The apron halves (300 -> 150 Mpc/h):
the science share of a 2 Gpc/h box goes from 34% to 61%. (With the fields compared in units of the cosmic mean the flat -2e-4 power
offset of the earlier windowed tables is gone: it was my normalisation.) Beyond ~250 Mpc/h the profile is the same as before: there the
remaining difference is the dynamics on the periodic frame (the long-range windows, the taper zone), not the ICs. Cost unchanged
(10.6 / 20.6 s, 16 tiles of C = 256, one A100). **`Nested`'s default IR configuration is now `ir_lev=1, ks=0.05`.**

**Taper width with the 8 dx IR lattice, full forward (`NM_TAPER=6`, 47 Mpc/h instead of 94):** worse, not better. The zone near the faces
shrinks (1 - r 1.6e-3 at 94-125 Mpc/h instead of 7.6e-2) but the whole interior degrades (3.3e-5 at 250-312 and 7e-6 at the centre,
against 1.6e-5 and 1e-6), and k-resolved a 150 Mpc/h apron reads 1 - r 4.9e-6 / 1.2e-5 at k = 0.2-0.3 / 0.3-0.5 (taper 12: 3.1e-6 /
7.8e-6); a 100 Mpc/h apron misses the target (1.2e-5 at 0.2-0.3). A steeper taper is a larger spurious displacement gradient whose
gravity reaches inward. **Keep the 12-cell taper; the working apron for the 512 tier is 150 Mpc/h.**

**Nested model with the HEFT galaxy tracer (`Nested(tracer="heft")`: HEFT + potential FoG in redshift space on every tier;
`NG_TRACER=heft`, float64, CPU, two tiers, the nested defaults `ir_lev=1, ks=0.05`; `results/gate_nested_grad_heft.json`):** gradient vs
finite differences d/dP[0] 1.6e-7 (all fields) / 8.4e-9 (innermost field only), d/dP[1] 2.2e-8 / 1.1e-6. PASS. (Not yet looked at:
galaxy accuracy near a nested box's faces -- the apron for redshift-space fields; the 256 tier's HEFT / FoG values are per-spacing.)

**Three tiers in one process on ONE A100 (`NL=3tier`, 2026-11-22; `results/gate_nested_layout_3tier.json`, figures
`figures/nested_lightcone_3tier.png`, `figures/nested_lightcone_3tier_zoom.png`):** 128 tier 6 Gpc/h (768^3, 27 tiles of C = 256) >
256 tier 2 Gpc/h (512^3, 8 tiles) > 512 tier 1 Gpc/h (512^3, 8 tiles), `ir_lev=1, ks=0.05`, lightcone caches parked, `LH_IC_GSPLIT=1`
on every tier (without it the 128 tier's whole-grid BAO adjoint asks for 83 GiB: the first run died there). Warm forward 58.9 s,
forward + gradient 111.3 s for 43 tiles (1.37 / 2.6 s per tile: the tile sum plus the parked-cache traffic), build 1072 s, 18.5 GiB on
the device after the passes; gradient finite on all three parameter blocks. ABSOLUTE (z = 0 snapshot): sigma(delta) / skewness / max
delta = 0.380 / +2.10 / 30 at dx 7.81, 1.164 / +8.74 / 238 at 3.91, 2.530 / +21.5 / 683 at 1.95 -- the same numbers each tier gives as a
plain periodic box. This run has NO all-fine reference (it is a layout / cost / memory run); the accuracy statements are the two-tier
gates above. `Nested.masks(apron_mpc=)` takes one apron per tier. The CPU suite is 15 / 15 after today's engine edits; `cmap` was added
to hyperion (the project's colormaps need it; `environment/` updated).

**Production tile size, two tiers sharing one GPU (`NL=c512`, 2026-11-22; `results/gate_nested_layout_c512.json`):** ONE C = 512 tile
of the 256 tier (2 Gpc/h, B / G 8 / 8) and ONE C = 512 tile of the 512 tier (1 Gpc/h, 16 / 16) in the same process on one A100-80GB,
platform allocator, `LH_LCCACHE_PARK=auto`. `plan_mem` chose the RESIDENT layout for both (needs 51.3 and 57.9 GiB; the tiers run one
after the other, so the peaks do not add), 27.4 GiB stays on the device between passes. Warm forward 9.0 s, gradient pass 18.5 s for
the pair (gradient norms as in the C = 256 tiling: 2.76e-6 / 1.74e-7), build 759 s. Two tiers per GPU at the production tile size
therefore need no extra memory handling -- as long as the planner sees the other tier's resident caches (here it did not need to).

**The 256 tier nested in the 128 tier with the 8 dx IR lattice (`nested_ic/run_256lev1.sh`, all-256 reference rebuilt with the same
operator; `results/gate_nested_layout_256in128_lev1.json`):** cell-level 1 - r by distance to the inner face 1.3e-3 at 188-250 Mpc/h,
**4.2e-6 at 250-312**, 1.2e-6 at 312-375, 2.9e-7 at 438-500 (16 dx lattice: 3.9e-6 only at 375-500). Windowed, per k shell: apron
200 Mpc/h already reads |P - 1| <= 1e-5 at k 0.05-0.8 and 1 - r 7.4e-7 / 1.8e-6 at k 0.2-0.3 / 0.3-0.5 (+1.8e-4 in the lowest shell);
apron 300: P within 1.3e-5 everywhere, 1 - r <= 8e-7. The flat -2e-4 of the earlier table is gone with the corrected normalisation.
14.7 -> 15.0 / 23.6 s, unchanged cost. Here the apron IS the taper zone (12 coarse cells = 188 Mpc/h at this tier).
**Working aprons with `ir_lev=1, ks=0.05`: 150 Mpc/h at the 512 tier, 250 Mpc/h at the 256 tier** (were ~300 / ~400-450).

**The redshift-space tracer near a nested box's faces (2026-11-22; `nested_ic/run_heft.sh`, `Nested(tracer="heft")`, default HEFT
coefficients = redshift-space matter, `LH_FOG_ALPHA=0`; all-fine reference with the same settings; `results/gate_nested_model_lev1_heft.json`,
`..._heft_hole.json`).** This first run had the FoG switched off on a WRONG assumption of mine (that a nested box and the reference draw different FoG
numbers). They do not: `lc_heft_fog.fog_xi` hashes OBSERVER-relative lattice coordinates, and the boxes share the observer. The run
with the FoG on (default alpha 1.2; `run_heft3.sh`, `results/gate_nested_model_lev1_heft_fog.json`) follows the tables and reads the
same. (Tiers with different observers, or a tier whose offset is not a whole number of its cells from the observer, would need a look.)

| distance to the inner face (Mpc/h) | 125-156 | 156-188 | 188-219 | 219-250 | 250-312 | 312-375 | 375-438 | 438-500 |
|---|---|---|---|---|---|---|---|---|
| matter, cell-level 1 - r | 6.8e-4 | 2.0e-4 | 8.2e-5 | 4.1e-5 | 1.6e-5 | 4.7e-6 | 2.3e-6 | 1.0e-6 |
| tracer (redshift space) | 1.3e-3 | 3.7e-4 | 1.6e-4 | 7.9e-5 | 3.1e-5 | 1.1e-5 | 5.5e-6 | **6.3e-5** |

Windowed per k shell, tracer (P - 1 / 1 - r): apron 150 Mpc/h -1.1e-4 / 4.7e-6 at k 0.1-0.2, -7e-5 / 1.2e-5 at 0.2-0.3, -9e-5 / 2.6e-5
at 0.3-0.5; **apron 200 Mpc/h -1.0e-4 / 2.1e-6, -6.5e-5 / 5.2e-6, -8.5e-5 / 1.1e-5**; apron 250: 1.6e-6 / 3.2e-6 / 6.4e-6. The tracer's
1 - r is ~2-4x the matter's at every k (the RSD shift carries the velocity error as well): **the working apron for redshift-space
fields at the 512 tier is 200 Mpc/h** (matter: 150). Two things NOT explained, both below the 2e-4 power target:
(1) a flat -7e-5 .. -1e-4 power offset of the tracer at every k and every apron (matter: -2.5e-5). The nested box's mean is exactly 1
(a periodic bookkeeping box conserves its particles) where the true region's is 1.0000371 (tracer) / 1.0000090 (matter); whether that
accounts for the offset was not shown. (2) The innermost shell (438-500 Mpc/h from the faces = within ~60 Mpc/h of the OBSERVER) is
40x worse in the tracer than its neighbours while the matter there is at 1e-6. Cutting a 100 Mpc/h hole around the observer changes no
windowed number, so it is a small-volume effect; my reading -- the line of sight is ill-conditioned at r -> 0 -- is a guess, not tested.
Cost with the tracer: 12.4 / 21.8 s (16 tiles of C = 256, one GPU).

**With the potential FoG ON (alpha 1.2, D0 30; the HEFT default):** cell-level 1 - r 1.3e-3 / 3.6e-4 / 1.5e-4 / 7.7e-5 / 3.8e-5 / 1.3e-5
at 125-156 / ... / 312-375 Mpc/h (as without it); windowed 1 - r at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5: apron 150 5.2e-6 / 1.3e-5 / 2.9e-5,
**apron 200 2.8e-6 / 6.5e-6 / 1.4e-5**, apron 250 2.4e-6 / 4.7e-6 / 9.7e-6; power within 1.1e-4 at k >= 0.05 (the lowest shell, a handful
of modes of the window, +2e-4 .. +5e-4). The frozen draws agree between the nested box and the reference (a mismatch would be per cent).
The 200 Mpc/h redshift-space apron stands with the full default tracer; 12.7 / 21.5 s.

## 18. P3M pair kernel speed-up (2026-11-22, user: "Work on the 2-3x speed up of the pair kernel, speed forward and grad is the priority")

**DEFAULT since 2026-11-22 (user: "make this the default but document the change"): `PP_ACC2D=1 PP_DENSE_N=16 PP_DENSE_TILE=16x8
PP_MORTON=1 PP_PRUNE=2 PP_PRUNE_SB=8`.** Opt out (the original kernel): `PP_ACC2D=0 PP_DENSE_N=0 PP_MORTON=0 PP_PRUNE=0`. Not pinned per
run: every variant evaluates the SAME pairs with the same table and agrees with the original kernel to float32 summation order (rel 1e-7 ..
2e-6, forward and VJP, all states). Only the P3M option (`LH_PP=1`, opt-in, intended for small high-resolution crops near the origin) runs this
kernel; the mesh-only model never imports `hyppm/gravity/p3m.py` or `pp_list.py` (checked: a `LH_PP=0` build + forward leaves both
out of `sys.modules`), so it is unaffected.

Gates of the default change (`results/gate_pp_kernel_default.json`, `gate_pp_cache.py` harness, C = 128 at the production spacing, 16 steps,
LH_PP=1, full model): output / gradient new vs original 7.9e-6 / 5.8e-4, original vs its own rerun 8.0e-6 / 7.1e-4 (the run-to-run floor:
identical). Cost there: the first default had two stable sorts for the Morton order and was ~20% slower on this small, near-uniform tile;
`pp_list.build_sub` now uses ONE sort on the combined key (cell * 512 + Morton) whenever it fits int32 (nc^3 512 < 2^31; same permutation,
checked), and the quiet-node pair reads new 0.81 / 0.99 s vs original 0.82 / 1.02 s fwd / grad (a third pair under host load: 1.12 / 1.44).
Larger cell grids (C = 512 at dx 0.195: nc 324) keep the two sorts (+5 ms per call at 19M particles).

* `PP_ACC2D=1` -- accumulate the (TI, TJ) pair block in registers, one cross-lane reduction per i-tile instead of three per j-tile (x1.1-1.2).
* `PP_DENSE_N=16 PP_DENSE_TILE=16x8` -- cells with >= 16 particles get their own launch with 16 x 8 tiles on one warp (the light launch keeps
  8 x 4 and writes first; the dense launch writes into its output by aliasing). With ACC2D: x1.45-1.53 forward, x1.33-1.37 VJP on z = 0 / 0.5.
* `PP_MORTON=1` (Morton sub-cell order inside each cell, `pp_list.build_sub`, +5 ms per call at 19M particles) + `PP_PRUNE=2` (skip an
  (i-tile, j-block) pair whose bounding boxes are >= r_cut apart, on PRECOMPUTED boxes of aligned j-blocks and of super-blocks of
  `PP_PRUNE_SB=8` blocks; exact: the table is identically 0 beyond r_cut; dense launch only). `PP_PRUNE=1` = the same test on the loaded tile.

Kernel alone (`investigations/pp_kernel_opt_gate.py`, `pp_kernel_profile.py`, `pp_kernel_split.py`; `results/pp_kernel_opt_gate.json`), dx = 0.195 Mpc/h:

| state | original fwd / VJP | ACC2D + dense | + Morton + prune (16x8, SB 8) |
|---|---|---|---|
| z = 0 (161M particles, 36k in the densest cell) | 11.52 / 16.55 s | 7.51 / 12.10 (x1.53 / 1.37) | **5.57 / 8.94 (x2.07 / 1.85)** |
| a = 0.5 | 3.44 / 5.00 | 2.36 / 3.77 | 2.10 / 3.30 (x1.64 / 1.51) |
| near-uniform lattice (early steps, 24M) | 0.058 / 0.078 | 0.062 / 0.079 | 0.074 / 0.088 (x0.8-0.9) |
| production spacing z = 0 (dx 1.95) | 0.101 / 0.139 | 0.085 / 0.124 | 0.098 / 0.130 |

Why not more: in dense cores only 30-50% of the 27-block candidates are true neighbours (r < r_cut) -- the cores are centrally concentrated,
not uniform (uniform would be 15%) -- so pruning can remove at most 2-3x, and at z = 0 the dense launch is 5.24 of the 5.57 s (light cells
0.15 s). The remaining factor ~2 to the true-neighbour floor is pairs with r > r_cut inside near blocks and the block-box checks themselves.
Not pursued: Newton's third law (the PP_P3M_HALF atomics were already slower), a polynomial G (the 4 table reads are ~12% of the original).

End to end (`bench_hires_box.py HB_GRAD=1`, 50 Mpc/h box: C = 256, dx = 0.195, 32 steps to z = 0, LH_PP=1, 40 GB A100, warm, quiet node;
`results/bench_hires_box_c256_pp_np32_{base,opt,acc2d}.json`): base 20.1 / 50.5 s forward / forward + gradient; full set 14.9 / 38.5 s
(x1.35 / 1.31); ACC2D + dense alone 14.8-17.0 / 39.5 s. The C = 512 (100 Mpc/h) forward: 140.7 -> 108.6 s; its gradient does not fit a
40 GB GPU (either kernel; the planner warns). The end-to-end gain is below the z = 0 kernel's because early steps are near-uniform
(no dense cells: the dense path costs 10-20% there) and the mesh / IC parts are unchanged.

**Open, seen in every arm (pre-existing):** repeated identical forward(keep) + gradient calls on this box give |g| differing by 10-70%
(base 1.42e7 / 2.21e7 / 1.29e7) -- at dx = 0.195 to z = 0 with 32 steps the gradient is not reproducible even with the pair cache (which
made it reproducible to 3e-4 at the production spacing, 17.2). Not chased; measure before any HMC at this resolution.

Also fixed: `snapshot_overrides` IC-amplitude wrappers crashed the gradient (the reverse path passes eps=None).

### 14.4 Follow-up of the nested tracer gate: phantom tracer clumps from the tile window's wrap (2026-11-22 evening)

The two "not explained" items of the tracer gate above were followed up on saved fields (`investigations/nested_tracer_followup.py`,
`nested_tracer_sensitivity.py`; `results/gate_nested_tracer_followup.json`, `gate_nested_tracer_sensitivity.json`,
`gate_paint_nowrap_tilings.json`).

* **My guess "the line of sight is ill-conditioned at r -> 0" was wrong.** By distance to the observer the tracer agrees at 0-20 Mpc/h
  (1 - r 2e-6) and is bad at 20-45 (4e-4) and in a few other shells: the difference is a handful of compact clumps, not a region.
* **The forward is smooth there.** The same nested model run twice with the detail coefficients perturbed by 1e-5: tracer and matter
  differ by rel rms 2e-5 (1 - r 3e-10) with no outlier cell; an identical repeat gives 1e-5 (the float32 floor). Not chaos.
* **The clumps are in the REFERENCE, and they are the production painter's window wrap.** Along the line of sight through each bad
  cell the reference carries 50-90 extra tracer particles with no matter counterpart and nothing missing nearby; every such clump
  sits ~15 cells from a tile face. Reproduced without any nesting: the same 1 Gpc/h periodic box (512 tier, HEFT + potential FoG,
  B = 16, same noise) tiled 4^3 x C = 128 and 2^3 x C = 256 shows the SAME clumps displaced between the tilings by exactly 128 cells
  (e.g. 81 particles at z = 142 in one, z = 270 in the other; true position z = -18, i.e. 18 cells past a tile face). Mechanism: a
  tile deposits on its own periodic L = C + 2 B window; an owned particle whose redshift-space position (displacement + RSD + FoG)
  lies more than B = 16 cells = 31 Mpc/h outside the core wraps to the tile's opposite side and is folded in there -- a phantom clump
  160 / 288 / 544 cells (C = 128 / 256 / 512 at B = 16) from where it belongs. Size at B = 16 with the default potential FoG:
  25 clumps above 15 particles per Gpc^3 between the two tilings, ~1e-5 of the tracer mass, tiling-to-tiling 1 - r 6.9e-6 (cell level,
  whole box interior). Matter is unaffected (real-space displacements stay inside the buffer). The 2 x 2 x 2 buffer gates of
  2026-11-14 ("B = 16 as clean as B = 24") could not see it: a k-resolved ratio is blind to 1e-5 of the mass in a few cells.
* **`LH_PAINT_NOWRAP=1` (OPT-IN, default off, not pinned yet):** such a particle is not painted (stop-gradient weight mask in
  `heft_cen` / `heft_cen5`; the mixture-FoG satellite deposits are NOT covered). Same two tilings with it: clumps 25 -> 8 (the rest
  are deficits at the TRUE positions, where one tiling drops a particle the other keeps), cells differing by > 3: 35 -> 5, 1 - r
  6.9e-6 -> 4.5e-6; unpainted mass 1.2e-5 (C = 128) / 8.1e-6 (C = 256) of the tracer. It trades a misplaced clump for a missing one;
  the exact cures are a wider buffer or depositing the tracer on the tile's ghost-extended window (L + 2 G) -- not built. USER
  DECISION: whether to make it the default for new runs (it changes the tracer field at the 1e-3 rel-rms / 1e-6 (1 - r) level, so
  it would be pinned).
* Still open: the flat -4e-5 .. -8e-5 amplitude offset of the nested tracer inside the science region (matter: -1e-5 .. -4e-5),
  below the 2e-4 power target; least-squares slope in `gate_nested_tracer_followup.json`.

**Two tiers on a 40 GiB card:** each tier's memory planner sizes the tier as if alone on the device; two tiers of 8 C = 256 tiles
both chose "resident" on an A100-40GB (18.0 and 21.7 of 39.2 GiB) and the gradient ran out of memory. `Nested(park=True)` forces
`LH_LCCACHE_PARK=1` on every tier (exact; 23.9 / 33.1 s instead of 12.7 / 21.5 s for the HEFT pair). On the 80 GiB cards the tested
layouts fit resident. A planner that knows the other tiers' resident caches is not built.

CPU suite after the `LH_PAINT_NOWRAP` edit: 15 / 15. NOT done: the nested-vs-reference tracer gate with `LH_PAINT_NOWRAP=1` on both
sides (the clean redshift-space apron and whether the flat tracer offset survives). Its 1024^3 all-fine reference needs the 64 tiles'
caches parked on a 40 GiB card and was killed by the host memory limit of the shared interactive node (229 GiB, other sessions on it);
run `nested_ic/run_heft5.sh` on an 80 GiB card (resident caches, as the earlier references).

## 19. Small zooms and the seamless zoom (2026-11-22, user: "Use this full node to run small zoom in tests and work on the seamless zoom,
distribute between GPUs on the node")

**Small nested zooms, measured** (`investigations/zoom_small_gate.py`; one universe: parent white noise + detail coefficients over the whole
parent box; the reference = the fine tier over the WHOLE parent box with `wavelet.synthesize(eps_c, [d])` as a single-tier periodic box -- no
glue, the other code path; `results/zoom_small_*.json`). Parent 256 tier 1 Gpc/h (one C = 256 tile), child 512 tier, `ir_lev=1, ks=0.05`,
taper 12, one GPU per run:

| child | distance to the child's faces (Mpc/h) | 0-94 | 94-125 | 125-156 | 156-188 | 188-219 | 219-250 |
|---|---|---|---|---|---|---|---|
| 500 Mpc/h (C = 256) | cell-level 1 - r | **0.4-0.9** | 5.4e-2 | 4.6e-4 | 1.4e-4 | 6.5e-5 | 4.2e-5 |
| 250 Mpc/h (C = 128) | | **0.7-0.9** | 5.7e-2 | -- | | | |

Windowed (P - 1 / 1 - r), 500 Mpc/h child: apron 100 Mpc/h (science 16% of the child box) +6e-4 .. -2.7e-4 / 1.5e-5 at k 0.1-0.2, 3.7e-5 at
0.2-0.3 (misses the 1e-5 target); apron 150 Mpc/h (4%) 2.5e-6 / 7.9e-6 (passes, as the 1 Gpc/h child). The 250 Mpc/h child has NO valid
region. Cost 2.5 / 3.4 s fwd / grad (500 Mpc/h child + parent), 1.6 / 2.1 s (250 Mpc/h). **The zone where a child is wrong has a FIXED width,
~94-125 Mpc/h at the 512 tier, whatever the child's size: it is the 12-coarse-cell taper of the external long band (12 x 7.8 Mpc/h).** A
periodic child box needs its long band periodic on the box, so the band is tapered to zero at the faces; there the child misses the
large-scale displacement (several Mpc/h), and its cells decorrelate COMPLETELY (1 - r 0.9 is uncorrelated, not a small error). With the
current design a zoom's science region is its box minus ~100-150 Mpc/h at the 512 tier (proportionally less at finer tiers, if the taper stays
12 coarse cells), so zooms smaller than ~300-400 Mpc/h are all apron.

**The taper sets the zone, confirmed two ways.** (1) Taper 8 instead of 12 coarse cells (62 instead of 94 Mpc/h; `ZS_TAPER=8`,
`results/zoom_small_512in256_taper8.json`): the uncorrelated zone shrinks to 0-62 Mpc/h (1 - r 0.14 at 62-78, 6.9e-3 at 78-94, 9.8e-4 at
94-125), and on this SMALL box the windowed numbers improve -- apron 100 Mpc/h 1 - r 7.4e-6 / 2.0e-5 at k 0.1-0.2 / 0.2-0.3 (taper 12:
1.5e-5 / 3.7e-5), apron 75 now usable at the 1e-4 level (2.6e-5 / 5.6e-5) -- at a slightly worse far interior (5.2e-5 vs 4.2e-5 at 219-250
Mpc/h; the large-box taper-6 trade-off of 14.3). For small zooms a narrower taper is the better point of that trade. (2) The 256 tier
(`ZS_CFG=256in128`: 1 Gpc/h child in a 2 Gpc/h 128-tier parent, one C = 256 tile each): the bad zone reaches ~188 Mpc/h = 12 x 15.6 Mpc/h,
scaling with the tier's coarse cell; apron 200 Mpc/h 1 - r 9.6e-6 / 1.8e-5 at k 0.1-0.2 / 0.2-0.3, P within 1e-4 (2.8 / 3.6 s fwd / grad).

**What a seamless zoom needs (design, not built).** Every production tile is already OPEN (2LPT ghosts + the 2LPT long-range source from its
neighbours' deposits) and the mosaic is seamless at the 1e-5 level: a tile's dynamics depends only on (a) its IC window (noise in the window
+ halo), (b) the IC's long band (the global coarse stages), (c) the 2LPT long-range source of its neighbourhood. A zoom = the fine tier's
tiles over the zoom region ON THE PARENT'S PERIODIC PLANE at the fine spacing (not a periodic box of its own), with (a) the fine noise
synthesized on the windows only (parent noise + the zoom's details), (b) the long band computed on the parent's box from the parent's noise
(the wavelet identity makes it exact) and cropped WITHOUT a taper, (c) the 2LPT long-range source outside the zoom from the parent's coarse
2LPT fields. The machinery that holds a block of a global plane is `shard.BlockFrame` (the MPI tile runtime: a rank holds its block + halo,
the IC's global coarse stages and the long-range source are reduced over ranks); a zoom is one block whose "other ranks" are supplied by the
parent tier. Expected result: the zoom's cores equal the all-fine mosaic's at the tiling floor, the apron shrinking from ~100-150 Mpc/h to
the buffer (B = 16 cells = 31 Mpc/h at the 512 tier, outside the core anyway). **Tried first and NOT usable as is:** the engine's super-box
geometry (`LH_PAD`, dynamics on the active tiles of a padded periodic box) -- its open tile, its chunked FFT-free ICs and `LH_LR=lptbc` are
wired for the periodic plane only (asserts; `investigations/zoom_pad_gate.py` is the gate to run once that is extended).

### 14.5 The tracer window rule: NOWRAP default + pinned, and the ghost-extended deposit (2026-11-22 night)

User: "Make NOWRAP default and pin it, then build the ghost-extended deposit. Try a series of tilings to be sure it works flawlessly."

* **`LH_PAINT_NOWRAP=1` is the DEFAULT** (`make_lc_chunk`: a tracer particle outside the tile's deposit window gets weight 0) and is
  **pinned per run** as `paint_nowrap` (`pin_run`): a new run stamps 1; a run with saved state or an existing stamp from before the
  rule stamps 0 and keeps the wrapping window; a contradicting environment value is refused.
* **`LH_PAINT_EXT=1` (opt-in, pinned `paint_ext`): the ghost-extended tracer deposit.** HEFT with the potential FoG on the open tile:
  the tracer is deposited on Lg = L + 2 G (the tile's ghost-extended window: B + G cells past the core instead of B; 32 cells =
  62.5 Mpc/h at the 512 tier's 16 + 16) and the mosaic overlap-adds / cuts windows of that size for the tracer field only (its own
  per-axis index sets and slab plans; the cotangent window of the paint adjoint is Lg^3; the memory planner's shapes follow). Matter
  keeps the L window. NOWRAP applies at the extended window's edge. Not covered: the mixture FoG (its satellite deposits), the S3
  tracer, `LH_PAINT_LOCAL` (the extension is off there). The frame's halo must hold the wider window (`frame.axes` asserts).

**Gates** (`investigations/gate_paint_window_tilings.py`, `results/gate_paint_window_tilings_n512_*.json`; the same 1 Gpc/h periodic
box, 512 tier, HEFT + potential FoG alpha 1.2, B 16 / G 16, same noise, tiled 8^3 x C = 64, 4^3 x C = 128, 2^3 x C = 256):

| window rule | pair | clumps differing by > 15 particles | cells differing by > 3 | max cell difference | tracer cell 1 - r | unpainted mass |
|---|---|---|---|---|---|---|
| wrap (old) | 4 vs 2 | 26 | 36 | 9.1 | 5.5e-6 | 0 |
| NOWRAP, window L | 4 vs 2 | 8 | 5 | 4.4 | 4.5e-6 | 1.2e-5 / 8.1e-6 |
| **NOWRAP + EXT** | 4 vs 2 | **0** | **0** | 1.06 | 3.5e-6 | **0** (0.4 particles of 1.3e8: summation roundoff) |
| **NOWRAP + EXT** | 8 vs 4 | **0** | **0** | 1.30 | 5.1e-6 | 0 |
| **NOWRAP + EXT** | 8 vs 2 | **0** | **0** | 1.39 | 8.0e-6 | 0 |

With the extension the tracer's tiling-to-tiling difference is the MATTER's (matter 4 vs 2: rel rms 2.2e-3, 1 - r 2.5e-6, max 1.78;
tracer 2.7e-3, 3.5e-6, 1.06): what is left is the mosaic's ordinary seam error, not the deposit. k-resolved, tracer 4 vs 2: power
within 5e-5 at every k, 1 - r 5e-7 at k 0.2-0.3 (wrap: 1.4e-6). No particle reaches the extended edge in this box (zero unpainted).
The single C = 512 tile was NOT run (its forward does not fit the 40 GiB cards of this session's node).

* **Gradient:** float64 finite differences with the extension on (`tests/diffpm/test_cpu_suite.py grad_f64_heft`, `LH_PAINT_EXT=1`,
  C = 32, B 16 / G 16: the 96^3 tracer window wraps the 64^3 box more than once): 9.1e-9 (white) / 2.4e-6 (smooth). PASS.
* **Several processes** (the production multi-process gate, `bench_5gpc_mosaic.py BENCH_GATE=1`, 2 x 2 x 2 tiles of C = 128, B 16 /
  G 8, HEFT, extension on; 2 MPI ranks on a BLOCK frame (2, 1, 1) vs ONE process): galaxy 1.6e-5, matter 1.3e-5, noise gradient
  5.8e-4 -- the float32 class of every multi-process gate. Window L vs extended in one process: galaxy 1.5e-3 rel rms, matter 3.6e-6,
  noise gradient 2.1e-3 (the particles the L window drops).
* **Slab frame**, same gate: 2 MPI ranks vs one process galaxy 1.8e-5, matter 1.4e-5, noise gradient 6.7e-4.
* **The 256 tier** (B 8 / G 8, FoG 10 / 2.2; 1 Gpc/h box tiled 4^3 x C = 64 and 2^3 x C = 128; `..._n256_t256til4*_t256til2*.json`):
  wrap -- tracer cell 1 - r 1.38e-5, max cell difference 1.73; NOWRAP -- 1.27e-5, 1.83, 220 / 126 particles unpainted (1.3e-5 /
  7.5e-6); **NOWRAP + EXT -- 1.18e-5, 0.89, nothing unpainted.** No clump reaches 15 particles at this spacing (8x larger cells), so
  the wrap shows there as a larger worst cell and seam error rather than as counted clumps.
* **Pinning** checked on eight cases (new run / explicit values / run with saved state but no stamp / stamp from before the rule /
  stamped values / contradicting environment): new runs stamp `paint_nowrap` 1 (and `paint_ext` as requested), older runs stamp 0 / 0
  and keep the wrap, a contradicting `LH_PAINT_NOWRAP` / `LH_PAINT_EXT` is refused.
* NOT measured: the extension's cost and memory at C = 512 (the tracer window grows 544^3 -> 576^3, +19% cells on the tracer field and
  its cotangent only), the single C = 512 tile, the nested-vs-reference tracer gate with the extension (needs 80 GiB cards). The
  extension stays OPT-IN until those are in; the default for new runs is NOWRAP on the L window.
* CPU suite on the new default (NOWRAP on) after these edits: 15 / 15.

### 19.1 BUILT: the zoom as an active subset of the fine mosaic (`LH_ZOOM`, `LH_ZOOM_RING`; opt-in, 2026-11-22/23, user: "start building seamless zoom")

`LH_ZOOM=x0:x1,y0:y1,z0:z1` (tile indices; one range = all axes): the fine tier runs on the parent's WHOLE box (its plane), only the zoom's
tiles run the N-body, crossing and painting (forward and backward); every tile still runs its IC passes (the IC's global coarse stages --
the restricted noise, the coarse 2LPT source, the box means -- are sums over ALL tiles' passes) and, with `LH_ZOOM_RING=k`, the tiles
within k tiles of the zoom make the 2LPT long-range deposits (the rest are never read: a zoom tile's local Dirichlet solve reads the source
only inside its window -- asserted at build, with a buffer margin; the source's box mean is exactly 1, checked: [1. 1. 1.] per epoch).
The gradient is exact: outside tiles give zero window cotangents, their IC passes and the deposits' adjoints run as before. First version
of the ring filtered the tiles out of the IC too and was WRONG everywhere (1 - r 2e-2 deep inside: the long band lost the outside tiles'
coarse contributions) -- an IC subset needs those contributions from elsewhere (19.2).

Gate (`investigations/zoom_active_gate.py`; universe = zoom_small_gate.py's, 512 tier on the 1 Gpc/h box; `results/zoom_active_*.json`):

| zoom | vs the all-tile run (same tiling), rel rms by distance to the zoom's faces 0-8 / 8-16 / 16-31 / 31-62 / 62-125 Mpc/h | 1 - r vs the independent C = 256 reference (all-tile run's own) at 31-62 / 62-125 | gradient (cotangent >= 24 cells inside) rel / cos | fwd / grad (all-tile) |
|---|---|---|---|---|
| 500 Mpc/h, 2^3 tiles of C = 128 | 0.47 / 0.17 / 2.5e-2 / 4.1e-6 / 4.1e-6 (125-250: 4.3e-6) | 4.3e-6 (4.3e-6) / 1.9e-6 (1.9e-6) | (cotangent to the faces: 0.14 / 0.991 -- see below) | 17.2 / 20.4 s (28.9 / 29.2) |
| 250 Mpc/h, 2^3 tiles of C = 64 | 0.54 / 0.16 / 1.6e-2 / 3.8e-6 / 3.2e-6 | 4.6e-6 (4.6e-6) / 3.5e-6 (3.5e-6) | 1.5e-4 / 0.99999999 | 41.3 / 47.4 s (85.3 / 104.7) |
| ... + `LH_ZOOM_RING=2` (216 of 512 tiles deposit) | 0.54 / 0.16 / 1.6e-2 / 4.2e-6 / 3.7e-6 | 4.6e-6 / 3.5e-6 | 1.7e-4 / 0.99999999 | 35.4 / 39.7 s |

**Seamless: beyond 31 Mpc/h of its faces the zoom IS the fine mosaic (run-to-run floor 4e-6), the same distance from the faces at which a
nested periodic child box is completely uncorrelated (0.4-0.9, sec 19).** Inside 31 Mpc/h the Eulerian cells miss the particles the
outside tiles would move in (the zoom paints only its own) -- the B = 16-cell buffer, an apron of 31 Mpc/h instead of 94-150. The same
holds for the gradient: a cotangent within the buffer zone flows through outside tiles' dynamics in the all-tile run (0.14 / 0.991 when the
cotangent reached the faces); kept >= 24 cells inside, zoom and all-tile gradients agree at the gradient rerun floor.

**Cost, honestly: the IC is now the bottleneck.** Every tile of the plane still runs both IC passes at the fine spacing (C = 64: ~30 s of the
35 s). For small tiles the IC per tile costs about as much as the dynamics (C = 128: ~0.24 s IC + deposit vs ~0.21 s dynamics per tile).

### 19.2 Next (designed, not built): the outside tiles' IC contributions from the parent tier
What the outside tiles contribute is coarse only: (1) their pass-1 restriction of the noise to the W grid -- with a nested parent this is
the parent's noise restricted (the wavelet identity: exact, no fine work); (2) their pass-2 block of the coarse 2LPT source (g2) -- the
parent's own coarse 2LPT source restricted x 2^(3/2) (the nested glue's convention; 14.x: costs ~2e-5 of psi_2's rms in an interior); (3)
their share of the box means -- the parent box's. Then only the zoom + ring tiles run fine IC passes and the zoom costs ~(zoom + ring
tiles) x (IC + deposit) + zoom tiles x dynamics. Needs: `fftfree_ic_chunked` forward / forward_dev / adjoint taking EXTERNAL glo / g2 / mean
contributions for tiles not in its list (the adjoint returns their cotangents to the parent, as `IR_EXT["ct"]` does now), and
`nested.Nested` building a child as (parent box plane, zoom tiles, ring) instead of a periodic box with a tapered long band.

## 20. The graded full-sky lightcone "onion", forward only: R = 5 Gpc/h, 2048 -> 256 per Gpc/h (2026-11-23)

User: "Run a multi-stage job in the forward direction on a R = 5 Gpc sphere where up to R = .25 is 2048 / Gpc, then dropping in factors of
2 per chunk to be 256 / Gpc on the outside of the onion. benchmark this and ensure that the wavelet decomposition is held properly and
there are no seams or artifacts."

**Layout** (`investigations/onion_forward.py`, nested tier boxes of `hyppm/lightcone/nested.py`, all concentric on the observer; node:
4 x A100-40GB, 229 GiB host -- tiles are C = 256 everywhere, buffer = ghost = 31.25 Mpc/h in cells):

| tier | spacing | box | cells | tiles (C + B + G) | used for r (Mpc/h) | margin to its faces |
|---|---|---|---|---|---|---|
| 0 | 256 per Gpc/h (3.91) | 10 Gpc/h | 2560^3 | 1000 (256 + 8 + 8), 936 active (`LH_ACTIVE_R` 5100) | 1000 - 5000 | (root: periodic) |
| 1 | 512 (1.95) | 3 Gpc/h | 1536^3 | 216 (256 + 16 + 16) | 500 - 1000 | 500 |
| 2 | 1024 (0.98) | 1.5 Gpc/h | 1536^3 | 216 (256 + 32 + 32) | 250 - 500 | 250 |
| 3 | 2048 (0.49) | 0.75 Gpc/h | 1536^3 | 216 (256 + 64 + 64) | 0 - 250 | 125 |

Child IR configuration: the nested default at EVERY tier, `HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.05 HYPPM_IC_IR_LEV=1` -- the engine scales
`HYPPM_IC_IR_KS` with the spacing (k_s = KS x 1.953125 / dx), so one value is self-similar: k_s 0.05 / 0.1 / 0.2 at 512 / 1024 / 2048
on 8 dx lattices (k_s x lattice = 0.78 everywhere). **My first full run passed per-tier "physical" values (0.1 at 1024 and 2048 = k_s
0.2 / 0.4 on 7.8 Mpc/h lattices: the 2048 tier's split at its IR lattice's Nyquist) -- I had not read how the constant is defined.**
New kernel fits were built for the 1024 and 2048 tiers (~340 s each on the CPU; two-level ICs + IR level there).

**The stream.** One tier at a time, coarse to fine, in one process pmapping tiles over the 4 GPUs; every whole-box array lives on the
host. A child receives from its parent only (1) the parent's noise on the child's box = the scaling coefficients of the child's noise
(its 7 detail sub-bands are new unit noise), synthesised in 256^3 blocks by the window form of the transform; (2) the parent's coarse
noise and coarse 2LPT source (+ the parent's own external long-band fields, see the fix below); the hand-over is written to disk after
every tier's IC stage (`state_tier{i}.npz`), and `ON_START` / `ON_LOAD_STATE` restart from any tier.

**What had to change to run at this size (all opt-in, no default changed):**
* `LH_FWD_LEAN=1` (mosaic forward): no whole-box host arrays beyond the noise and ONE output -- the global radius / active masks and the
  delta_L cores are not built, with `LH_TRACER=none` the tracer output is the matter array, the accumulator is created on the host (it
  was made on GPU 0 first: 62.5 GiB), outputs stay on the host.
* `LH_ACTIVE_R=<Mpc/h>`: only the tile groups that come within R of the observer evolve (every tile still gives ICs and its 2LPT
  long-range deposit); particles of far tiles that never cross the light shell are counted, not asserted.
* `LH_IC_PARK=0` (existing switch) is REQUIRED above ~1024^3: the lite device mode parks every tile's IC windows in pinned host memory,
  ~11 whole-box fields (the 1536^3 root of the first mid-size run was OOM-killed at 212 GiB; without parking 51 GiB steady / 80 peak).
* `Nested(warm=False, crop_ir=16)`: no build-time warm-up pass; the child's long band is prolonged on its own box + 16 IR cells instead of
  the parent's whole box (bit-identical: rel 0.0 on all three fields in the pilot).
* **NOT solved: the root's BAO level.** At 2560^3 the 256 tier's separate BAO level works on the 1280^3 W grid as a job-global operator
  (`coarse_dist`): five 8.4 GiB output fields per device (42.6 GiB requested) and the same again resident on GPU 0 afterwards -- it fits
  no single GPU, 40 or 80 GiB. **This run's root tier therefore uses `HYPPM_IC_LEVELS=2` (no separate BAO level: the known 0.9% power
  error at k = 0.23 of that tier, sec 6).** The fix is engineering: per-output / host-resident (or sharded) W-grid fields.
* A 2048-tier tile pass needs ~27 GiB on GPU 0 with parking off, and every earlier tier strands ~1-3 GiB there (7.3 GiB after the root):
  the first full run lost its last tier to that. One tier per process (the restart files) is the clean form.

**DEFECT FOUND AND FIXED: nests of three or more tiers dropped the modes longer than the PARENT's box.** A child built its long band
from its parent's noise on the parent's periodic box; the modes longer than that box reach the parent only through ITS external long
band, so a grandchild never saw them. Signature (mid-size run, 2048-tier box of 500 Mpc/h in a 1 Gpc/h parent): the grandchild's
interior uniformly 0.5% low against its parent (mean ratio -5.1e-3, variance ratio 0.988) = the parent box's mean overdensity seen from
the grandparent (1.0049); the 1024 tier -7.8e-4 = the 512 box's (1.0007); the 512 tier (root parent) +3e-5. Fix
(`Nested._glue_fns`, `NESTED_CHAIN=1` default): L_child = L_parent (the parent's external fields, interpolated to the child's coarse
grid) + (S_child - S_parent) T * (parent noise) -- the second term has no k -> 0 part. Forward and gradient (the cotangent of the
parent's external fields is chained upward). Gates: gradient vs finite differences, three tiers, float64 (`NG_TIERS=3`): 5.9e-8 /
4.8e-9 / 4.3e-8 (all fields) and 1.9e-8 / 4.5e-8 / 1.2e-6 (innermost field) -- PASS; pilot (2048-tier box 250 Mpc/h), child vs parent
smoothed over 4 parent cells at 62-125 Mpc/h from the faces: 1.5e-2 / 1.7e-2 before, 4.4e-3 / 5.9e-3 after. The three-tier runs of
2026-11-22 had no reference and could not show it; the two-tier gates are unaffected (a root parent has no external band).

### 20.1 Results of the full run (2026-11-23; `results/onion_forward_full.json`, `results/onion_seam_k_full.json`, figures `figures/onion_full_composite.png`, `figures/onion_full_seams.png`)

**Benchmark** (first pass of each tier, so every number INCLUDES the compilation of that tier's box-size-dependent programs; 4 x A100-40GB,
one process; the root tier, then the 512 tier, in one process; the 1024 and 2048 tiers from the saved hand-over):

| tier | cells | tiles | noise (generate / synthesise + check) | IC stage (global coarse levels + pass 1) | tiles: ICs + N-body + crossing + painting | per tile | host peak | GPU 0 / others after |
|---|---|---|---|---|---|---|---|---|
| 0, 256 per Gpc/h | 2560^3 | 1000 (936 active) | 8 s | 237 s | 445 s | 0.44 s | 192 GiB | 7.3 / 0.9 GiB |
| 1, 512 | 1536^3 | 216 | 187 s | 126 s | 128 s | 0.59 s | (192) | 8.0 / 0.9 |
| 2, 1024 | 1536^3 | 216 | 160 s | 321 s | 174 s | 0.81 s | 102 GiB | 6.1 / 2.0 |
| 3, 2048 | 1536^3 | 216 | 152 s | 249 s | 307 s | 1.42 s | 119 GiB | 10.2 / 2.0 |

Sum of the engine's work: 1987 s = 33 min for 1648 tiles (2.8e10 fine cells, 1.1e11 particle-steps at 8 steps) on 4 GPUs; with the host
side (noise synthesis ~3 min per child tier, diagnostics 1.5-4 min per tier, tier builds ~6 min) the whole stream is ~65 min. With IC
windows regenerated (`LH_IC_PARK=0`) every tile's IC pass 2 runs three times (IC stage, long-range deposit, tile): the IC is more than
half of the tile cost. The mid-size layout (6 / 2 / 1 / 0.5 Gpc/h boxes, 408 tiles) ran in 28 min end to end.

**The wavelet decomposition holds.** Independent numpy analysis of each child's noise (filter definition, no engine code) against what
went in, max abs difference on unit noise: scaling coefficients (= the parent's noise on the child's box) 1.45e-6 / 1.45e-6 / 1.42e-6 at
the 512 / 1024 / 2048 tiers; detail sub-bands 1.1e-6 .. 1.8e-6 (float32 roundoff; pilot: whole boxes, full run: a slab crossing the
block boundaries). The blocked synthesis equals the periodic transform bit for bit (pilot: max abs 0.0). Every tier's noise is unit
white: sample std 1.0000 / 0.9997 / 1.0001 / 0.9997, excess kurtosis +0.0004 / -0.0022 / +0.0019 / -0.0017.

**Absolute checks** (lightcone matter, units of the mean; shells around the observer): tier 0 mean 1.0000 +- 1e-4 in every shell from
1000 to 5000 Mpc/h, sigma(delta) 1.03 -> 0.36 and skewness +6.7 -> +1.6 outward (growth along the lightcone, 3.9 Mpc/h cells); inner
shells sigma / skewness / max: 256 tier 1.3-1.4 / +9 / ~80-130; 512 tier 2.6-2.8 / +20 / 300-560; 1024 tier 4.5-5.0 / +33..40 /
870-1830; 2048 tier 7.0-8.6 / +40..55 / 1600-3500. Shell MEANS agree between tiers where they overlap: e.g. 62.5-125 Mpc/h 1.0379 /
1.0358 / 1.0345 / 1.0326 (256 / 512 / 1024 / 2048), 187.5-250: 0.9984 / 0.9983 / 0.9981 / 0.9971, 250-375: 0.9970 / 0.9965 / 0.9961.

**Seams, tiers 1 and 2: none inside the science regions.** Child block-averaged to its parent's cells vs the parent's own field, by
distance to the child's faces:

| | apron (1 - r > 1e-2) | plateau beyond it, smoothed sigma = 4 parent cells: 1 - r / mean ratio - 1 | sigma = 12 parent cells |
|---|---|---|---|
| 512 tier in the 256 root (box 3 Gpc/h, used to 500 Mpc/h from its faces) | 0 - 125 Mpc/h (190 at sigma 47 Mpc/h) | 2.0e-3 .. 2.1e-3 / <= 6e-4, flat from 125 Mpc/h to the centre (1500) | 2.8e-4 .. 3.0e-4 / <= 3e-5 |
| 1024 tier in the 512 tier (1.5 Gpc/h, used to 250) | 0 - 62 Mpc/h (94) | 1.8e-3 .. 2.5e-3 / <= 9e-4, flat from 62 Mpc/h to the centre (750) | 2.5e-4 .. 7.9e-4 / <= 9e-4 |

The plateau is the two tiers' different RESOLUTION, not a seam: k-resolved under a window that removes the apron
(`onion_seam_k.py`), child vs parent power / 1 - r: 512 vs 256: +1e-3 / 1.5e-4 at k 0.01-0.02, +1.9e-2 / 2.0e-3 at 0.04-0.08, +6.1e-2 /
7.0e-3 at 0.08-0.15, +22% / 2.8e-2 at 0.15-0.3; 1024 vs 512: +2e-3 / 5.6e-5, +2.8e-3 / 5.0e-4, +1.1e-2 / 1.7e-3, +4.2e-2 / 6.6e-3 --
the same curve in units of the parent's Nyquist frequency at both boundaries (the coarser tier's 8-step CIC PM loses that power; the
256 root here also lacks its BAO level). A composite therefore has no boundary ARTIFACT at r = 1000 and r = 500 Mpc/h, but its
small-scale power steps by the tiers' resolution there -- by design of a graded mesh.

**The 2048 tier: a second defect, in my chained glue, found by the seam check.** With the chain on, the 2048 tier agreed with its parent
only in its central 2 x 2 x 2 tiles: the outer two tile layers were off by 10-20% in density (a dipole pattern), 1 - r 0.1-0.7; shell
means 0.9812 / 1.0392 at 125-187 / 250-375 Mpc/h against the 1024 tier's 0.9989 / 0.9961. Identical with the split scale corrected (so
not that). Control, same tier with `NESTED_CHAIN=0`: apron 62-94 Mpc/h, 1 - r 5e-3 .. 7e-3 (sigma 4 Mpc/h) to the centre, shell means
0.9999 / 0.9983 -- clean. Comparing the two runs' long-band fields: delta equal to 3e-3 (the chain's algebra is right); the potential
differs by a CONSTANT of -1330 (Mpc/h)^2 over the box plus a gradient of 0.45 Mpc/h (the super-box bulk flow the non-chained glue
lacks, rms 0.1-0.2). The face taper multiplies the potential itself: phi x grad(taper) = 1330 / 23 Mpc/h = a ~58 Mpc/h displacement
spike in the taper zone, which throws the face particles across the outer tiles. **Fix (`NESTED_DEMEAN_PHI=1`, default): the box means
of the two potentials are removed before the taper** (a potential's constant is arbitrary; linear, so the gradient follows). The pilot
and the gradient gate could not see this: the pilot's boxes are too small for a large constant, and a gradient gate is self-consistent.
**Result with the fix (2048 tier rerun from the saved hand-over, chain on; `onion/full_demean`):** child vs parent smoothed over 4 parent
cells, by distance to its faces: 5.4e-2 at 62-94 Mpc/h, 5.4e-3 at 94-125, **3.5e-3 / 1.8e-3 / 1.7e-3 at 125-187 / 187-250 / 250-375**
(mean ratio +9e-4 / -2.5e-3 / -1e-4) -- better than the non-chained control (6.9e-3 / 5.2e-3 / 5.1e-3) at every distance, apron ~94 Mpc/h,
inside the 125 Mpc/h margin of its science sphere (r <= 250 Mpc/h). Shell means 0.9976 / 0.9957 at 125-187 / 187-250 Mpc/h (1024 tier:
0.9989 / 0.9981); sigma(delta) 7.2-8.6, skewness +44..56, max delta 1600-4600 at dx = 0.49 Mpc/h. 216 tiles in 308 s (1.43 s per tile on
4 GPUs), IC stage 304 s.

**Status at the end of the session.** The full onion ran end to end at the requested layout: tiers 0-2 as tabulated, tier 3 in its
final (chained + de-meaned) form. NOT done: (1) tiers 1 and 2 were run BEFORE the de-meaning fix (their checks pass; their aprons would
probably shrink with it -- rerun `ON_START=1 ON_LOAD_STATE=1`); (2) the three-tier gradient gate and the pilot were not rerun after the
de-meaning change (linear, autodiff: expected to pass); (3) the composite figure's innermost tier is the pre-fix run unless
`plot_onion.py` is pointed at `full_demean`; (4) warm (second-pass) timings; (5) the root's BAO level at 2560^3; (6) a 2048-tier
dynamics choice (this run: 8 steps from a = 0.1 at every tier; dx <= 1 should start at a = 0.05 with more steps, sec 16).
k-resolved, 2048 vs 1024 tier inside the window (apron removed): power / 1 - r -2.4e-3 / 2.5e-4 at k 0.04-0.08, -3.5e-3 / 5.4e-4 at
0.08-0.15, +9e-4 / 1.9e-3 at 0.15-0.3, +1.2e-2 / 7.7e-3 at 0.3-0.6, +6.1e-2 / 3.1e-2 at 0.6-1.2 (lowest shell 0.01-0.02, a handful of
modes of the window: -2.3e-2 / 2.6e-3). The final figures and `results/onion_forward_full.json` / `onion_seam_k_full.json` use the
corrected 2048 tier (the pre-fix run is kept in `onion/full_t3_prefix`, its record in `results/onion_forward_full_prefix_t3.json`).

### 20.2 Harness cost work of 2026-11-24: timing mode, async host assembly, tile size per tier, device-memory probe

All in the forward-only lean path (`LH_FWD_LEAN=1`, the onion); nothing here touches the inference / gradient path or a default outside it.

* **Timing mode** `onion_forward.py ON_TIMING=1 ON_REPS=2 LH_PROF=1` (+ `ON_TIMING_TAG`, `ON_TIMING_SAVE`): one tier per process from the saved
  hand-over states, nothing written to the run directory, the engine's section timers per pass -> `results/onion_timing_<layout>_tier<i><tag>.json`.
  Pass 1 is warm. "IC-free" = warm tile pass minus the tiles' IC windows (sections `icw.*` + `f.icwin`; in lean mode the windows are regenerated
  inside the pass, TWICE: once for the 2LPT long-range deposits, once for the tiles -- 42-50% of a warm pass, the largest remaining cost with ICs).
  Gate: the timing mode reproduces the production 2048 tier to 2e-7 in power, 4e-8 in 1 - r.
* **`LH_FWD_ASYNC=1` (default inside the lean no-tracer forward; `=0` restores the inline path).** The painted windows' device -> host transfer
  and the host overlap-add run behind the next groups' GPU work: transfers on 3 threads (`LH_FWD_ASYNC_XFER`), the overlap-add on ONE thread in
  group order, at most `LH_FWD_ASYNC_Q` = 4 groups in flight; the transfer thread owns the group output, so its device buffers are released
  there (a free behind a running transfer blocked the main thread 0.1 s per group). Inline, `f.plc_xfer` + `f.plc` were 36% (512 tier) to 49%
  (256 tier) of the warm IC-free pass with the GPUs idle. Gate `results/gate_fwd_async_assembly.json`: equal to the inline path at the
  forward's run-to-run floor (rel rms 5.6e-6 vs 4.6e-6 between two inline runs). Warm IC-free tile pass, 4 x A100-40GB, tiers 256 / 512 /
  1024 / 2048: 232 / 61 / 88 / 168 s -> 194 / 32 / 51 / 112 s; the R = 5 Gpc/h onion 0.61 -> 0.43 GPU-h.
* **Tile core per tier, `ON_C=c0,c1,...`** (tiles per axis stay even). Buffer + ghost are a fixed physical width, so a fine tier's window is
  mostly padding at C = 256 (2048 tier: 512^3 window = 8x the core). Gate `results/gate_onion_tilesize.json`: cores 192 / 256 / 384 give the
  same field (<= 8e-4 in power in the box's two lowest k bins, <= 1e-4 above k 0.011, 1 - r <= 6e-6). Warm pass WITH ICs at C = 384: 512 tier
  74.0 -> 57.2 s, 1024 tier 117.9 -> 79.5 s (IC-free 32 -> 28, 51 -> 42 s). The 2048 tier at C = 384 (640^3 windows) and a uniform 512 tier
  at C = 512 (576^3 windows) do NOT fit an A100-40GB (a 21.3 / 15.4 GiB request on GPU 0 fails in the N-body): 80 GB cards.
* **Device-memory probe `LH_FWD_MEMDBG=1`** (`jax.live_arrays()` per device before the first tile group's N-body). At C = 512 on a 2048^3 tier
  GPU 0 held 16.7 GiB vs 6.6 on the others: 4.0 GiB was the long-range source sum kept alive inside `PHI` (only the backward reads it) -- now
  dropped in the lean forward, and each group's potential windows after use (12.7 GiB). The remaining ~6 GiB excess on GPU 0 is the IC's
  coarse caches (`icc`, 734 arrays) that `ic_window` gathers from: open (they would have to live elsewhere to fit C = 512 on 40 GB).
* **Stale production fields**: the 512 and 1024 tiers' saved fields (`onion/full/tier{1,2}_matter.npy`) predate `NESTED_DEMEAN_PHI`; against
  the new runs they differ toward the faces (1 - r 4e-5 / 1.4e-2 at 64-192 cells from the face, 0.6 / 0.9 in the outer 64 cells) and agree in
  the interior (4e-6 / 9e-6). Regenerate them before any new use of those tiers' outer regions.
* **Uniform 512 in the harness** (`ON_LAYOUT=uni512`, one 512 tier on a 3 Gpc/h box, 216 tiles of 256; `LH_OBSZ` classes at 0 / 1.5 / 3 /
  4.5 Gpc/h from the observer): warm IC-free 4.86 / 4.91 / 4.51 / 3.75 GPU-s per Gpc^3 (the chunk-wise stop only bites beyond ~3 Gpc/h),
  integrated over the R = 5 Gpc/h sphere 0.61 GPU-h. The standalone C = 512 tile is 2.41 s per Gpc^3: the difference is the padding of
  256-cell tiles (320^3 window = 1.95x the core vs 1.42x) plus the long-range deposits / solves (f.lp + f.solve ~10 s of 33).
* **Not working: the 256 tier at C = 320** (8^3 tiles; less padding than 10^3 tiles of 256). The first long-range deposit fails in XLA
  ("Autotuning failed" on a transpose of the whole f32[640, 640, 640, 8] source array inside `plc_lc`): with this core the coarse-window
  scatter is compiled through a full-array transpose. Not investigated; the 256 tier stays at C = 256.
* **2026-11-26: on 80 GB cards run the lean forward on JAX's BFC pool (`LH_ALLOC=bfc`)**: the platform allocator was the whole harness overhead
  over the standalone tile (512-tile uniform layout IC-free 3.43 -> 2.50 GPU-s per Gpc^3; N-body section -30%). And `LH_FWD_ICW_CACHE_GIB=<GiB
  per GPU>` (opt-in) keeps the long-range pass's IC windows on the devices for the tile pass: -25% on a forward with ICs, gated at the run-to-run
  floor (`results/gate_fwd_icw_cache.json`). The 80 GB harness launchers set both.

### 20.3 Forward-cost items 1 and 2 (2026-11-26; user: "Try 1 and 2, gate and measure impact on accuracy and speed")

**Item 2, the 2LPT long-range source deposit (`make_lpt_coarse`), opt-in `LH_LP_COARSE`.** Per epoch the source was a fine CIC deposit of all
~1.6e8 tile particles (33 ms) plus a 14 Mpc/h Gaussian smoothing + restriction by 4 on the padded 640^3 fine grid (38 ms): 0.48 of a C = 512
tile's 2.45 s forward.
* `=1` (2^3-block particles: block-mean psi at the block centre, block-owned mass, 2x coarser grid): source 0.48 -> 0.05 s, tile -17%, but
  matter power -0.77% at k 0.05-0.1 / -0.69% at 0.1-0.2 vs the fine deposit (whole 1 Gpc/h periodic Quijote box). With the CIC second-moment
  fix (Gaussian narrowed by dx^2 / 4) still -0.48%: the block mean drops the displacement spread INSIDE a block, a smoothing growing with D^2
  that no fixed kernel removes. **FAILS, not usable.**
* `=2` (every particle deposited on the 2x coarser grid, Gaussian narrowed by the exact CIC(2 dx) - CIC(dx) second moment, dx^2 / 2 per axis,
  restriction by 2): **PASSES** -- vs the fine deposit |P - 1| <= 1.0e-4 at every k (largest at 0.05-0.1), 1 - r <= 1.2e-7; vs the Quijote
  truth unchanged (-0.025% / -0.93% / -2.76% at k 0.05-0.1 / 0.1-0.2 / 0.2-0.3 against -0.015% / -0.93% / -2.76%); FD gradient along smooth
  directions 1.75e-3 / 4.9e-4 vs 1.70e-3 / 5.0e-4 without (`results/gate_lc_grad_fd_smooth_lptbc_C256B16_4x4x1_G16_crosshermite_lpc{0,2}.json`).
  Speed, C = 512 tile, IC-free, BFC: forward-only 2.562 -> 2.199 s (-14%; source section 0.49 -> 0.22 s), forward + gradient 7.72 -> 7.24 s
  (-6%); the 1 Gpc/h uniform 512 run on 4 GPUs 5.66 -> 5.20 s forward, 9.34 -> 8.62 s gradient. Records `results/gate_lp_coarse.json`,
  `results/bench_lc_chunk512_full_noic_bfc_lpc{0,2}_fo{0,1}.json`. A ~1e-4 operator change (like the IC cascade): to become a default it
  should be pinned per run (`pm_order.json`), not yet done.

**Item 1, right-sized nested tiers (`onion_forward.py ON_LAYOUT=slim`, fine tiers 1280^3 = science radius + 128 cells instead of 1536^3,
`ON_C=256,320,320,320`).** Hollowing tiles inside the child's valid region gains nothing at these tile sizes (no tile core fits inside it), so
the gain is the box size. Gate = the same-code full-size chain (`ON_LAYOUT=full`, C 384, BFC, IC-window cache, one tier per process,
`onion/fullref`), `investigations/onion_slim_gate.py` (`SLIM_REF=fullref` -> `results/gate_onion_slim_fullref.json`). TRAP found on the way:
`gen_normal` seeds its slabs by the box size, so a right-sized tier draws a DIFFERENT small-scale (wavelet detail) realisation -- equal power,
phases decorrelated above k ~ 0.2 everywhere; `ON_DETAIL_N=1536` draws the full-size box's details and crops the centre (gate runs use it).
* 512 tier: PASS -- 1 - r <= 9e-6 in every shell inside r_sci (raw cells), k-resolved on the inscribed cube |P - 1| <= 4e-5, 1 - r <= 5e-6.
* 1024 tier: PASS -- 1 - r 3-7e-5 inside 375 Mpc/h, 2e-4 in the outermost science shell (375-500), k-resolved |P - 1| <= 2e-5, 1 - r <= 6e-5.
* 2048 tier: FAILS at a 62.5 Mpc/h margin -- 1 - r 7.9e-3 at the centre rising to 6.5e-2 at r_sci (raw cells), k-resolved |P - 1| <= 1.1e-3,
  1 - r 9e-5 at k < 0.12 rising to 5.4e-3 at k ~ 1 and 8e-2 at k ~ 5: a ~1e-4 large-scale change amplified by the fully nonlinear 0.49 Mpc/h
  dynamics, and growing toward the faces -- the 2048 tier needs more margin than the dx-scaled apron; keep it at 1536^3 (or test 1408^3).
* Speed, same node, same code, warm pass IC-free (with ICs): 512 tier 19.0 -> 12.2 s (30.4 -> 21.0), 1024 tier 26.8 -> 17.8 s (46.8 -> 29.3),
  2048 tier 49.7 -> 33.5 s (102.2 -> 71.5). Nested light cone IC-free, root 59.7 s (BFC, C 320): full 0.172 GPU-h -> tiers 1-2 right-sized
  0.155 GPU-h (-10%, gated) -> all three 0.137 GPU-h (-20%, the 2048 tier not gated). Note the spread between timing sources: the same tiers in
  batch timing-mode jobs (`onion_timing_full_tier*_80gb_bfc_c384.json`) read 23.5 / 36.5 / 74.6 s IC-free vs 19.0 / 26.8 / 49.7 here.

**Adopted for the large forward runs (user, 2026-11-26: "Make the COARSE=2 the default for these large runs and right-size 512-1024").**
`onion_forward.py` sets `LH_LP_COARSE=2` in every tier (`ON_LP_COARSE=0` restores the fine deposit; not a global engine default, not pinned) and
`ON_LAYOUT=graded` = the 512 / 1024 tiers at 1280^3 (C 320), the 2048 tier at 1536^3 (C 384). New options: `ON_CELLS` (a tier's box in cells),
per-tier `ON_DETAIL_N`, `ON_EPS_CHILD_N` (a larger centred noise hand-over, so one parent serves children of several sizes), `ON_STOP_AFTER`
(one tier per process: the BFC pool of a finished tier is not returned -- the next tier OOMed in the same process).
* **2048-tier margin.** 1792^3 (the intended reference) and 1408^3 do not run: the 2048 tier's global coarse IC stage (`coarse_dist`) asks for one
  140.8 / 76.4 GiB allocation at those box sizes (1280 / 1536 run). Against 1536^3 (125 Mpc/h margin) the 1280^3 box (62.5) reads, inside the
  science radius: large scales |P - 1| <= 9e-4 and 1 - r <= 1.4e-4 at k < 0.2, phases 2e-3 / 5e-3 / 1.4e-2 at k ~ 0.7 / 1.1 / 1.9, real-space
  1 - r 8e-3 at the centre (`results/gate_onion_margin2048.json`). The large-scale difference is the 1024 tier's level (~1e-4); the small-scale
  part is that ~1e-4 amplified by the 0.49 Mpc/h nonlinear dynamics. With no wider reference that runs, 1536^3 stays the 2048 tier's box.
* **Graded nested light cone (warm, IC-free, 4 x A100-80GB):** tiers 512 / 1024 / 2048 = 11.0 / 16.0 / 46.1 s (with ICs 19.6 / 27.1 / 95.2 s),
  root 59.7 s -> **0.148 GPU-h** (same-code full layout 0.172; the root's coarse-deposit time not re-measured).
* **Uniform 512 light cone, ours with the coarse deposit (production C = 512 tile, forward-only, IC-free, BFC, all classes measured: 2.28 / 2.28 /
  2.09 / 1.60 / 1.43 / 1.24 / 1.07 s at 0 / 0.5 / 1 / 2 / 3 / 4 / 4.5 Gpc/h):** 720 tiles = **0.269 GPU-h, 1.72x faster than DISCO-DJ's real run
  (0.462 GPU-h)**; pmwd 1.16, JaxPM 7.49 GPU-h (real runs, BFC). Figure `code-comp/codes_Tk_rk_matched_times_combined`.

### 20.4 Performance items 1-5 of 2026-11-26 (user: "Work next on performance, 1-5, optimize where you can and document work and results")

1. **Timing protocol** (`slurm/onion_bench_protocol.sbatch`): one tier per debug job, timing mode, THREE passes (median of the two warm), BFC + IC-window
   cache + coarse source, GPU clocks / power limit / CPU model logged. Two jobs on different nodes (nid008393 / 8397) and this interactive node agree:
   graded 512 tier, N-body section 8.8 s in all three; whole pass with ICs 18.9 / 21.1 / 19.6 s (the spread is the IC-window section, 7.9 / 10.0 /
   8.6 s -- host-side). Warm passes within a run agree to 0.3% (root: 59.9 / 59.9, 51.4 / 51.6 s IC-free). The 26%-slower record of the morning
   (`onion_timing_full_tier1_80gb_bfc_c384.json`, N-body 16.7 vs 13.2 s for the same configuration) was one slow job, not a batch-vs-interactive
   effect. Rule: quote numbers from >= 2 jobs on different nodes, report the median and the spread, never a single batch record.
2. **IC windows only for N-body tiles** -- not worth it for the onion: only the root has tiles that feed the long range without running N-body
   (16 of 250 groups, 6%); the fine tiers have none. The IC windows of ACTIVE tiles remain the largest cost of a forward with ICs (root 120 of
   178 s); the IC-window cache budget is the lever there: `LH_FWD_ICW_CACHE_GIB` 30 -> 45 at the root: 177.6 -> 162.6 s with ICs (-8%; IC-window
   section 125 -> 95 s, but 16 s of async-queue waits appear); 60 GiB OOMs (a 7.8 GiB allocation). Use 45 at the root on 80 GB cards.
3. **Root tier re-timed** (graded, C 320, BFC, three passes): coarse long-range source (`LH_LP_COARSE=2`, the large-run default) IC-free 59.9 ->
   51.5 s (-14%; source section 17.8 -> 9.4 s). Nested light cone with it: **0.139 GPU-h** (tiers 51.5 / 11.0 / 16.0 / 46.1 s x 4 GPUs).
4. **Multi-node, tier-parallel** (`slurm/onion_multinode.sbatch`): a tier needs only its parent's IC-stage hand-over, never the parent's N-body,
   so one IC chain (tiers 0..3, IC stages + hand-overs, `ON_START=4`) is followed by the four tiers' N-body passes CONCURRENTLY, one node each:
   wall time = IC chain + the slowest tier (the root) instead of the sum; GPU-h unchanged. Submitted (4 nodes); result below when it runs.
   Not attempted: one tier over several nodes (the onion's host-side noise / synthesis is whole-box per process; the MPI pieces of sec 14 are not
   wired into the onion driver).
5. **N-body section kernels** -- no worthwhile fusion: XLA runs 88% of the chunk forward's GPU time as one CUDA graph (command buffer), so launch
   overhead is gone; a gather + kick fusion saves one read / write of 1.6e8 x 3 floats per step, ~1% of the 1.85 s section. Not built.

### 20.5 External light-cone accuracy test against AbacusSummit (started 2026-11-27; IN PROGRESS)

Every light-cone accuracy statement so far is a self-comparison (tier vs tier, path vs path) or a z = 0 snapshot against Quijote. The external
reference: **AbacusSummit base c000 ph000's own light cone** (`/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/
lightcones/heal`, 1544 files): `LightCone<k>_heal_Step<NNNN>.asdf` = the NESTED HEALPix pixel (Nside 16384; verified: 98% of a shell's pixels lie
in the + octant as nested, 25% as ring; blosc-compressed -> read with the LagrangianCA env, abacusutils 2.1.2) of every particle crossing the light
cone in that step, i.e. one radial shell per step ending at `CoordinateDistanceHMpc`; LightCone0 = observer at (-990, -990, -990) in the 2 Gpc/h
box (the primary octant; LightCone1/2 are the replicas at -2990). Inputs already on disk: Abacus's own ICs (`ic/.../ic_dens_N{1152,2048}.asdf`), the
harness's 1024^3 linear field with its CB normalisation (`quijote_hr_matched/abacus2gcb`, dx 1.95 = our 512 tier), and the c000 CAMB table
(`diffpm/data/pk_abacus_c000_camb_cb.npz`).

Plan: (1) truth maps -- `investigations/abacus_lc_truth.py` (job 62103681): every LightCone0 step with r <= 2000 Mpc/h degraded to Nside 256 with
its shell bounds -> `hyppm_runs/abacus_lc_truth/`; (2) ours -- the uniform-512 light cone of the same box from Abacus's own phases (whitened
1024^3 noise as in `zoom_suite.py prep`, the box rolled so the observer sits where the mosaic puts it, c000 cosmology via HYPPM_COSMO_PARAMS +
HYPPM_PK_TABLE), painted into the same shells and pixels; then the nested (graded) light cone for the inner shells; (3) per shell (and by z): the
angular power C_ell and cross-correlation r_ell of the density contrast maps on the octant (same mask, ell <-> k = (ell + 1/2) / r), plus the
absolute shell counts (mean density, sigma, skewness) -- the absolute check of CLAUDE.md before any ratio.

### 20.6 IC stage on separate GPUs / nodes ("IC server"): feasibility (2026-11-27; user: "explore how the IC stage can be shared across GPUs, such
that 1 GPU or node can host the ICs and pass them to the forward nodes and take gradients backward, so memory is distributed")

**The interface exists and is exact.** `ic_stage(eps)` -> (windows, coarse cache); `forward(eps, ic=...)` + `grad_through(..., ic_adjoint=False)`
-> the cotangents of the IC windows AND of the coarse IC fields the long range reads; `ic_adjoint(eps, gW, cache, extra=, raw=True)` -> d/d eps.
Two fixes made it usable by a separate IC process: the exported `ic_adjoint` now takes the coarse cotangents (`extra`; dropping them loses the
long range's IC path) and builds the IC model on first use (`_icm()`; an adjoint-only caller had no model). Probe
`investigations/ic_role_split_probe.py` (roles in separate processes, host arrays as the stand-in for the network): split gradient vs the combined
one 1.45e-4 relative = the combined gradient's own run-to-run floor 1.49e-4 (`results/gate_ic_role_split.json`).

**Measured, C = 256 tile at 512 per Gpc/h, one A100 per role (BFC peaks, warm):**
| role | device peak | time |
|---|---|---|
| combined (IC + N-body, forward + gradient) | 10.84 GiB | 1.96 s |
| IC forward (global coarse stages + windows) | 7.22 GiB | 0.19 s |
| N-body forward + gradient without the IC | 10.44 GiB | 1.14 s (3.34 s with the windows uploaded from host numpy each call) |
| IC adjoint | 7.70 GiB | 0.63 s |
Exchanged per tile: windows 0.83 GiB to the N-body side, cotangents 0.82 GiB back (C = 512: ~6.5 GiB each way).

**What it buys and what it does not:**
* **Device memory of the N-body GPUs: almost nothing at production sizes.** The N-body gradient IS the peak: 10.44 of 10.84 GiB at C = 256; at
  C = 512 the IC-free tile already peaks at 53.5 GiB vs 52.8 GiB for the full model (since the IC cascade the IC pass-2 VJP is no longer the peak).
* **"One GPU serves a node" does not hold: the IC is ~40% of the gradient work** (0.82 of 1.96 s at C = 256; in the lean forward with ICs the IC
  windows are 2/3 of the root's pass). A balanced split needs ~0.7 IC GPU per N-body GPU, i.e. the IC must stay distributed.
* **What it does buy:** (1) HOST memory -- the whole-box noise and coarse fields live only on the IC ranks (the root of the onion holds 62.5 GiB of
  noise + 190-220 GiB host per process today; an N-body rank would need only its windows); (2) pipelining -- IC of group i + 1 overlaps the N-body of
  group i on different devices (wall time max instead of sum; GPU-h unchanged); (3) a different device type for the IC (CPU nodes could not keep up:
  0.8 s of A100 per C = 256 tile). Bandwidth is not a limit: 0.8 GiB per 2 s per GPU, inside NVLink and Slingshot (~3 GB/s per GPU).
* **Not built:** the transport (mpi4py host-staged sends of windows / cotangents between rank groups) and an IC-rank decomposition that owns
  noise slabs. Recommended only where host memory binds (the 256 tier's whole-box noise) or for overlap; not as a device-memory fix.

## 21. Light-cone octree with block ownership: memory division and gradient flow (design 2026-11-27; user: "Consider creatively what would
make the most sense for the division of memory and gradient flow between GPUs from ICs to density (and later galaxies), take inspiration from
attention mechanisms and tree codes / AMR" -> "document this and begin prototyping")

**Facts it rests on (measured, secs 20.2-20.6):** the device peak is the N-body gradient (53 GiB at C = 512), not the IC; the IC is ~40% of the
work (an IC server would need ~0.7 GPU per N-body GPU and 0.8 GiB per C = 256 tile each way); the only whole-box arrays are the noise and the
coarse IC fields (root: 62.5 GiB noise, 190-220 GiB host per process); a tile depends on its fine window (core + buffer + ghosts), small global
coarse fields, its neighbours' 2LPT source (one exchange, before stepping) and a painting halo; the onion evolves ~2.35e10 cells where the light
cone at the same resolution radii needs ~1.0e10 (fine tiers 4.3 / 4.3 / 6.5x their needed shell volume, the root 1.8x at 1.25 Gpc/h tile
granularity).

**Principle -- hierarchical sparse attention = FMM up / down passes:** a tile attends to (i) its 26 neighbours at its own level (local window:
IC window halos, 2LPT source shell, painting halo), (ii) its parent chain (global tokens: the long band, the parent's noise as its scaling
coefficients), (iii) coarse interaction lists for the far field. Data flows down (parent -> child), summaries up (child -> parent: restricted
sources); the gradient is the exact transpose (cotangents up, coarse cotangents down). Memory rule: REPLICATE the small coarse levels (8x smaller
per level), PARTITION the fine levels by ownership -- no fine whole-box array anywhere.

**Design:** (1) one octree of equal-size blocks (e.g. 256^3 + halo) at 256 .. 2048 per Gpc/h, refined by distance from the observer (AMR along the
light cone), replacing nested periodic boxes and per-tier tiles; equal blocks = equal work. (2) Refinement interfaces = the seamless zoom (an active
subset of the parent's mosaic, `LH_ZOOM`, gated exact beyond the 31 Mpc/h buffer) instead of periodic children with aprons. (3) Noise owned per block:
each block's wavelet details (and the root's noise) are generated ON DEMAND from a counter-based RNG keyed by (seed, level, block) -- any window is
reproducible anywhere, nothing whole-box is stored, and the noise gradient lands on the owner. (4) The IC is computed where it is consumed (no IC
server); IC windows are recomputed in the backward (FlashAttention-style: 0.19 / 0.63 s per C = 256 tile vs storing 0.8 GiB); only N-body
checkpoints are kept. (5) Blocks on a Morton curve, cost-weighted partition over GPUs (the light-cone stop makes far blocks cheaper, finer levels
dearer); per GPU a double-buffered pipeline (next block's IC + halo messages overlap the current N-body: ring-attention style); the long-range 2LPT
exchange becomes the 26-neighbour coarse-shell message + replicated coarse levels. (6) Galaxies: tracer layers block-local with a halo (the buffer
covers the FoG); outputs reduced into light-cone pixels (HEALPix shells); a map likelihood's gradient scatters back to the painting blocks.

**Order of work:** (1) block-owned noise [prototype started, 21.1]; (2) the seamless zoom generalised to several levels as the refinement primitive,
gated against the 1536^3 2048 tier; (3) the octree layout + cost-weighted Morton placement (the ~2x); (4) neighbour messages for the long range +
the pipeline; (5) tracers + light-cone pixel output, validated against the Abacus light cone (sec 20.5). Risks: the IC multilevel across mixed-level
neighbours on a refinement surface (the one-level zoom gate exists, several levels untested); the 2048-tier dynamics amplify interface errors at small
scales (sec 20.3), so interface gates must be tight.

### 21.1 Step 1, block-owned noise: prototype (2026-11-27)

`hyppm/ic/block_noise.py` `BlockNoise(shape, block, seed, stream, lead=(), impl=, cache_blocks=)`: the noise of a periodic box defined block by
block, block (i, j, k) = `jax.random.normal` of the counter-based key fold_in(key(seed), stream, i, j, k); `window(lo, size)` assembles any periodic
window from the blocks it touches (on the current default device), with a per-device LRU of generated blocks. Wired into the IC FORWARD:
`fftfree_ic_chunked.nwin` cuts every pass-1 / pass-2 / regenerated noise window from a `BlockNoise` on the device that consumes it (an array still
goes through the old gather); the mosaic's `unfold` passes it through (single-process frames only); the IC adjoint refuses it (forward only so far).
* `results/gate_block_noise.json` -- PASS: 512^3 box from 128^3 blocks: mean 5e-5, std 0.99996, skew 1.5e-4, excess kurtosis 3.5e-4, neighbouring
  blocks correlated at -6e-4, white spectrum (k-binned P / mean 0.99-1.00 above the lowest two shells, which hold tens of modes); 24 random windows
  (wrapping, straddling) equal the assembled box BIT FOR BIT; the same window on two GPUs bit-identical.
* `results/gate_block_noise_engine.json` -- PASS: the C = 256 tile forward fed `BlockNoise` vs the same noise as a whole-box array: rel rms 3.6e-6
  (the forward's run-to-run floor).
* Cost: a C = 512 IC window (706^3, 1.31 GiB) takes ~0.5 s to generate from 27 blocks of 256^3 on an A100 (threefry 0.53, rbg 0.62, unsafe_rbg 0.48 s:
  the PRNG is not the limit) vs 0.10 s to upload from pageable host memory -- on-demand generation trades host memory (the 62.5 GiB root noise)
  for ~0.4 s per window; the block cache makes a sweep generate each block about once (the root: 1000 blocks x ~19 ms ~ 5 s per GPU per pass).
  Engine timings of this round are NOT usable: another session's 4-GPU job (cosmo3_muse jhmc) shared the node.
* Next: the gradient (d/d eps accumulated per block, owned), the onion driver on `BlockNoise` (root + per-tier detail streams via `lead=(7,)`,
  replacing the host-side whole-box noise and blocked synthesis), multi-process ownership (each rank its Morton segment of blocks), timing on a
  clean node by the protocol of 20.4.
* **Gradient (same day):** the noise gradient is accumulated per OWNED block (`block_noise.BlockGrad.add_window`, the transpose of the window
  assembly) in both IC adjoint paths (`fftfree_ic_chunked.gacc_add`); the mosaic returns it unfolded. Clean-node gate (debug job 62107972,
  `results/gate_block_noise_engine.json`): forward 3.7e-6, gradient 1.76e-4 relative vs the whole-box-array path (floors 4e-6 / 1.5e-4) -- PASS.
  C = 256 single tile, warm: forward 0.66 -> 0.91 s, forward + gradient 1.96 -> 2.57 s with on-demand blocks (a single tile reuses few blocks;
  a cached 706^3 window re-assembles in 0.02 s, so a sweep over neighbouring tiles amortises the generation).
* The portable CPU suite (`tests/diffpm/test_cpu_suite.py`) passes 15 / 15 after the 2026-11-24 .. 27 engine edits (FCACHE binding, async assembly,
  IC-window cache, coarse long-range source, block-noise hooks).
* **The onion's root on block-owned noise (`onion_forward.py ON_BLOCK_NOISE=1`; debug jobs 62108177 / 78, graded layout, C 320, BFC, window cache
  45 GiB, 4 x A100-80GB, timing mode, warm pass 1):** host RSS with the noise 100 -> 37 GiB, host PEAK 198 -> 133 GiB; global IC stage 92.4 -> 51.1 s;
  tile pass WITH ICs 198.1 -> 121.6 s (-39%: the IC-window section 105.3 -> 53.1 s, the async-queue waits 41.3 -> 17.4 s; the N-body section 37.1 ->
  37.0 s unchanged). Generating the noise windows on the GPUs (with the block cache) is FASTER than cutting them from a 62.5 GiB host array and
  uploading them, besides removing it from host memory. A different realisation from `gen_normal`'s (pin seed + `impl`). Finer tiers still
  synthesise their noise on the host (next: a composed provider = wavelet synthesis of the parent's provider window + a `lead=(7,)` detail stream).
* **Step 1b, every tier on demand (same day, interactive node, 4 x A100-80GB): `block_noise.ComposedNoise(parent, offset, n, detail,
  detail_offset, block)`.** A nested tier's noise is the one-level coif3 synthesis of (the parent's provider on the child's footprint, wrapped on
  the child's period -- `SubBox` -- and its 7 detail fields, a `BlockNoise(lead=(7,), stream=tier)`). It is itself BLOCK-OWNED: block (i, j, k) is
  synthesised at one fixed shape by the window form of the transform (`wavelet.synthesize_window`, a valid convolution) from the coefficient
  windows it needs, kept in the per-device LRU, and every window is assembled from blocks -- because a per-WINDOW synthesis differs from the whole
  box at float32 roundoff (7e-7: XLA chooses its convolution per shape), and a cell must have one value whichever tile asks. A grandchild composes
  the child provider in turn; nothing whole-box exists at any tier. Two implementation points that set the cost: windows are assembled by ONE
  jitted dynamic slice of the stacked touched blocks (compiled per (blocks per axis, size), offsets traced) -- the eager slice / concatenate per
  run compiled anew for every run length (0.7 s per new shape, the whole cost of a cold window: 2.3 s -> 0.06 s for a 416^3 window); and a
  request that crosses the child's period is answered by SAME-SHAPE source fetches (unshifted and shifted by one period) merged by a mask,
  not by splitting into runs (one-time compiles for four edge windows 48 -> ~6 s).
  * `results/gate_composed_noise.json` -- PASS: a 256^3 child of a 512^3 root (offset crossing root blocks): == `onion_forward.synth_blocked` of
    the host crop and == the periodic `wavelet.synthesize`, both BIT FOR BIT; 16 random windows (wrapping, straddling) == the whole box bit for bit;
    a grandchild == the host chain (synth of synth) bit for bit, and its independent analysis returns the child's crop / its details (2e-6, f32);
    unit white (std 1.0001, excess kurtosis -5e-4); two GPUs bit-identical. A cold 416^3 tier-1 window (1280^3 child of the 2560^3 root) 0.06 s.
  * `results/gate_block_noise_engine_composed.json` -- PASS: the C = 256 tile on a composed child vs the same noise as an array: forward 3.6e-6,
    gradient 2.1e-4 (floors 4e-6 / 1.5e-4). The root gate (`gate_block_noise.json`, re-run on the new assembly) still PASSES bit for bit.
  * **The onion with every tier on demand (`onion_forward.py ON_BLOCK_NOISE=1`; `ON_BLOCK_NOISE=host` = the same providers materialised on the
    host through the old path, the reference):** the provider chain is rebuilt in every process from (seed, impl, offsets) -- the hand-over carries
    no noise (`eps_child` dropped); the wavelet check runs on a slab through the providers' windows. `results/gate_onion_provider.json` -- PASS,
    pilot layout, float64, 4 tiers: light-cone matter rel rms 9e-15 / 1.1e-14 / 2.4e-14 / 3.8e-14 vs the host path (max |diff| <= 5e-10 at max
    delta 3370); absolute: the 2048 tier sigma 8.42, skewness +65, max 3370 (z ~ 0, strongly nonlinear). Pilot cost (cold passes, compile
    included): host peak 31 -> 22 GiB; tile passes per tier 67 / 53 / 59 / 63 -> 27 / 16 / 18 / 21 s; whole stream 1769 -> 1181 s.
  * **Production tier 1 (graded, 1280^3, C 320, BFC, 4 x A100-80GB, timing mode) and BLOCK OWNERSHIP.** The first provider timing was SLOWER than
    the host array (warm IC stage 11.9 -> 26.8 s, tile pass 18.7 -> 30.0 s). Provider counters (`block_noise.stats`, logged per pass) showed why:
    3728 composed blocks synthesised per pass for a 125-block box -- each block ~30x -- because the per-device LRU never hits: the engine deals a
    2 x 2 group of tiles, one per GPU, so a GPU's consecutive tiles are two tiles apart and their windows do not overlap (and the root / detail
    streams below were regenerated 8796 / 4075 times with it). Fix = ownership (`ComposedNoise(owner=devices)`, `ON_BLOCK_OWNER=1` default):
    each composed block is synthesised ONCE on its owner GPU (dealt round-robin) and kept; a window on another GPU copies the block over NVLink.
    Device memory = the box / n_GPU (2 GiB per GPU at 1280^3). Bit-identical to the LRU form. Result, warm passes, same tier and chain:

    | tier 1 (1280^3) | host array | on demand, LRU | on demand, owned |
    |---|---|---|---|
    | IC stage (global coarse levels) | 11.9 s | 26.8 s | **4.4 s** |
    | tile pass (ICs + N-body + crossing + painting) | 18.7 s | 30.0 s | **13.5 s** |
    | of which icw.dev (IC windows) | 7.7 s | 19.0 s | 2.5 s |
    | composed blocks made per pass | -- | 3728 | 125 (pass 0), then 0 |
    | host peak | 98 GiB | 89 GiB | 89 GiB |

    The noise is kept between passes in both columns (the host array is synthesised once, before pass 0; the owned blocks are made in pass 0).
    Lesson for step 3 (placement): a cache only helps if consecutive work on a device is spatially adjacent; with the 2 x 2 dealing nothing is,
    so ownership (each datum made once, where it is owned, and moved) is the primitive -- exactly the sec 21 design.
  * **Tier 3 (2048 per Gpc/h, 1536^3, C 384) and device memory.** With the owned store on the GPUs (3.4 GiB per GPU) the tile pass fails to place
    the IC window's single 22 GiB temporary (RESOURCE_EXHAUSTED). Measured (`ON_MEMSTATS=1`, after the IC stage): the provider path held 8-13 GiB
    per GPU more than the host path -- NOT the owned store but the root / detail streams' LRU caches (root 64 x 64 MiB) and the ancestors' stores;
    they are now freed after the IC stage (`BlockNoise.drop`, every ancestor). With in-use memory then EQUAL to the host path's (+1 GiB) it still
    failed: the BFC pool cannot place 22 GiB among the block-sized holes the window assembly leaves (the platform allocator runs it, but at 130.8 s
    per warm tile pass vs 95.2 on BFC). The owned store in PINNED HOST memory (`ComposedNoise(owner_gib=)`, `ON_BLOCK_OWNER_GIB=0`: blocks
    synthesised on their owner GPU, kept on the host, copied in per window) runs on BFC. Warm passes, host array -> on demand:

    | tier | IC stage | tile pass | host peak | owned store |
    |---|---|---|---|---|
    | 1 (512, 1280^3) | 11.9 -> 4.4 s | 18.7 -> 13.5 s | 98 -> 89 GiB | GPU (2 GiB / GPU) |
    | 2 (1024, 1280^3) | 41.5 -> 33.6 s | 27.2 -> 20.1 s | 101 -> 81 GiB | GPU |
    | 3 (2048, 1536^3) | 74.2 -> 71.5 s | 95.2 -> 89.0 s | 116 -> 121 GiB | pinned host (13.5 GiB) |

    Records: `results/onion_timing_graded_tier{1,2,3}_{prov,host}_1127.json`, logs `hyppm_runs/onion/graded_bn/time_t*`. Open: a per-tier default
    for the budget (GPU at the 512 / 1024 tiers, host at the 2048 tier). Re-gated on the final code (2026-11-28): `gate_onion_provider.json`
    PASS again (pilot, 4 tiers, 9e-15 .. 3.8e-14 vs the host path); CPU suite 15 / 15 after the LH_CT_GPU / planner / chunk-setting edits.

### 21.2 The uniform-512 tile: forward and gradient (2026-11-28; user: "prioritize the uniform-512 volumes and their optimization for forward
and gradient")

The production C = 512 open tile (B 16, 1x / 8 steps, DM only, `LH_LP_COARSE=2`, BFC, one A100-80GB; `bench_lc_chunk512_full.py`), profiled with
Nsight Systems (`BENCH_NSYS=1` brackets the last repetition with cudaProfilerStart / Stop; `nsys profile --capture-range=cudaProfilerApi
--cuda-graph-trace=node`) and cProfile (`BENCH_CPROF=1`). Record `results/gate_c512_layout_speed.json`.
* **The forward + gradient window was 7.36 s with 5.80 s of kernels: 1.2 s of GPU idle between the forward and the backward.** Two causes:
  (a) the memory planner chose the LEAN layout (the fused backward's temporary was 0.75 of the free BFC pool, over the 0.72 cap): the forward's
  cache went to pinned host (11.7 GiB D2H at 26 GB/s, 0.45 s) and came back (10.3 GiB H2D, 0.7 s) with nothing to overlap; (b) the cotangent was
  copied to the host and its window cut on the CPU backend (0.54 s of `Array._value`) before the reverse scan started.
* **Fixes, both default:** `LH_CT_GPU=1` -- a cotangent already on GPU 0 is cut there, for any caller (what the caller gets back is unchanged:
  `LH_OUT_GPU` still decides that); `LH_MEM_BFC_BWD_FRAC` 0.72 -> 0.755 -- fraction 0.75 ran the resident layout cleanly in 4 configurations
  (centre / at the observer / 1 Gpc/h below, with and without the IC stage + adjoint; peak 60.2-61.4 GiB of 75.3), 0.76 is the recorded fatal case
  (2026-11-14) so the cap stays below it. Gradients vs the old path 1.7-1.8e-4 relative, fields 5.8e-6 (the run-to-run floors).

  | C = 512 tile | before | now |
  |---|---|---|
  | forward / gradient, no ICs | 2.38 / 4.86 s | **2.17 / 3.85 s** (-17%) |
  | forward / gradient, with ICs | 3.87 / 6.53 s | **3.50 / 5.69 s** (-12%) |
  | forward only | 2.17 s | 2.17 s (no cache: unchanged) |
  | peak | 53-62 GiB | 60.2 GiB |

* **The forward is GPU-bound (~97% busy).** Kernels (forward only, 2.09 s): the Triton 3-channel CIC force gather and the 2LPT-lattice deposit of
  the per-epoch long-range reference B_k (`lc_convf.prep`) at 576^3 particles, ~21 ms each per step, the evolved deposit at 544^3 17 ms, then the
  short-range Pallas convolutions (~18 ms per step) and a long tail of fusions. Measured and NOT levers: the gather's block / warps (256 / 8 is
  already the fastest of 12, `prof512/gsweep.py`), the scan chunk of the XLA paths (`LH_CONVF_CHUNK`, now a setting: 2^21 .. 2^24 within
  +-0.08 s, peak unchanged), the per-step force cache (`LH_BWD_FCACHE=1`: its larger backward sends the planner to lean, 6.57 vs 6.02 s). Open
  lever: the B_k deposit of the 2LPT lattice on the fine mesh then restricted -- a direct coarse deposit (as `LH_LP_COARSE`) would save ~0.17 s
  per forward but changes the operator the evolved long range shares (needs its own gate).
* **The R = 5 Gpc/h light cone at uniform 512, forward AND gradient** (`results/uniform512_sphere_fwd_grad_1128.json`; 720 tiles at their
  nearest-distance class, IC stage excluded, the code-comparison rule): the 7 distance classes re-measured with the new defaults (+ the coarse
  long-range source) -- per tile forward + gradient 7.86 -> 6.13 s at the observer, 4.90 -> 3.06 s at 4 Gpc/h (-29 .. -44%) -- sum **1.066 ->
  0.675 GPU-h** (-37%); forward alone unchanged, 0.269 GPU-h. `plot_codes_tk_rk.py` reads the new records (`_noic_bfc_lpc2_<class>`);
  `code-comp/codes_Tk_rk_matched_times_combined` regenerated (fonts: Computer Modern only).
* **`LH_BK_COARSE=1` (BUILT, OPT-IN; `lc_convf.py`):** the 2LPT lattice of B_k deposited on the 2x coarser mesh, restricted with sigma_c =
  sqrt(SIG_A^2 - dx^2 / 2), F = FC / 2, / 8 (the LH_LP_COARSE=2 recipe), the background restricted once on the fine mesh, an explicit transpose
  (`farRSc` custom VJP; the build's B_k dot-product test 7.4e-7). Gates (`results/gate_bk_coarse.json`, C = 512 with ICs, vs the default; floor
  between two default runs `gate_bk_coarse_floor.json`: P 1e-8, 1 - r 1e-11): P within 4.6e-5 and 1 - r <= 3.5e-6 to k 0.5 (2e-5 at k 1-1.6),
  real-space rel rms 4.6e-3, gradient changed by 6.9e-3 -- the size of the change LH_LP_COARSE=2 was accepted with; absolute moments equal (sigma
  2.5258, max 581). FD gradient gate (C = 256 mosaic, smooth directions) identical to the default's: best rel 1.8e-3 / 4.3e-4 vs 1.75e-3 / 4.3e-4.
  Gain SMALL: forward 2.17 -> 2.11 s (-3%), forward + gradient 6.02 -> 5.89 s without ICs, 9.19 -> 9.05 s with (the coarse restriction and its
  transpose take back part of the saved deposit). Left opt-in: a 2-3% gain for an operator change of 5e-5 in P is the user's call.

### 21.3 The graded light cone end to end on on-demand noise (2026-11-28)

`hyppm_runs/onion/graded_e2e/run.sh`: the production graded layout (256 > 512 > 1024 > 2048 per Gpc/h; 2560 / 1280 / 1280 / 1536 cubed, C 320 /
320 / 320 / 384), `ON_BLOCK_NOISE=1`, one tier per process with real hand-overs (no noise in them), two passes per tier, 4 x A100-80GB, BFC.
The owned-store placement is now automatic (`ON_BLOCK_OWNER_GIB=auto`: on the GPUs up to 2.5 GiB per GPU -- tiers 1 and 2, 2.0 GiB -- else
pinned host -- tier 3). Record `results/onion_graded_e2e_ondemand_1128.json`.

| warm pass 1, 4 GPUs | IC stage | tile pass | host peak |
|---|---|---|---|
| tier 0 (256, 2560^3) | 45.2 s (host array 92.4) | 112.7 s (198.1) | 155 GiB (198) |
| tier 1 (512, 1280^3) | 5.6 s (11.9) | 13.5 s (18.7) | 89 GiB (98) |
| tier 2 (1024, 1280^3) | 34.5 s (41.5) | 20.1 s (27.2) | 81 GiB (101) |
| tier 3 (2048, 1536^3) | 71.6 s (74.2) | 88.9 s (95.2) | 105 GiB (116) |

* **The whole light cone WITH its ICs: 0.436 GPU-h on demand vs 0.621 GPU-h with host-array noise (-30%)**; IC-free tile work (the
  code-comparison metric) 0.156 vs 0.184 GPU-h. Cold end to end (build + compile + 2 passes + hand-over I/O, four processes): 2704 s wall.
  The host-array root reference is the 21.1 debug job (another node); tiers 1-3 from this node class.
* Absolute checks: every tier strongly nonlinear (the 2048 tier sigma(delta) 6.1-7.5, skewness +50 .. +57, max 3443); the nest is consistent --
  the inner 31 Mpc/h shell's mean density 0.849 / 0.858 / 0.862 / 0.862 from tier 0 to tier 3.
* The root's host peak (155 GiB) is set by the 45 GiB IC-window cache and the async assembly, not by noise. Next for the harness: multi-process
  block ownership (each rank its blocks), then sec 21 step 2 (the seamless zoom over several levels, gated against the 1536^3 2048 tier).

### 21.4 Block-owned noise on MPI ranks (2026-11-28; user: "continue to MPI ownership optimizations")

A sharded rank now takes the block noise directly (`lightcone_hmc_mosaic.unfold` -> `block_noise.LocalView(src, frame)`): window corners in the
rank's halo-extended local frame are shifted to global cells ((l + origin - H) mod n along every extended axis of SlabFrame / BlockFrame), so the
IC cuts exactly the cells it would have read from its halo-extended array -- generated on demand, nothing scattered, no halo exchange of the
noise. The gradient is a `BlockGrad` keyed by GLOBAL blocks (`LocalView.make_grad`, used by both IC adjoints); `BlockGrad.owned(frame, nproc,
comm)` replaces `frame.post`: every held block is cut against every rank's owned box and the pieces go to their owners in one MPI alltoall, each
rank summing what it receives into its owned array (needs `LH_TRANSPORT=mpi` with > 1 process; asserted). Gate (`slurm/gate_block_noise_mpi.sbatch`,
job 62172583, `results/gate_block_noise_mpi.json`; 2 x 2 x 2 tiles of C = 128 + B 16, HEFT, `bench_5gpc_mosaic.py BENCH_GATE=1 BENCH_BN=1|arr`):
block noise on 4 MPI ranks (block frame 2,2,1) / 2 ranks (slab frame) vs ONE process on the same noise as an array: galaxy / matter / gradient
1.4e-5 / 1.1e-5 / 5.1e-4 -- the same as the ACCEPTED multi-rank array path vs one process (1.3e-5 / 9.6e-6 / 5.1e-4; one-process same-path floor
5.4e-6 / 2.7e-6 / 3.0e-4). PASS. Not yet: the onion's ComposedNoise owner store per rank (a rank's composed blocks owned by its GPUs only), and
Morton block placement (step 3).

### 21.5 Step 2 begun: the zoom's IC on the zoom + ring tiles only, outside contributions supplied (2026-11-28)

`LH_ZOOM_ICEXT=1` (built 2026-11-23, never gated until now): only the zoom + ring tiles run IC passes; the outside tiles' contributions to the IC's
global sums (pass-1 restricted noise `glo`, pass-2 coarse 2LPT source `g2`, the box sums of delta and psi_1) enter through
`fftfree_ic_chunked.ZEXT`, and their cotangents leave through it. `investigations/zoom_icext_gate.py` (512 tier zoom of 2^3 C = 64 tiles, ring 2, on
the 1 Gpc/h plane of the 256-tier parent; reference = the zoom whose IC runs on every tile, `zoom_active_gate.py ZA_MODE=zoomr ZA_DUMPIC=1`):
* **Exact contributions: the gate's first version was WRONG (2.1e-2 in the matter), not the engine.** It took every outside sum from ONE own-only IC
  stage, but a tile's pass-2 sums depend on the coarse fields made from the COMPLETE pass-1 sum. Fixed (two stages: pass 1, then pass 2 on the
  complete coarse fields): matter 3.6e-6 deep in the zoom (the floor), gradient on the zoom's noise 2.8e-4, cos 0.99999997 (`zoom_icext_512in256_c64_z3-5.json`).
  Cost: forward 36 -> 19 s, gradient 41 -> 22 s (IC on 216 of 512 tiles).
* **From the parent tier (`ZI_EXT=parent`, parent cache `zoom_parent_icc.py`):** pass 1 is EXACT -- the parent's own `glo` is the child plane's whole
  pass-1 sum (same W grid; = coif3 restriction of the parent noise by one level, 2.6e-7 = float32): no fine work. Box sums from the parent's means:
  1.7e-5 in the matter (with the exact g2: `_parent_g2exact`). Pass 2 is the problem: 2^(3/2) x the one-level synthesis of the parent's g2 on the
  outside-owned coarse cells misses 92% of the child's g2 (the 2LPT source is mostly small-scale, and its small scales are the child's own detail
  noise), and that reaches the zoom through the long-range operator: **matter 1.75e-3, gradient 3.3e-3 -- NOT usable**
  (`zoom_icext_512in256_c64_z3-5_parent.json`). Next: the outside pass-2 contribution needs the child's fine-scale 2LPT source where it matters for
  the zoom -- options: a wider ring with the parent approximation only beyond it (measure the error vs ring width), or the outside tiles' pass 2 at
  reduced cost (their noise is on demand now, so only compute, no storage, stands in the way).
