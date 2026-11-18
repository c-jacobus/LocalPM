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
| vs Quijote (matched phases, z = 0), P at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 | -0.93 / -2.77 / -6.69% (1 - r 2.8e-4 / 8e-4 / 2.4e-3) | not run | not run |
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
