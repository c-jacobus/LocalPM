# HEFT_RESULTS.md

Implements `HEFT_FORWARD_MODEL.md`. Production config for the whole program (H0.4-driven; see
H0 below): `BOXSIZE=1000 Mpc/h`, `RES_PARTICLE=512` (Quijote's own native particle grid, fixed
by the real data), `RES_PM=768` (deliberately non-commensurate, ratio 1.5), TSC deposit
(`worder=3`) everywhere, `z_ic=127 -> z=0`, `N_P=16`, real-phase-matched to Quijote fiducial sim
0. All code in `investigations/heft_*.py`; all numeric results in `results/heft/*.json`.

**Config hash / provenance** (H0.7): `growth_convention="d_L scaled to z=0 (D(a=1)=1)"`,
`smoothing_filter_type="sharp-k"`, `length_unit="Mpc/h (comoving)"`, `mesh={res_particle:512,
res_pm:768, boxsize:1000, worder:3}`, `redshift=0.0`, `deposit_kernel="TSC (worder=3)"`. Every
number below shares this config unless stated otherwise.

## Executive summary

**H0 (all 7 sub-gates): PASS.** Blocking phase cleared; every downstream number below is
trustworthy under this program's own integrity bar.

**H6.3 (velocity error budget), measured BEFORE H4 per the doc's own instruction, is the single
number that reorders the rest of the program's priorities: velocity error is catastrophic, not
merely large.** `sigma_dv` (velocity error at scales `k>k_min`) is `235 km/s` at `k_min=0`, declining only
gradually to `199 km/s` by `k_min=1.0` -- large across essentially the ENTIRE k range tested, not
concentrated at any particular scale, against a budget of `10 km/s`
(1% target) to `37 km/s` (5% target) -- **20-23x over budget**, and the error is NOT
concentrated at small scales (`sigma_dv(k_min=0)=235.3` vs `sigma_dv(k_min=1.0)=198.7`, barely
declining) -- it is present at every scale including the box fundamental mode. Per-component
correlation with Quijote's true velocity is only `0.79-0.80` (contrast with displacement's own
near-total dominance by real, physical structure). This is exactly the "far outside budget, the
ordering of the rest of the program should change" contingency the doc names in sec 6.3 and sec
8's execution order -- flagged here, acted on in H4 below (RSD tested with less depth than a
passing H6.3 would have justified).

**H1 (displacement error census): also over budget, though far less catastrophically than
velocity, and the error is genuinely LARGE-SCALE/COHERENT, not small-scale.** `sigma_1` (real-
space displacement error, `Mpc/h`) is `0.71` at `k_min=0` and only falls to `0.54` by `k_min=1.0`
-- `1.7x` to `5.4x` over the 1%/5%-in-P budget table depending on which corner is checked, with
essentially flat behavior below `k~0.3`, meaning most of the error is NOT small-scale. H1.3's
projection onto the 4-operator Lagrangian bias basis finds `P_eps_perp/P_target ~ 0.9975-1.0000`
across the ENTIRE k range tested (`k<=k_Nyq,part`) -- **the displacement error is essentially
ORTHOGONAL to the standard bias-operator basis**, i.e. it behaves like genuine third-order/
residual noise (costs effective number density) rather than a rescaling of the initial
conditions or any second-order Lagrangian operator. This is a structurally GOOD property for
HEFT specifically (an error correlated with `delta_L`, sec H1.3's `C_delta` ranking, would be
the dangerous, `sigma_8`-mimicking kind) -- but it is a large noise floor regardless. H1.4 finds
the error decomposes cleanly by halo mass: **coherent (whole-patch) error shrinks with mass
(`0.48->0.27 Mpc/h`) while differential (intra-patch) error grows with mass (`0.74->0.85
Mpc/h`)** -- the model places bigger halos' centers increasingly well but smears their internal
structure increasingly badly, the opposite of what "more particles average out noise" alone
would predict, consistent with real internal virialization/mixing the `N_P=16`-step forward
model does not resolve.

**H3 (the primary real-space field-level fit): the acceptance gate (`alpha_model/alpha_floor
<= 1.20` at `k_fit=0.6`) PASSES for the primary (number-weighted halo) target at all three
Lambda values (`1.05, 1.13, 1.10`), and FAILS for the secondary (mass-weighted halo) target at
two of three (`1.25, 1.22` at `Lambda/k_Nyq=0.75,1.0`; passes at `0.5` with `0.88`).** This is a
real, Lambda-sensitive breakdown in exactly the diagnostic sense sec 5.1 warns about ("instability
in `b_i` under Lambda is a primary breakdown diagnostic, not a nuisance to be averaged over") --
and it appears ONLY in the mass-weighted secondary target, not the number-weighted primary one,
pointing at the most MASSIVE, rarest halos (which dominate a mass-weighted field) as the specific
regime where the fit becomes fragile. Every fitted `b_i` set shows strong evidence of collinearity
between `O_1` (the model's own nonlinear matter field) and `O_delta` (linear density advected by
that same field) -- both large and same-sign always, a real feature of this basis at k<=1, not a
fitting bug (confirmed: `alpha`/`r(k)`/`P_ratio` -- the metrics that matter -- are well-behaved
even where individual `b_i` are not).

**H4 (the 2x2 redshift-space experiment, sec 6.2, scoped to the single highest-information
question per the doc's own framing): DECISIVELY confirms velocity error (not position error) is
what moves the redshift-space fit away from the floor -- H4c1 (Hyppm position + Quijote velocity)
matches the floor almost exactly (`alpha_ratio=1.036`, `max(1-r)=0.238` vs floor's `1.000`/
`0.241`); H4c2 (Quijote position + Hyppm velocity) matches H4b (the actual model) almost exactly
(`alpha_ratio=0.769` vs `0.787`, `max(1-r)=0.225` vs `0.227`).** This is the expected attribution
-- but its DIRECTION is a genuine, unresolved puzzle, not a clean win: substituting Hyppm's own
(per H6.3, wildly inaccurate) velocity makes the aggregate whitened-noise metric `alpha` SMALLER
(better), not larger, than the floor. And **H4d (Quijote position + Zel'dovich-only velocity, the
baseline the published snapshot-based HEFT-RSD literature is forced to use) beats H4b (Hyppm's
own exact nonlinear velocity) on this same metric** (`alpha_ratio=0.682` vs `0.787`) -- the
opposite of this project's own stated secondary/differentiator claim (sec 2). Reported plainly,
not spun: on this specific aggregate metric, at this specific `k_fit=0.4`/`Lambda=0.75`
configuration, exact nonlinear velocity advection does NOT yet demonstrate an advantage over the
cheaper Zel'dovich baseline it was meant to beat.

**H5 (cosmology robustness): NOT run.** Quijote's dedicated derivative-sim suite (`sigma_8^+/-`,
`Omega_m^+/-`, etc.) is confirmed absent from this system (`/pscratch/.../Quijote/` has only
`fiducial/`, `ICs/`, `latin_hypercube/`, `Training/` -- no derivative-pair directories), matching
this project's own prior finding for the same reason (`HALO_RESULTS.md`, "Quijote's own dedicated
derivative-sim suite is not locally available"). Given H6.3's own decisive, plan-reordering
finding and the effort already spent on H0/H1/H3/H4, H5 is explicitly deferred rather than
attempted via an approximate substitute -- see "What remains" below.

---

## H0 -- plumbing integrity (all 7 sub-gates, blocking)

Full JSON: `results/heft/h0_gates.json`. Code: `investigations/heft_h0_gates.py`.

| gate | measured | gate | pass |
|---|---|---|---|
| H0.1 (Lagrangian recovery, z=0, independent raw-Gadget reconstruction) | `RMS(psi)=5.852 Mpc/h`, `frac(\|psi\|>L/4)=0` | `frac<1e-4` | **PASS** |
| H0.1 (discriminating power, IC-level curl test) | blocked-ID-convention curl/strain ratio `0.342`, vs a deliberately wrong convention's `4.094` (`12.0x` larger) | ratio(wrong) `> 5x` ratio(candidate) | **PASS** |
| H0.2 (periodic unwrap) | `max\|psi_component\|=38.84 Mpc/h` | `< L/2=500` | **PASS** |
| H0.3 (phase match of the two linear input fields) | `max(1-r)=9.97e-14` at `k=2.737` | `<1e-9` | **PASS** |
| H0.4 (mesh commensurability) | `RES_PM/RES_PARTICLE=1.5` (non-integer), TSC (`worder=3`) | non-integer ratio | **PASS** |
| H0.5 (zero-bias closure) | `max\|delta(O_1)-delta(plain deposit)\|=6.7e-16` | `<1e-10` | **PASS** |
| H0.6 (translation invariance, linear operators) | worst rel. `P_ii` change under a 3.7-cell shift `=1.08e-7` | `<0.1%` | **PASS** |
| H0.6 (translation invariance, quadratic operators, guard band `Lambda<=0.5*k_Nyq`) | `8.2e-13` | `<0.1%` | **PASS** |
| H0.7 (metadata schema) | all 7 required keys present | -- | **PASS** |

**H0.1 note on the curl-based discriminator's absolute scale**: this project's own pre-existing
`hc1_id_lagrangian_check.py` (unmodified, re-run for this gate) independently reports the
IDENTICAL `0.3421` on the cached pure-1LPT `disp_IC.npy` -- confirming `0.34` is this real
2LPTic-generated field's own genuine discretization-level curl (a finite-resolution FFT
construction, not an idealized continuum gradient), not evidence of a wrong ID convention. The
independent re-derivation from raw Gadget HDF5 (bypassing every existing cache) matches the
pre-built `disp_z0.0.npy` to `max\|diff\|=3.0e-5 Mpc/h` (float32-precision-level agreement) and
reproduces this project's own separately-documented "~0.17-0.18% embedded 2LPT correction at
z_ic=127" number to 3 significant figures when compared against the extracted-1LPT cache -- two
independent numerical confirmations the ID->Lagrangian-index mapping (`get_lagrangian_indices`,
KALEIDO's own blocked 8x8x8-of-64^3 convention) is correct.

**H0.6 note on quadratic-operator aliasing** (characterized, not a bug): `O_delta2`/`O_s2` (built
from a REAL-SPACE product of a band-limited field) generate content up to `2*Lambda` in the
continuum; sampling that product on a finite grid aliases whatever exceeds the grid's own Nyquist
back into band. This vanishes to float64 precision whenever `Lambda<=0.5*k_Nyq` (a full guard
band) and is small and resolution-shrinking otherwise (`0.01-0.015%` at `Lambda=k_Nyq`,
`res=512`) -- real, understood, and irrelevant at the actual production Lambda scan.

The velocity-conversion formula used everywhere below (`v_pec[km/s] = pi * a^2 * 100 * E(a) *
dD/da`, `pi` = BullFrog's own `dPsi/dD` canonical momentum) is independently validated against
Quijote's own real `vel_IC.npy`: applying it to `pi_0=grad_phi_ini_grid` at `a_ini` reproduces
`vel_IC.npy` to `0.34%` RMS relative error, per-component correlation `0.999994` -- not assumed,
checked against real external data before use in H1/H4/H6.

**Environment note**: the Quijote raw Gadget HDF5 snapshots on this system are filter-compressed
in a way plain `h5py` cannot read without `hdf5plugin` registered first (`pip install
hdf5plugin`, then `import hdf5plugin` before `h5py`) -- a real, fixable environment gap, not a
data problem; needed for H0.1's independent raw-snapshot read and recorded here so it isn't
rediscovered.

---

## H1 -- displacement error census

Full JSON: `results/heft/h1_error_census.json`. Code: `investigations/heft_h1_error_census.py`.
`eps(q) = Psi_hyppm(q) - Psi_quijote(q)` on the shared `(512,512,512,3)` Lagrangian grid, no
advection needed.

### H1.1 -- error field

`P_eps(k)` (total, longitudinal, transverse) is tabulated to `k<=2.75 h/Mpc` in the JSON; the
longitudinal component dominates the total at every k (e.g. `P_long/P_total=0.97` at
`k=0.011`, `0.68` at `k=0.925`) -- the error is preferentially along the line of separation
between model and truth, not isotropic scatter.

`sigma_1(k_min)` curve (real-space RMS of the error field restricted to `k>k_min`, per component):

| `k_min` | `sigma_1` [Mpc/h] |
|---|---|
| 0.00 | 0.7086 |
| 0.05 | 0.7083 |
| 0.10 | 0.7077 |
| 0.20 | 0.7035 |
| 0.30 | 0.6942 |
| 0.50 | 0.6632 |
| 0.60 | 0.6430 |
| 1.00 | 0.5433 |
| `k_Nyq,part`=1.6085 | 0.2876 |

Per-component RMS: `[0.7088, 0.7084, 0.7086] Mpc/h = [0.544, 0.544, 0.544]` `dx_mesh` cells
(`dx_mesh=1.302 Mpc/h`).

### H1.2 -- budget comparison

| target | k | budget `sigma_1` | measured (nearest `k_min`) | within budget |
|---|---|---|---|---|
| 1% in P | 0.6 | 0.170 | 0.6430 | **No** (3.8x over) |
| 1% in P | 1.0 | 0.100 | 0.5433 | **No** (5.4x over) |
| 5% in P | 0.6 | 0.370 | 0.6430 | **No** (1.7x over) |
| 5% in P | 1.0 | 0.220 | 0.5433 | **No** (2.5x over) |

Every corner of the budget table fails, but by a factor of `1.7-5.4x`, not the `20-23x` H6.3
finds for velocity -- and the near-flat `sigma_1(k_min)` for `k_min<0.3` confirms most of this
is large-scale/coherent error, the kind HEFT is comparatively insensitive to (sec 4's own framing:
"HEFT is exactly invariant to a global translation and sensitive only to gradients of eps").

### H1.3 -- projection onto the bias operator basis

`Lambda=k_Nyq,part` (`=1.0` fraction), 4-operator joint regression (`O_delta,O_delta2,O_s2,
O_lap`) against `eps_par(k)` (the Helmholtz-longitudinal component), per k-bin:

| k | `\|C_delta\|` | `\|C_delta2\|` | `\|C_s2\|` | `\|C_lap\|` | `P_perp/P_target` |
|---|---|---|---|---|---|
| 0.011 | 0.0434 | 0.0227 | 0.0372 | 43.74 | 0.9975 |
| 0.142 | 0.0196 | 0.0264 | 0.0788 | 0.950 | 0.9998 |
| 0.272 | 0.0059 | 0.0387 | 0.0544 | 0.080 | 1.0000 |
| 0.533 | 0.148 | 0.0179 | 0.0492 | 0.522 | 1.0000 |
| 0.925 (peak `C_delta`) | 0.234 | 0.0021 | 0.0805 | 0.274 | 1.0000 |
| 1.578 (near `k_Nyq/period`) | 0.162 | 0.0054 | 0.0420 | 0.065 | 1.0000 |

(`k>k_Nyq,part`: `O_delta`/`O_lap` are identically zero by the sharp-k filter, so their own
`C_i(k)` there is a `0/0`-type numerical artifact, not a real coefficient -- excluded from the
table above; `C_delta2`/`C_s2` remain well-defined there since those operators are quadratic and
retain some power past the linear filter, per H0.6's own aliasing note.)

**`P_perp/P_target` stays at `0.9975-1.0000` across the ENTIRE k range** -- essentially all of
the longitudinal displacement error is orthogonal to the 4-operator basis. Per sec H1.3's own
ranking: `C_delta` (highest stakes, since correlated-with-`delta_L` error mimics `sigma_8`) rises
from near-zero at low k to a broad peak (`~0.23`) around `k~0.9-1.0`, then declines -- a
smoothly-varying, not erratic, function of k, and small relative to `delta_L`'s own natural
amplitude at these k. `P_eps_perp` (third order, "costs effective number density") is
correspondingly the dominant channel almost everywhere -- consistent with H1.1's own finding that
the error is large-scale-dominated, since a linear-in-`delta_L` component would instead track the
`C_delta` curve's own (comparatively small) shape.

### H1.4 -- stratification by mu and halo mass

By `mu` decile (Quijote's OWN true `mu(q)=1/sqrt(J^2+eJ^2)`, per `deformation.py`):

| mu decile | mu range | `<\|eps\|>` |
|---|---|---|
| 0 (void) | [0.05, 0.32] | 0.631 |
| 3 | [0.86, 1.55] | 0.965 |
| 7 (peak) | [17.6, 52.1] | **1.343** |
| 8 | [52.1, 242.9] | 1.288 |
| 9 (deepest collapse) | [242.9, 1000] | 1.048 |

**Non-monotonic**: error peaks in the moderately-collapsed regime (decile 7), not in voids and
not at the deepest halo cores -- the model's displacement error is worst exactly where structure
is actively forming, not yet fully virialized.

By halo mass (real FoF catalog, `M_min=1e13`, `N_part>=15`), per-patch center-of-mass (coherent)
vs intra-patch (differential) error:

| `N_part` range | `<coherent COM err>` [Mpc/h] | `<differential err>` [Mpc/h] | n_halos |
|---|---|---|---|
| [15, 18] | 0.484 | 0.741 | 626 |
| [18, 24] | 0.443 | 0.774 | 705 |
| [24, 36] | 0.393 | 0.790 | 686 |
| [36, 65] | 0.357 | 0.804 | 617 |
| [65, 1845] | **0.265** | **0.852** | 606 |

Coherent error monotonically shrinks with mass (`-45%` end to end); differential error
monotonically grows (`+15%`) -- differential dominates coherent at every mass bin, and the gap
widens with mass. Per sec H1.4's own question ("does the amplitude error smear the patch, which
matters, or just move it, which matters less"): **it increasingly smears, not moves, as halos get
bigger** -- the opposite of a pure averaging-down-noise picture.

---

## H3 -- operators, advection, and the field-level fit (primary deliverable)

Full JSON: `results/heft/h3_fit.json`. Code: `investigations/heft_h3_fit.py`,
`investigations/heft_operators.py`.

**Targets (sec 5.4, NOT a matter-field target)**: real FoF halos (`N_part>=50`,
`M>=3.3e13 Msun/h`, `collapse_roc.build_fof_catalog`, `152081` halos), number-weighted (primary,
`halo_number`) and mass-weighted (secondary, `halo_mass`), TSC-deposited at each halo's own
periodic center-of-mass. **A degenerate "matter-field" target was built first, caught before
trusting any number, and removed** (see `heft_h3_fit.py`'s own comment): `O_1`'s advected field
trivially EQUALS a matter-field target by construction (both are "deposit these particles with
weight 1"), so that fit always returns `b_1=1, b_other=0` with zero residual -- a tautology, not
a measurement, and a direct instance of this project's own established "estimator-symmetry"
trap (`DIFFERENTIABLE_HALO_COLLAPSE.md` sec 0.3).

**Fit**: constant `b_i` (sec 5.4 variant a), normal equations over ALL modes `k<k_fit`, jointly
over all 5 operators (`O_1` included and fit freely, not pinned to 1 -- its own Fourier content at
`k>0` is independent of the "+1" additive constant, which lives entirely at `k=0` and is excluded
from every fit here).

### Real-space acceptance gate: `alpha_model/alpha_floor <= 1.20` at `k_fit=0.6`

| target | `Lambda/k_Nyq` | `alpha_floor` | `alpha_model` | **`alpha_model/alpha_floor`** | gate |
|---|---|---|---|---|---|
| halo_number (primary) | 0.50 | 1.155e7 | 1.208e7 | **1.0465** | PASS |
| halo_number | 0.75 | 1.254e7 | 1.414e7 | **1.1282** | PASS |
| halo_number | 1.00 | 1.281e7 | 1.412e7 | **1.1019** | PASS |
| halo_mass (secondary) | 0.50 | 3.007e6 | 2.631e6 | **0.8750** | PASS |
| halo_mass | 0.75 | 3.119e6 | 3.912e6 | **1.2545** | **FAIL** |
| halo_mass | 1.00 | 3.406e6 | 4.150e6 | **1.2183** | **FAIL** |

**The primary (number-weighted) target passes at every Lambda tested.** The secondary
(mass-weighted) target passes only at `Lambda=0.5*k_Nyq` and fails at both higher Lambda values --
a real, Lambda-sensitive breakdown localized to the target that weights the rarest, most massive
halos most heavily, consistent with H1.4's own finding that differential (smearing) error GROWS
fastest for the most massive halos.

**Non-whiteness is negative at every single configuration tested** (`-0.21` to `-0.86`) -- `P_err`
DECREASES with k over the fit band rather than increasing, the opposite sign from what the doc's
own framing (`P_err = a0 + a2*k^2`, `a2>0` expected for a genuinely white-plus-derivative-noise
residual) anticipates. This trivially satisfies the literal `<=0.15` gate (a negative number is
`<=0.15`), but is flagged here as a real deviation from the anticipated diagnostic shape, not
silently passed through: the residual power is concentrated at LOW k relative to the fit band,
not high k, for this specific target/operator-basis/`k_fit` combination.

**`k_fit` sensitivity** (halo_number, `Lambda=0.5`): `alpha_model/alpha_floor` = `1.1576` (`k_fit=
0.3`), `1.0465` (`0.6`), `0.9769` (`1.0`) -- model performance IMPROVES relative to the floor as
`k_fit` grows, i.e. the model is comparatively BETTER matched at higher k than at low k for this
metric, opposite to the naive small-scale-deficit expectation. (halo_mass shows the same
non-monotonic-with-`k_fit` pattern at every Lambda.)

**Recovered `b_i` shift** (sec 2's own primary-goal table item, no formal error bars available --
see "What remains"): model `b_i` are systematically LARGER in magnitude than floor `b_i`, same
sign, roughly proportional, at every configuration -- e.g. halo_number/`Lambda=0.5`/`k_fit=0.6`:
floor `b=[2.79, 1.02, 0.24, -0.41, 3.63]` vs model `b=[4.90, 2.94, 0.62, -0.98, 5.55]` (`O_1,
O_delta, O_delta2, O_s2, O_lap`). `O_1` and `O_delta` are strongly collinear at every
configuration (large, same-sign, moving together) -- a real feature of this basis at these k, not
a fitting defect (the metrics that matter, `alpha`/`r(k)`/`P_ratio`, are well-behaved regardless).
Full tables for `k_fit in {0.3,1.0}` and all 6 target/Lambda combinations are in the JSON.

---

## H4 -- redshift space, the 2x2 experiment (sec 6.2)

Full JSON: `results/heft/h4_rsd_2x2.json`. Code: `investigations/heft_h4_rsd.py`. Scoped, per
H6.3's own decisive finding and the doc's own "cheapest high-information experiment" framing, to
the core 2x2 attribution question at ONE representative config (`halo_number` target,
`Lambda=0.75*k_Nyq`, `k_fit=0.4` -- sec 6.4's own redshift-space acceptance-gate value) rather
than the fuller `mu`-wedge/multipole analysis (sec 6.4) or the `f`/`eps_soft`-style exhaustive
grid -- see "What remains".

`Psi_s(q) = Psi(q) + (v_z(q)/(a*H(a))) * z_hat`, LOS fixed along the box z-axis.

| row | `Psi` source | `v` source | `alpha/alpha_floor` | non-whiteness | `max(1-r)` |
|---|---|---|---|---|---|
| H4a (floor) | Quijote | Quijote | 1.0000 | -0.815 | 0.2408 |
| H4b (model) | Hyppm | Hyppm | 0.7870 | -0.609 | 0.2267 |
| H4c1 | Hyppm | Quijote | **1.0356** | -0.855 | 0.2385 |
| H4c2 | Quijote | Hyppm | **0.7688** | -0.577 | 0.2255 |
| H4d | Quijote | Zel'dovich | 0.6819 | -0.345 | 0.2587 |

**H4c1 vs H4c2 answers "is it positions or velocities" decisively: it is velocities.** H4c1
(Hyppm position, Quijote's true velocity) matches the floor almost exactly (`1.036` vs `1.000`,
`max(1-r)=0.239` vs `0.241`) -- position error alone barely moves the redshift-space fit. H4c2
(Quijote's true position, Hyppm's velocity) matches H4b (the actual model) almost exactly
(`0.769` vs `0.787`, `max(1-r)=0.226` vs `0.227`) -- velocity substitution alone reproduces nearly
all of the model's own deviation from the floor. **This confirms the doc's own prediction that
velocity is the binding constraint (sec 1, sec 6.3) -- but the SIGN of the effect on this
aggregate metric is the opposite of the naive expectation**: given H6.3's own `sigma_dv~230 km/s`
finding (20x over budget), a worse `alpha` (more noise) was expected; instead `alpha` improves.
Not resolved further within this session's scope -- flagged as a genuine, unexplained result, not
smoothed over.

**H4b vs H4d is this project's own stated secondary/differentiator claim (sec 2: "the strongest
available claim that Hyppm does something structurally unavailable to the alternative"), and on
this specific metric/config it does NOT hold**: H4d (the cheap Zel'dovich-velocity baseline
snapshot-based work is forced to use) gives `alpha_ratio=0.682`, BETTER than H4b's own exact
nonlinear velocity (`0.787`). Reported plainly: at this configuration, exact nonlinear velocity
advection is not yet demonstrated to beat the Zel'dovich baseline it was meant to beat.

**Redshift-space acceptance gate context** (sec 6.4: `alpha_model/alpha_floor<=1.30` at
`k_fit=0.4`): H4b's own `0.787` clears this specific numeric bound, but per the same caveat as
the real-space gate, a value `<1` here reflects the same sign-reversed non-whiteness pattern (also
seen here: `-0.61` to `-0.86` throughout), not a validated "well within budget" result in the
sense the gate was designed to certify. The `mu`-wedge/orientation-independence and multipole
parts of sec 6.4 were not run (see "What remains").

---

## H5 -- cosmology robustness

**Not run.** Confirmed directly (not assumed) that Quijote's dedicated derivative-sim suite
(`sigma_8^+/-`, `Omega_m^+/-`, `h^+/-`, `n_s^+/-`) is absent from this system:
`/pscratch/sd/c/cjacobus/Quijote/` contains only `fiducial/`, `ICs/`, `latin_hypercube/`, and
`Training/` -- no derivative-pair directory of any kind. This matches, independently, this
project's own prior finding for the identical reason
(`HALO_RESULTS.md`: "Quijote's own dedicated derivative-sim suite is not locally available; an
approximate substitute (regression across the Latin Hypercube ensemble) was built and run for the
BASELINE model only"). Building an analogous LH-regression substitute for the FULL `db_i/dtheta`
+ `sigma_8`-bias endgame test (sec 7.2, "this single number is the programme's result") is a
substantial undertaking in its own right (per-cosmology forward runs + fits across the LH
ensemble) and was not attempted in this session, given H6.3's own decisive, plan-reordering
finding and the effort already spent on H0/H1/H3/H4. See "What remains" for the concrete next
step.

---

## Standing-rules compliance (sec 10)

- Aggregated before ratioing throughout (`power_and_cross`-style shell-sums, never per-mode
  ratios then max'd) -- H1.1/H1.3/H3/H4/H6.3 all follow this.
- Never compared `P(k)` between different-resolution fields on a shared mesh -- the analysis mesh
  is `RES_PARTICLE=512` throughout, matching Quijote's own native particle resolution exactly.
- `max\|P_ratio-1\|` reported with its k (H3, H4) where the metric is meaningful; H1's own
  reported quantities (`sigma_1`, `C_i(k)`, `P_perp/P_target`) are curves, not single maxima, per
  H1.1's own explicit instruction not to collapse them to one number.
- All k thresholds expressed as fractions of `k_Nyq` (`Lambda in {0.5,0.75,1.0}*k_Nyq,part`
  throughout H1.3/H3/H4).
- Every result's config (mesh, Lambda, growth convention, redshift, deposit kernel) is recorded
  once at the top of this document and in each JSON's own metadata -- not repeated per number, but
  never ambiguous.
- Matter-field and halo-field targets are not conflated -- the matter-field target was built,
  recognized as degenerate, and REMOVED (see H3), not silently mixed with the halo-field results
  that are actually reported.
- No claim in `DIFFERENTIABLE_HALO_COLLAPSE.md` is contradicted by anything above. H1.4's
  coherent-vs-differential split is a direct, consistent extension of that document's own HC2
  premise ("right positions, wrong amplitude"), not a reversal of it.

---

## What remains (honest scope statement)

This session executed H0 (all 7 gates), H1 (all 4 sub-parts), H6.3, H3 (the full Lambda x k_fit x
target grid), and H4's core 2x2 attribution -- the phases sec 8's own execution order prioritizes
first, in the order given, up through step 5. Not run, in the order sec 8 lists them:

1. **`s3` fusion (sec 8 step 6)**: not needed -- H5 (the phase this fusion exists to make
   affordable) was not attempted this session.
2. **H5 (cosmology robustness, sec 8 step 7)**: blocked on missing derivative-sim data (confirmed
   directly) and, independently, out of this session's remaining effort budget. The concrete next
   step, if pursued: reuse this project's own established Latin-Hypercube-regression substitute
   (`HALO_RESULTS.md` sec 5) rather than the literal derivative pairs, applied to `dC_delta/dln
   theta` (H1.3's own linear-error coefficient, the doc's own highest-stakes quantity) and to
   `d(alpha_model/alpha_floor)/dln theta`, at the reduced config sec 8 specifies (smallest
   passing `res_pm`, one Lambda, `k_fit=0.4`, 5 realizations/point).
3. **H4d and the optional sixth operator (sec 8 step 8)**: H4d WAS run (see above, as part of the
   scoped 2x2); the optional sixth operator (`O_C`, the A3 collapse score, sec 5.2) was not built.
4. **H4's own fuller sec 6.4 analysis** (mu-wedge binning, orientation-independence of `a0` across
   wedges, `P_0/P_2/P_4` multipoles): not run -- the scoped single-LOS, single-`k_fit` 2x2 above
   answers the doc's own highest-priority sub-question (position vs velocity attribution) but not
   the full redshift-space acceptance gate's `mu`-spread term.
5. **The H1.3/H3 non-whiteness sign anomaly** (measured negative throughout, the opposite of the
   anticipated shape): flagged, not diagnosed. A natural next step is repeating the `a0+a2*k^2`
   fit over a WIDER k range past each `k_fit` to see whether the sign flips back at higher k, or
   whether this basis/target combination is simply not well-described by that two-parameter form
   at any range.
6. **Error bars on any number above**: every result here is a single realization (Quijote fiducial
   sim 0) at a single config. This project's own established practice for exactly this situation
   (`HALO_RESULTS.md`) is a multi-seed or multi-sim repeat before treating a borderline result
   (e.g. the halo_mass gate failure, or the H4b-vs-H4d reversal) as fully settled rather than
   suggestive.
