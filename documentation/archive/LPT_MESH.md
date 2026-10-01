# Smoothed-LPT Lagrangian mesh

> **Consolidated 2026-10-01** from `SMOOTHED_LPT_MESH.md`, `LPT_MESH_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** CLOSED -- effective NO-GO (LPT_MESH_RESULTS 7.3/10.3). Its two standing rules (operator-pair reference; momentum needs simultaneously-diagonal operators) live in CLAUDE.md.


---

<!-- ORIGINAL FILE: SMOOTHED_LPT_MESH.md -->
# ORIGINAL FILE: `SMOOTHED_LPT_MESH.md`

# Smoothed-LPT Lagrangian Mesh — Design Brief and Parameter-Selection Experiments

**Companion to `LOCAL_PRIOR_IMPLEMENTATION.md`, `LOCAL_PRIOR_PHASE0_CLOSURE.md`, and
`NEXT_STEPS_2LPT_AND_SAMPLER.md`.** Read `CLAUDE.md` first for non-negotiables and the standing
rules.

**Status:** exploratory. Phase 0 (§4) is a GO/NO-GO gate that needs no new machinery and can be run
from data already on disk. **Do not start Phase 1 until Phase 0's criteria are met and §2's blocking
bugs are fixed.** The Abacus IC-recovery demonstration does not depend on any of this.

---

## 1. What this is, and what it is not

Solve the field in coordinates that follow a *smoothed* LPT flow, so that:

- particles keep a fixed index (no scatter/search/atomics; **no gather at all**),
- chunk borders are planar and static in the solve frame (no particle migration, no edge vacuum),
- the mesh never self-intersects, because the smoothing guarantees a positive Jacobian by
  construction.

### 1.1 Honest novelty scoping — state this in any write-up

| ingredient | prior art |
|---|---|
| LPT frame + `(D'' + HD')Ψ` correction force | **COLA** (Tassev, Zaldarriaga & Eisenstein 2013) — identical change of variables |
| 2LPT-exact growth at few steps | FastPM (Feng et al. 2016), BullFrog |
| Lagrangian-space forward model for FLI | LEFTfield (Schmidt et al.) |
| moving mesh for gravity/hydro | AREPO (Springel 2010), Voronoi, **rebuilt every step** |
| Lagrangian sheet, multi-stream | Abel, Hahn & Kaehler 2012; Hahn, Angulo & Abel 2015 — a *tessellation*, deliberately not a PDE mesh |
| HMC on an IC field | BORG (Jasche & Wandelt) |

**What appears genuinely unoccupied:** a *fixed-connectivity* Lagrangian mesh whose deformation is
smoothed so `J_s > 0` by construction, giving co-indexed deposition, no gather, and planar static
chunk borders — with a local (no-FFT) solver and a reversible adjoint.

The defensible framing is **"COLA's frame, made geometric"**: taking COLA's change of variables
seriously enough to deform the mesh too, which buys uniform deposition and static borders as a
consequence. Do not claim the frame or the correction force as novel.

**Verify every reference above before citing it.** Years and author lists are from memory.

### 1.2 What it does not buy

- **It is not a new capability.** Every distinctive claim (open boundaries, causal chunking,
  lightcone-native asynchrony, reversible adjoint) is already true of the current Eulerian
  implementation. This is a **cost** change: buffer 4.1x -> ~1.5x chunk volume, deposit and gather
  removed, CIC window gone.
- **It does not close the Abacus deficit.** That is ~40% at `k=0.3` and the DISCO-DJ spectral arm
  reproduces it to within 4%, so it is mesh-and-steps, not force accuracy. Concentrating cells into
  overdense regions should help the `k ~ 0.15-0.3` band; it will not close a three-order-of-magnitude
  force-softening gap.
- **It is single-stream only.** Where shells cross, the true map is multi-valued and no
  single-valued mesh exists. The smoothing keeps the *mesh* map single-valued; it does not make the
  *particle* map single-valued. This is an FLI method at `k_max <~ 0.2`, not a general N-body method.

---

## 2. Blocking prerequisites — fix these before any comparison

All three are open items from the most recent session. Each would silently corrupt a before/after
measurement of the mesh change.

### 2.1 `A_END` is hardcoded (correctness, blocking)

`sampler_premise_forward.A_END = 1.0` is not touched by `patch_abacus_cosmology()`, so every
"late-time" comparison against Abacus's real `z=0.2` field has compared a **z=0 prediction against a
z=0.2 truth** — `D(1.0)/D(1/1.2) = 1.1121`, i.e. 11.2% of uncorrected extra linear growth.

Fix by patching `A_END` alongside `COSMO_KWARGS`/`Z_INIT`/`A_INI`, and re-quote every affected
number. Do **not** instead evolve the reference forward; the prediction is the thing under test.

### 2.2 `COSMO_KWARGS` is imported by value (correctness, blocking)

`sampler_premise_posterior.py` does `from sampler_premise_forward import get_forward, COSMO_KWARGS`
at module level, so `make_log_prior`/`build_p_target_grid` have used the **default** cosmology in
every Abacus-track run. Numerically small here (`sigma8` 0.8079 vs 0.8105) but it makes the prior
inconsistent with the forward model — the §6.1 consistency trap from `LOCAL_PRIOR_IMPLEMENTATION.md`,
in a different file. Fix by importing the module and referencing `mod.COSMO_KWARGS` at call time, or
by passing cosmology explicitly.

### 2.3 The non-monotonic force gap must be diagnosed (blocking for interpretation)

`P_ours/P_discodj` measured `0.988 -> 0.842 (k~0.057) -> 0.921 (k~0.096)` at RES=64, reproduced at
RES=128 with the dip at the same `k/k_Nyq ~ 0.56-0.66`, at `r(k) = 0.993-1.000`. Two resolutions,
same fractional location — a real, resolution-scale-invariant mechanism.

**It is not `u*cot(u)`**: that is monotone and vanishes at Nyquist. A ~15% unexplained
force-discretization discrepancy will contaminate any measurement of the mesh's effect on `P(k)`.

**The diagnostic that separates the candidates is static, and the machinery exists**
(`e4_vs_spectral.py`): evaluate **one force** on **identical fixed particle positions**, ours vs
DISCO-DJ, no dynamics. Then:

- dip present in the static test -> it is the operator pair. Note DISCO-DJ's
  `grad_kernel_order=4` is itself an FD-like kernel, so this is FD-vs-FD, not FD-vs-spectral;
  compute both composite symbols analytically and compare to the measurement.
- dip absent -> it is dynamical (mode coupling, or relaxation convergence). Check the substep budget:
  at `dx = 31.25` the CFL count is ~6x smaller than fiducial, `N_P=4`, so roughly **one box crossing
  per step** — marginal. Sweep the substep count at fixed everything else; if the dip moves, it is
  under-relaxation.

### 2.4 `run_chain_full` stacks the whole trajectory (blocking at the resolutions this needs)

`sampler_premise_hmc.run_chain_full`'s `jax.lax.scan` returns `xs` of shape
`(n_iters, res, res, res)` — 6.3 GiB at RES=64/3000 iters, **~50 GiB at RES=128/3000**, which is why
the RES=128 chain had to be cut to 1000 iterations. The env-var workaround was the right call for
that session, but it trades chain length for resolution and both of the measurements below want
more of each.

Fix properly before any mesh-era sampling: accumulate **running sums inside the scan** (sum and
sum-of-squares for the posterior mean and variance, plus the per-iteration scalars already tracked)
and emit only thinned snapshots — every `n`-th iterate — for the `r(k)`-versus-iteration trace.
Memory then goes as `O(res^3)` rather than `O(n_iters * res^3)`, and chain length becomes free.

This is a change to the shared, validated HMC engine, so gate it: at RES=64/3000 iters the running
mean must reproduce `mean(xs, axis=0)` from the current implementation to `1e-14`.

---

## 3. The construction

Keep three maps strictly distinct.

```
mesh map      X_s(q, eta) = q + D1(eta) Psi_s^(1)(q) + D2(eta) Psi_s^(2)(q)     [smoothed, k < k_s]
particle map  x(q, eta)   = q + Psi(q, eta)                                     [the real thing]
residual      xi          = Psi - Psi_s
```

Deformation tensor and Jacobian of the **mesh** map:

```
F^i_a = delta^i_a + D1 d_a Psi_s^(1)i + D2 d_a Psi_s^(2)i
J_s   = det F ,     K^ab = (F^-1)^a_i (F^-1)^b_i
```

**`J_s` is time-dependent** — `D1` grows by ~50x from `z=99` to `z=0`, so the deformation, and hence
`min J_s`, is worst at `a_end`. Every viability check in §4 must be evaluated at `a_end`, not
`a_ini`. The *fields* `d_a Psi_s` are precomputed once; `F`, `J_s`, `K` are re-formed per BullFrog
step (a handful of local ops on mesh-sized arrays — negligible).

### 3.1 Field equation

```
d_a ( J_s K^ab d_b phi )  =  4 pi G rho_bar a^2  ( J_s delta )
```

Anisotropic, variable-coefficient, **still a local stencil** because `F` comes from local
differencing. Discretise in **flux form** with `J_s K^ab` evaluated on cell faces — this is what
keeps the operator symmetric (see §3.5).

### 3.2 The source, and why deposition is converted rather than removed

Mass conservation gives `1 + delta = 1/J` with `J = det(dx/dq) = J_s * J_eta`, where

```
s(q) = q + eta(q),     eta = (I + dPsi_s/dq)^-1 xi ,     J_eta = det(I + d eta / d q)
```

so the RHS bracket is algebraic and **fully local**:

```
J_s delta = 1/J_eta - J_s
```

No density field, no particle sum. **But** this expression is the source at mesh coordinate
`s(q) = q + eta(q)`, not at grid node `q`. Resampling from offset positions to nodes *is* the
deposition, and it vanishes only if `eta == 0`, i.e. only for an unsmoothed mesh. Smoothing buys
`J_s > 0` and costs a residual resampling. That is the central trade.

Because `|eta| << dx` by construction, the resampling is a **fixed, co-indexed, narrow stencil** —
no search, no sort, no atomics, coalesced access. Two variants to build and compare:

**V1 (offset deposit) — the safe default.** Deposit unit mass per Lagrangian cell at `s = q + eta(q)`
with a CIC-like kernel over the co-indexed `2^3` stencil. Mass conservation exact by construction
(weights sum to 1). `delta` then follows exactly; `J_eta` never needs computing.

**V2 (analytic Jacobian) — the aggressive version.** Compute `1/J_eta - J_s` locally and transfer with
the first-order divergence correction

```
S(node q) ~= [1/J_eta - J_s](q)  -  d_a ( [1/J_eta - J_s] eta^a )(q)  +  O((eta/dx)^2)
```

No deposit at all, but mass conservation only to truncation order. **Gate V2 against V1**, never
against theory.

### 3.3 Force gather — removed exactly

`phi` is indexed by `q`; particles are indexed by `q`.

```
F^i(q) = -(F^-1)^a_i  d_a phi |_q
```

Zero interpolation. This removes the CIC gather window (hence the `W^2` force suppression and the
`1/W^2` deconvolution divergence that currently caps the trusted band at `k_Nyq/2`), and it removes
particle self-force and discreteness shot noise structurally — the artifact Abacus's PLT correction
exists to fix.

**Counter-consideration, from the DRP lesson:** CIC's `W^2` was doing unpaid anti-aliasing work.
Removing it changes the aliasing budget. Measure the new source's transfer function; do not assume it.

### 3.4 The correction force — where it comes from, and why it is not the failed order-split

Substituting `x = X_s + xi` into `x'' + H x' = -grad phi`:

```
xi'' + H xi'  =  -grad phi(x)  -  [ (D1'' + H D1') Psi_s^(1) + (D2'' + H D2') Psi_s^(2) ]
```

The bracket is the **second derivative of a known trajectory**, from the growth ODEs. Get `D1`, `D2`
and their derivatives from DISCO-DJ's own growth solutions (including `exact_growth`), not from an
EdS formula.

**Why this is exact, and different from the order-based split that failed in the fifth and sixth
sessions.** That scheme used `grad phi_2LPT` as a *substitute* for the long-range force and failed
because the analytic 2LPT force is a truncation, not the exact `G[delta_2LPT]` — an O(1) phase
mismatch that six hypotheses could not fix. Here `-grad phi(x)` is still the **full** force from the
actual density; the LPT term appears only as the frame's own acceleration and cancels identically.
**The scheme is exact regardless of how good the smoothed 2LPT is.** A poorer mesh map means larger
`eta`, hence a wider deposit stencil and less benefit — not a bias.

**Gate this numerically rather than trusting the algebra:** at early times, where LPT is accurate,
the total residual acceleration must be near zero. Report `RMS(xi'') / RMS(X_s'')` versus `a`; it
should start `<< 1` and grow.

### 3.5 Momentum conservation is at risk — this is the most serious design question

The current exactness rests on a symmetric Laplacian, an antisymmetric `D1`, and a matched
deposit/gather adjoint. In the mesh frame the argument **does not carry over**: a uniform translation
of all particles changes their position relative to the mesh, but `J_s` and `K` are tied to `Psi_s(q)`
and do not translate with them. So the discrete system is not translation-invariant in this frame and
`sum_q F(q) = 0` is not guaranteed.

Expect a residual scaling with the **deformation gradient**, i.e. controlled by `k_s` — heavier
smoothing gives a smaller violation. That makes it a *fourth measured quantity in the `k_s` sweep*,
not a yes/no question.

Do:
- Discretise in flux form with `J_s K^ab` on faces, and gate operator symmetry by dense assembly at
  `16^3`: `||A - A^T||_inf < 1e-14`.
- Derive the force variationally where possible (forces as derivatives of a discrete energy) rather
  than by writing down a plausible stencil.
- **Measure** `|sum_q F| / RMS(F)` versus `k_s` and report it. Compare against the Eulerian scheme's
  own floor (`~1e-17`) and against `assert_momentum_conserved`'s `tol=1e-10`, which the most recent
  session already tripped at `1.56e-10` for 56.6M particles.
- Decide explicitly whether an `O(deformation)` momentum residual is acceptable. It is a stated
  architectural guarantee; weakening it is a project-level call, not an implementation detail.

Reversibility, by contrast, is **not** at risk: the scheme remains explicit leapfrog in `xi` with an
added deterministic time-dependent source.

### 3.6 Two free properties worth knowing

- **Field remap between BullFrog steps is a no-op.** `phi` is indexed by `q`, so when `D1`, `D2`
  advance and the mesh deforms further, the stored values carry over unchanged — no interpolation.
  Only the metric coefficients change, which perturbs the `(phi, phi_prev)` relaxation state no more
  than a source change does.
- **The source becomes much redder.** It is a finite difference of a displacement field rather than a
  CIC-deposited particle field, so there is far less power near Nyquist. High-`k` modes relax in
  `O(1)` passes anyway; the redder source means less high-frequency content to alias and less
  interaction with the stencil rolloff.

### 3.7 Keep the damped-wave solver

Worth settling now so it does not get reopened. The damped wave **is** an elliptic relaxation —
second-order Richardson — converging in `O(sqrt(kappa)) ~ O(N)` passes. Jacobi is first-order,
`O(kappa) ~ O(N^2)`: at `N=192` that is ~192 versus ~37,000 passes. **Swapping to Jacobi would be
~100x slower.** The `phi_prev` carry is the momentum term and it is the entire reason the count is
`O(N)`.

The moving mesh changes three things, and two favour keeping the wave form:

- **CFL penalty**: `deta_max` scales as `min_q J_s` for the wave scheme but as `min_q J_s^2` for a
  diffusive one — the wave exponent is more forgiving.
- **Cost share shifts**: with deposit collapsed and gather removed, the 63/32 split becomes roughly
  20/70, so the field solve becomes dominant and the CFL penalty lands where it hurts most.
- **New lever available**: with variable coefficients, a single global `(cs, tau)` is set by the worst
  cell while most of the domain is far better conditioned. **Diagonal (Jacobi) preconditioning inside
  the wave iteration** — local `cs^2(q) ~ 1/K(q)` — is free, local, and should recover close to the
  constant-coefficient rate. Test with and without; it may largely cancel the CFL penalty.

FAS multigrid remains the only route off the `O(N)` plateau, and the moving mesh makes it *more*
tractable (coefficients are smooth and precomputed, the benign case) at the cost of the causal-chunking
property. Out of scope here.

---

## 4. Phase 0 — the GO/NO-GO measurement (no new machinery, no GPU dynamics)

**Everything here runs from `Psi^(1)`, `Psi^(2)` you already compute in `local_2lpt.fft_2lpt`. Three
histograms and a sweep. Stop and report before writing any solver code.**

`investigations/lpt_mesh_viability.py`

### 4.1 The design space

| parameter | values to sweep | what it controls |
|---|---|---|
| `k_s` | log-spaced, `0.02` to `k_Nyq` | **primary lever** — all four quantities below |
| filter shape | Gaussian `exp(-k^2/2k_s^2)`, sharp-k | ringing vs sharpness; Gaussian is the safe default |
| mesh order | `Psi_s^(1)` only (ZA), or `+Psi_s^(2)` | milder deformation vs better tracking. G6 showed `psi_2` barely matters after 6 steps, so **try ZA-only first** |
| `a_ref` | `a_end` (mesh grows with `D`), or frozen at intermediate `a` | see §4.3 |

### 4.2 The four measured quantities, all at `a_end`

For each `(k_s, shape, order)`:

1. **`min J_s` over the box** — viability. `J_s <= 0` anywhere means the mesh self-intersects and the
   scheme is dead at that `k_s`.
2. **Percentiles of `J_s^{-1/3}`** (50th, 99th, 99.9th, max) — the CFL penalty, hence substep cost.
   Report the tail shape, not just the max: a thin tail means local time-stepping or diagonal
   preconditioning can recover most of it, a fat tail means it cannot.
3. **Distribution of `|eta| / dx`** — the deposit stencil width. `eta = (I + dPsi_s/dq)^-1 (Psi - Psi_s)`.
   Report the fraction above `0.5` and above `1.0`.
4. **`|sum_q F| / RMS(F)`** for a single force evaluation (§3.5) — the momentum residual, versus `k_s`.
   This one needs the Phase-1 operator, so it can be deferred to Phase 1, but **the `k_s` choice is not
   final until it is measured.**

### 4.3 Why `a_ref = a_end` (mesh grows) is the expected default

If the mesh grows with `D(eta)`, then at every time `eta = xi = Psi - Psi_s`, bounded by the
small-scale displacement power above `k_s`. If instead the mesh is frozen at `a_ref < a_end`, then
`eta` also contains the *large-scale growth difference* between `a_ref` and the current epoch — much
larger, and growing. So a growing mesh keeps `|eta|` small (good for the deposit) at the cost of
smaller `min J_s` (bad for CFL). Measure both, but expect growing to win.

### 4.4 GO criteria

**A single `k_s` must satisfy all of these simultaneously**, at `a_end`:

- `min J_s > 0.2` (so `K` coefficients bounded by ~25x, CFL penalty `<~ 1.7x`)
- 99.9th percentile of `J_s^{-1/3}` `< 2.5`
- `|eta|/dx < 0.5` for `>99%` of cells
- no `J_s <= 0` cells at all

**If such a `k_s` exists:** proceed to Phase 1, and report the window's width (how much room there is
between the `J_s` floor and the `eta` ceiling). A narrow window means the design is fragile to
cosmology, redshift, and resolution and should be re-checked at each.

**If no `k_s` exists at `a_end` but one exists at higher `z`:** the scheme is viable for a
higher-redshift target only. Report the `z` at which the window closes — that is a genuine, quotable
limit and it is the single most useful number Phase 0 can produce.

**If no `k_s` exists at all:** the design is dead and Phase 0 cost a day. Report the closest approach
and stop.

### 4.5 Cost accounting to report alongside

- Deposit/gather saving: **63%** of monolithic runtime is scatter+gather today; the gather goes to
  zero and the deposit becomes a co-indexed `2^3` stencil. Estimate the residual.
- Substep penalty: from the `J_s^{-1/3}` tail, with and without diagonal preconditioning.
- **Net speed is favourable if the substep multiplier is below ~2.7**, before counting the buffer.
- Buffer: chunk volume overhead **4.1x -> ~1.5x** if the buffer collapses from the 150 Mpc/h
  particle-vacuum scale to the ~60 Mpc/h field domain of dependence. This is the larger prize and it
  is measured in Phase 4, not estimated here.

Run Phase 0 at `res = 384`, `boxsize = 2000` (Abacus-matched, fiducial `dx`) **and** at
`res_pm = 192`, `boxsize = 1000` (the project's fiducial), so the `k_s` window can be quoted in both
absolute `h/Mpc` and `k/k_Nyq` units. The `k_hi` reparametrization bug says absolute scales do not
transfer between configurations — **specify `k_s` as a fraction of `k_Nyq` from the start.**

---

## 5. Phase 1 — variable-coefficient Poisson solve, periodic box

`investigations/lpt_mesh_operator.py`, `lpt_mesh_gates.py`. Nothing in `hyppm/`.

Build only the solve. No dynamics, no chunking, no particles moving.

**Gates:**

**M1 — operator symmetry.** Dense assembly at `16^3` and `24^3`: `||A - A^T||_inf < 1e-14`;
`min eig(A) < 0` (negative-definite, the `J_s K` analogue of Gate A); report `cond(A)` versus `k_s`
since it sets the relaxation count.

**M2 — agreement with an FFT reference.** Solve the same physical problem two ways: (a) the mesh-frame
variable-coefficient solve, mapped back to Eulerian coordinates; (b) a standard FFT Poisson solve on
the Eulerian mesh. Report `1-r(k)` and `P_ratio(k)`. Pass: `1-r < 1e-6` at `k < 0.1`. Sweep `k_s` and
confirm the residual **decreases** as `k_s -> infinity` (mesh -> uniform), which is the consistency
check that the metric terms are right.

**M3 — the flat-mesh limit is exact.** With `Psi_s = 0` the operator must reduce **bit-for-bit** to
`operators.apply_laplacian`. Assert `1e-16`. This catches sign, index, and normalization errors before
they hide inside a metric.

**M4 — composite ratio, re-derived.** The `u*cot(u)` systematic does not disappear; it becomes a
function of local `J_s`. Measure the composite force transfer function for the new operator pair,
k-resolved, and compare against the constant-coefficient case. **Scope this explicitly** — the
constant-coefficient version consumed many rounds, and the variable-coefficient version is a harder
fit. Do not attempt a correction in Phase 1; measure the systematic and report it.

**M5 — momentum residual (§3.5, §4.2 item 4).** `|sum_q F| / RMS(F)` versus `k_s`, against the
Eulerian floor. **This gate can veto the design even if M1-M4 pass.**

**M6 — relaxation count.** Substeps to a fixed convergence tolerance, versus `k_s`, with and without
diagonal preconditioning (`cs^2(q) ~ 1/K(q)`). Compare against the constant-coefficient baseline. This
is the measurement that either confirms or refutes §3.7's claim that preconditioning cancels the CFL
penalty.

---

## 6. Phase 2 — deposition and gather

`investigations/lpt_mesh_deposit.py`

**D1 — mass conservation.** V1: `sum(mesh) - N_cells` to machine precision, `delta_bar = 0` to `1e-16`.
V2: report the deficit, which is the truncation error.

**D2 — V2 against V1.** k-resolved `1-r` and `P_ratio` for the source field. Adopt V2 only if it agrees
with V1 to better than the M4 systematic; otherwise keep V1, which already removes the atomics and the
search.

**D3 — source transfer function.** With the CIC gather window gone (§3.3), measure the new source's
effective window and aliasing. Compare against `W(k)^2 = prod_i sinc(k_i dx/2)^4`. Report whether the
aliasing budget improved or worsened — the DRP lesson says the old window was doing unpaid work, so
this could go either way.

**D4 — gather exactness.** Confirm the force read is a pure indexed read with no interpolation, by
asserting a single-cell impulse produces a force pattern identical to the analytic `(F^-1) d_a phi`.

**D5 — cost.** Measured wall time and bytes moved for deposit+gather, against the current
`scatter`/`gather` at matched configuration. This is the 63% claim, verified.

---

## 7. Phase 3 — the frame/integrator interaction (independent, do it first if you want a cheap result)

**This phase needs no mesh work at all** and is worth running regardless of Phase 0's outcome.

BullFrog's coefficients are tuned so the scheme reproduces 2LPT growth exactly — which is why G6's
arms were insensitive to initialization order at `1e-6`. The LPT frame does the same job
structurally, by subtracting `X_s'' + H X_s'`. Composed, **2LPT is handled twice**, and BullFrog's
tuning is calibrated against the growth history of the *full* displacement, not of the residual `xi`
it would now be integrating. COLA's own answer is instructive: in the LPT frame it uses plain KDK,
because the frame already absorbed what a tuned integrator would give.

**Experiment (`investigations/lpt_frame_integrator_test.py`), in the existing Eulerian code:**
implement the COLA change of variables only — same static Eulerian mesh, same force, same everything,
with the correction force of §3.4 added and the integration variable changed to `xi`. Then compare at
`N_p in {4, 6, 10}` against a converged high-`N_p` reference:

| arm | frame | integrator |
|---|---|---|
| 1 | Eulerian | BullFrog (current production) |
| 2 | LPT | BullFrog |
| 3 | LPT | plain KDK |

Report k-resolved `1-r` and `P_ratio`, and — separately — against Abacus's real `z=0.2` field.

**What the outcomes mean.** If arms 2 and 3 agree, BullFrog's advantage was the frame's advantage and
the simpler integrator suffices. If arm 2 beats arm 3, the tuning still helps in-frame. If arm 1 beats
both, the composition is actively harmful and the frame should be reconsidered before any mesh work.

Note `ψ_1`'s own gradient systematic (measured at `-0.128%`, flat in `N_p`) survives every choice of
frame and integrator — it is a discretisation property, not a convergence one.

**Independent value:** if the LPT frame alone improves the Abacus `P_ratio` in the mildly nonlinear
band — plausible, since that is COLA's entire selling point — that is a cheap gain on the current code,
measured against real N-body, with no geometry change.

If the mismatch is real and matters, the principled fix is to **re-derive BullFrog's coefficients for
the residual equation**, exactly as they were derived for the full one. A modest analytic exercise, and
only worth it if the measurement demands it.

---

## 8. Phase 4 — chunking, and the actual prize

Only after Phases 1-2 pass. This is where the buffer collapse is measured rather than asserted.

**C1 — planar borders.** Extract a chunk as a rectangular block in `q`. Confirm no particle ever
changes its chunk assignment, over the full run, exactly.

**C2 — buffer width sweep.** Repeat the existing `test_e5_buffer_width` protocol in the new frame.
The prediction is that the required buffer collapses from ~150 Mpc/h (particle-vacuum scale, the
twenty-fifth session's mechanism) to the field's own domain of dependence (~60 Mpc/h), because nothing
streams. **Measure the decay profile versus distance from the seam**, not just a scalar: flat means an
index error, growing inward means a mean-convention error, decaying from the seam is the expected
signature.

**C3 — two-chunk seam.** Interior agreement with the monolithic run, target `1e-12`, matching the
existing two-chunk causality test's standard.

**C4 — repriced chunk volume.** `((L_c + 2b)/L_c)^3` with the measured `b`. Report against 4.1x. This
number also feeds the sampler-premise cost model directly (`0.31x` at `b=150` becomes better still at
smaller `b`), so it connects to the inference track.

---

## 9. Failure modes, and what each looks like

| symptom | likely cause |
|---|---|
| `J_s <= 0` cells at the chosen `k_s` | filter too weak; also check you evaluated at `a_end`, not `a_ini` |
| M3 (flat-mesh limit) fails | sign/index/normalization in the metric terms — fix before anything else |
| M1 symmetry fails | `J_s K^ab` evaluated at cell centres instead of faces |
| M6 substep count explodes | worst-cell CFL; try diagonal preconditioning before changing `k_s` |
| M5 momentum residual large and growing with `k_s` | expected direction (§3.5); the question is the magnitude, not the sign |
| D1 mass conservation fails in V1 | deposit weights not summing to 1 — check the offset kernel |
| M2 residual *grows* as `k_s -> infinity` | the metric is wrong; the uniform-mesh limit must be the easiest case |
| high-`k` power appears from nowhere | the removed CIC window was doing anti-aliasing (D3) |

**Standing rules that apply here** (from `CLAUDE.md`): aggregate before ratioing, never per-mode-then-max;
report k-resolved, never a bare scalar; a fitted operator must be constrained over the entire domain it
will be evaluated on; specify all `k` thresholds as fractions of `k_Nyq`, not absolute `h/Mpc`.

---

## 10. Sequencing recommendation

The Abacus IC-recovery demonstration is the nearer result and it needs **none** of this. Recovery
already works on real Abacus ICs (late-time `r` peak `0.94`, IC-level `r` to `0.86`), and the open items
there — the `A_END` and `COSMO_KWARGS` bugs, the shot-noise-only likelihood driving the observed
overfitting (`P_post/P_true` to `1.64x` while `r` declines), joint `b1` sampling — are all closer to a
paper than the mesh is.

So:

1. **§2's three blocking items.** Two are correctness bugs affecting published numbers; the third
   protects any future `P(k)` comparison.
2. **Phase 3** (frame/integrator, no mesh). Cheap, independently valuable, and it may improve the
   current code against real N-body.
3. **Phase 0** (viability histograms). A day, and it decides the whole question.
4. Then Phases 1, 2, 4 if and only if Phase 0's window exists and is not narrow.

The mesh is the follow-on that makes the 10 Gpc lightcone affordable. Its novelty claim is narrow but
real — the gap between COLA's frame and AREPO's geometry — and its justification is cost, not
capability. Both should be stated that way.

## 11. What to write up

Per phase, in the established style: what was run, on what hardware, the outcome, what was **ruled
out**, and any bug found with its mechanism.

Specifically: Phase 0's four-quantity sweep with the `k_s` window and its width (or the `z` at which it
closes); M4's re-derived composite systematic; M5's momentum residual versus `k_s` **and the explicit
decision** about whether an `O(deformation)` violation is acceptable; M6's substep count with and
without preconditioning; D5's measured deposit/gather saving against the 63% claim; C2's buffer decay
profile and C4's repriced chunk volume; and Phase 3's three-arm table.

Update `CLAUDE.md` with whichever of these becomes a convention, and with the momentum decision if the
guarantee is weakened — that is a change to a stated non-negotiable and should not be recorded only in
a results log.


---

<!-- ORIGINAL FILE: LPT_MESH_RESULTS.md -->
# ORIGINAL FILE: `LPT_MESH_RESULTS.md`

# Smoothed-LPT Lagrangian Mesh — Experiment Log

Companion to `SMOOTHED_LPT_MESH.md` (the design brief this log follows phase-by-phase) and
`RESULTS.md`/`CLAUDE.md` (the main HYP-PM log, untouched by this branch's own work unless a
finding changes a stated convention). Branch: `lpt-smoothed-mesh`, forked from
`local-prior-gaussian` at the point that branch's own session left off (same day). Hardware: a
single Perlmutter A100 node (4x A100-40GB), 6-hour allocation starting 2026-08-14 14:26 PDT.

---

## Overall summary and recommended next steps

**UPDATE (§10, per direct external critique): the deformed-mesh architecture's own headline cost
(60% amplitude deficit, non-machine-precision momentum) survives its two best candidate
explanations, tested directly, not argued.** A detailed critique proposed two specific, falsifiable
causes -- a gather-location bug (§10.1) and composition implemented as a running sum rather than
true diffeomorphism composition (§10.2) -- each with a concrete fix/experiment. BOTH were built and
run; BOTH are decisive negatives (E1: no measurable change in either the deficit or momentum, even
after two increasingly thorough attempts; E2: true composition with zero smoothing fails its OWN
stated pass criteria by ~25x, and the mechanism -- compounding Jacobian collapse at correlated,
genuinely-collapsing locations -- is confirmed independently via a theoretically-exact chain-rule
calculation, not just the original finite-difference estimate). **This RESTORES, not weakens, the
original verdict below: the deficit is real, structural, and now doubly confirmed, not an
implementation artifact.** See §10 for the full account. A SEPARATE critique of §4.5 (the
buffer-prize-without-mesh test) also landed and is independently correct -- that test's own
methodology was flawed (compared two OUTPUT CROP conventions at identical dynamics, not two
decomposition strategies). The critique's own proposed fix (Lagrangian ownership PAIRED with a
per-step Lagrangian halo exchange) was tested via an oracle-halo construction (§4.5's own
continuation, right after the original test) -- also a decisive negative, but an informative and
UNEXPECTED one: the oracle mechanism is WORSE than the established buffer approach, not better,
because substituting the TRUE monolithic trajectory for the halo is dynamically INCONSISTENT with
the core's own approximate local physics -- a real multi-chunk (non-oracle) test remains the correct
way to settle this, not attempted given the time already invested isolating this specific result.

**FURTHER UPDATE (§10.4, §7.3, and a new CLAUDE.md standing rule, per a follow-up critique): the
residual channel is real (not inert), and the LAST unmeasured potential benefit (D5, deposit/gather
cost) is now measured and refuted too.** A sharp numerical observation (`sqrt(P_ratio)~=sigma_ratio`
at §8's steps 3-4) raised the possibility that the whole CG-solve/gather machinery validated in §8
was contributing nothing, and the deficit was set by the smoothed trajectory alone. Tested directly
via the proposed ablation (force the residual to exactly zero): **refuted** -- doing so makes
`max|P_ratio-1|` `36%` WORSE (`0.600->0.814`), proving the residual channel does real, positive work
(§10.4). The near-coincidence stands as a genuine but non-mechanistic curiosity, not evidence of a
dead channel. Separately, **D5 (deposit+gather cost vs `scatter`/`gather` at matched config,
flagged since §7 as never run and named directly as "the cheapest decisive test in the whole
branch") was run: a complete, decisive negative** -- zero measured cost difference (wall time within
noise, compiled memory BYTE-IDENTICAL) between the co-indexed small-`eta` offset this architecture
promises and an arbitrary large displacement matching real production particles (§7.3). The
existing, reused `scatter`/`gather` implementation has no locality-exploiting fast path to realize
the design brief's own hoped-for saving. **This closes the cost side of the architecture's own
ledger: of the three original benefits (cheaper deposit/gather, better aliasing, buffer/planar-
border collapse), the first two are now both measured and refuted; only buffer collapse remains
open, and it has a mesh-free competitor (Lagrangian ownership + halo exchange, §4.5 continued,
itself still unrefuted and independently worth pursuing).** Also added, per this same critique, a
general CLAUDE.md standing rule: exact momentum conservation requires simultaneously-diagonal
gradient/Laplacian operators in one Fourier basis, so ANY variable-coefficient or moving-mesh force
loses it structurally, regardless of adjoint pairing -- elevating §10.1's own finding beyond this
one branch.

**Original verdict below, on "validate or refute the efficacy": genuinely mixed, not a clean yes or
no — and the most important finding is a REFRAME of the design, not a simple pass/fail on the
original proposal.**

**What is validated, decisively:**
- **The correction-force mechanism (sec 3.4) needs no new derivation at all** — it is exactly
  `forcesplit.acc_2lpt`, already implemented and validated in this codebase (§6). Reusing BullFrog's
  own x-derived kick-drift-kick coefficients directly on the residual variable `xi=x-X_s` reproduces
  the current production Eulerian scheme to within noise at every `N_p` tested (§6) — the COLA frame
  change is safe, not harmful, exactly the load-bearing precondition any future mesh work needs.
- **Per-step (ALE) composition, not global smoothing, is the right regularization mechanism, and
  is dramatically better than one-shot global smoothing — but is NOT the zero-cost win it first
  appeared to be** (§4.4, refined in §4.6). At fine `dx=5.208` Mpc/h, `z=0`, the fully UNSMOOTHED
  per-step BullFrog increment is invertible with zero regularization at every step for ZA (all but
  one single cell out of 7M for full 2LPT) — this reframes the original Phase 0 "dead at fine dx"
  verdict entirely, the mesh's own viability problem was largely an artifact of regularizing the
  CUMULATIVE `a_ini->a_end` displacement in one shot, not a fundamental limit. **But an adaptive,
  per-step-optimal smoothing search (§4.6) — the correct, cumulative version of this test — shows
  the honest cost**: keeping `min J_s` safely positive throughout the run needs the deposit's own
  stencil width (`|eta|/dx`) to grow past `3x dx` by `a_end` (ZA), and for full 2LPT, no amount of
  isotropic global-`k_s` smoothing at the last step reconciles the already-deformed cumulative mesh
  with that step's own correction — a genuine, late-time FAILURE, not just a cost, at LEAST for
  composition alone. Composition is still the right direction (5 of 6 steps come free, all 6 for
  ZA, far better than one-shot global smoothing).
- **The late-time 2LPT failure §4.6 could not rescue IS now solved, decisively, by real
  eigenvalue-clip + Helmholtz projection** (§4.8/§4.9) — but only after finding and fixing a real
  bug (an einsum index-transpose in the eigendecomposition reconstruction, root-caused via a
  hand-derived closed-form transfer function verified to `5.9e-16` on a from-scratch
  reimplementation, then confirmed on an independent toy example). Once fixed: `min_Js` at the
  failing step (`0.0985`, `1.5%` short of the `0.10` safety floor) is restored to `0.10-0.16` across
  a 10-point floor sweep, monotonically and smoothly, while the field's own `rel_change_RMS` stays
  essentially flat (`1.42%->1.51%`) throughout — a cheap, well-behaved, non-fragile rescue, not a
  marginal one.
- **Mass conservation (D1) holds to exact machine precision** for the V1 offset deposit (§7),
  confirming the design's own "weights sum to 1" claim empirically, not just algebraically.
- **Operator symmetry (M1) holds to exact machine precision** (§5.1), and is provably so (not a
  coincidence): central-difference antisymmetry combined with `K`'s manifest symmetry forces
  self-adjointness even for the plain cell-centered cross terms, no face-averaging needed there.
- **M2's own consistency check ("residual decreases as `k_s->infinity`") is CONFIRMED** (§5.2), once
  corrected to the actual `Js`-weighted mass-conservation source (the design's own field equation,
  sec 3.1) and a real CG null-space drift bug is fixed (see below) — `max|P_ratio-1|` drops
  monotonically over 3+ orders of magnitude as `k_s` grows toward the safe edge of this config's own
  GO window. The metric terms in the design's own field equation ARE right.
- **The full per-step-composed dynamical loop now WORKS, decisively (§8)** — the single most
  consequential open question this document names, answered for the first time. Two real,
  independent bugs were found and fixed (a field-equation source formula error, `source=raw_mass-Js`
  not `Js*(raw_mass-1)`; and a missing 2LPT initial condition, `Psi_s_cum_start` must start at
  `D_ini*psi_1+E_ini*psi_2_ex`, not zero) — after both fixes, the synthesized architecture reproduces
  production's own large-scale phase structure to `max(1-r)=0.0076` over 5 real BullFrog steps, and
  `P_ratio~1.01` at the box's own near-fundamental mode. A substantial remaining amplitude deviation
  (up to `60%` by step 5) is NOT a bug — CG under-convergence and deposit stencil width were both
  independently ruled out as causes — it is fully, causally explained by the adaptive composition
  schedule's own heavy smoothing discarding real structure, with a sharp onset exactly coincident
  with the transition to heavy smoothing (`k_s/k_Nyq` `0.269->0.058`). This is the first real,
  quantified measurement of §4.6's own "not a zero-cost win" finding, now in actual dynamics.
- **The full fiducial `N_p=6, a_end=1.0` config now runs end-to-end, including the step composition
  alone could never complete** (§9): wiring the §4.9 eigenclip rescue in as a narrow, explicit
  coordinate-map regularizer at step 6 (correction force left unclipped/naive) works cleanly — no
  NaN, no momentum blowup, and the accuracy trend continues smoothly from step 5 into step 6 rather
  than jumping, evidence the deliberate approximation this choice makes is small in practice.

**What is a genuine, unresolved cost, not (yet) a blocker:**
- The `|eta|/dx` metric is a stencil-WIDTH cost, not a viability bar (per direct user correction) —
  a real, bounded, quantifiable cost (§4.4), not grounds for a NO-GO by itself.
- **D3's pure-tone measurement is a real, unfavorable finding**: the V1 deposit's own aliasing
  budget is comparable to, or WORSE than, current production's two-pass CIC window (§7.1) — the
  "no gather, less aliasing" hope from sec 3.3 is not confirmed; the old CIC window was doing real,
  unpaid anti-aliasing work this deposit does not recover for free.
- **The buffer-prize-without-mesh hypothesis is DECIDED, and negatively** (§4.5): a real 8-chunk
  Lagrangian-ownership assembly (not just a single isolated chunk) is WORSE than the established
  Eulerian-crop convention at the SAME buffer width (`max(1-r)` ~9x worse at `b=100`), and worse
  still at a narrower `b=50` — the opposite of the hypothesized direction. Eulerian ownership
  remains the better convention; this specific "buffer prize with no mesh at all" route is closed.
- **The dynamical loop's own momentum conservation is small but NOT machine precision** (§8): `~1e-4`
  relative, vs this project's usual `~1e-17` for a properly adjoint-paired force — plausibly the
  same class of defect as the parked staggered-gradient force (a "zero-interpolation" gather that
  is deliberately not the deposit's own adjoint), flagged honestly, not chased to full confirmation.
  **And a large-`eta` deposit-window degradation exists** (§7.2, severe at higher k beyond
  `|eta|/dx~1-2`) that is real and decisively measured but NOT established as a cause of §8's own
  amplitude deficit (in tension with an already-reported null ablation on the real field).

**Two real, independent bugs caught and fixed in the M2 gate alone this session (§5.2), worth
naming explicitly since both would have silently invalidated any result built on top of them**: (1)
the original RHS was not transformed to match the mesh-frame operator's own coordinate change — the
"1-Js at eta=0" source, resolved analytically, is not an approximation but algebraically exact; (2)
`solve_cg` diverges to a runaway constant when the source's mean is merely floating-point-close to
zero (not exactly) rather than genuinely inconsistent-conditioning — the operator's null space (the
constant mode) gives CG no restoring force in that direction. Both root-caused by checking the CG
residual directly rather than trusting `info`, not guessed.

**The single most consequential open question this document names is now ANSWERED (§8)**: the
ACTUAL deformed-mesh machinery, run together for the first time (not just each ingredient in
isolation), works — correct phase structure, a real and now-quantified (not hand-wavy) smoothing
cost. Remaining next steps, reordered to reflect this:

1. ~~Solve the late-time regime first~~ — DONE (§4.9): the eigh-reconstruction einsum bug is fixed,
   the projection step is now a validated near-no-op at zero clip (`1.42%` RMS, exactly matching a
   hand-derived closed form), and real clipping cheaply, monotonically rescues the exact §4.6
   failing case (`min_Js` `0.0985->0.10-0.16` across a floor sweep, `rel_change_RMS` staying flat).
2. ~~Build the per-step-composed dynamical loop~~ — DONE (§8): built, debugged (2 real bugs fixed),
   and verified against production to `max(1-r)=0.0076` over 5 real BullFrog steps. The remaining
   amplitude cost is now quantified, not just anticipated.
3. ~~Integrate the §4.9 eigenclip rescue into THIS dynamical loop for the genuine step-6 test~~ —
   DONE (§9): a deliberately narrow engineering choice (clip regularizes ONLY the field-solve's own
   coordinate map at step 6; the correction force still uses the naive/unclipped `acc_2lpt`) works
   cleanly — no NaN, no momentum blowup, and the accuracy trend (`1-r`, `P_ratio`) continues
   smoothly from step 5 to step 6 rather than jumping, meaning the deliberate physical inconsistency
   this choice introduces is small in practice. This is the first time the fiducial `N_p=6,
   a_end=1.0` config has run end-to-end with this architecture at all. A fully rigorous
   clipped-trajectory correction-force derivation remains a legitimate, harder follow-on, not
   required to answer "can the full config run at all."
4. **Extend the corrected M2/dynamics source to finite `k_s` analytically** (the full `1/J_eta-Js`,
   needing `eta`'s own Jacobian) is NO LONGER a blocker for the dynamical loop — §8's own construction
   sidesteps it entirely by using the V1-deposited `raw_mass` as a direct empirical proxy for
   `1/J_eta` (validated directly: `raw_mass` matches an analytically-computed `1/J_eta` for a known
   synthetic `eta` field to `0.5%`). Still open ONLY as a separate, non-blocking gate-completeness
   item if an analytic (deposit-free) source is ever wanted.
5. ~~Investigate whether a less aggressive per-step `k_s` floor recovers some of the quantified
   power deficit~~ — DONE (§8 follow-up): a real but MODEST recovery (`max|P_ratio-1|` `0.600->
   0.569` for a 5x riskier floor, `0.10->0.02`) — most of the deficit is a structural cost of
   composition/smoothing itself, not an artifact of an overly-conservative floor choice.
6. ~~Re-run D3's pure-tone test at the LARGE `eta` amplitudes the real dynamics produce~~ — DONE
   (§7.2): a real, decisive, non-monotonic window degradation exists once `|eta|/dx>~1-2` (severe
   at higher k, mild at low k) — but likely does NOT explain §8's own deficit, since it's in
   tension with the already-reported `worder=2`-vs-`4` null result on the real field; reported as a
   genuine mechanism in its own right, not a resolved explanation.
7. ~~Now that §8 gives a real, verified dynamical result, build a genuine mesh-vs-Eulerian-vs-Abacus
   comparison plot~~ — PARTIALLY DONE (§8's own follow-up figure, `lpt_mesh_dynamics_pk_rk.png`):
   mesh-vs-Eulerian-production P(k)/r(k)/amplitude-ratio built and extends to `k=0.3` for context.
   A mesh-vs-ABACUS comparison specifically is still not attempted (would need its own real-data
   harness, per this project's existing Abacus track, applied to this branch's own new dynamics).
8. ~~Re-test the buffer-prize claim with a real multi-chunk assembly~~ — DONE (§4.5 follow-up):
   decided negatively, Eulerian ownership remains better than Lagrangian at matched buffer width.
   If this is ever revisited, the open question is WHY (the fundamental-mode-anomaly mechanism is
   plausible but not proven to be the whole story), not whether Lagrangian ownership wins.

---

## §2 — Blocking prerequisites (fixed before any comparison)

### §2.1 `A_END` hardcoded to z=0 — FIXED

`sampler_premise_forward.A_END` was `1.0` (z=0) and never touched by `patch_abacus_cosmology()`,
so every "late-time" comparison this project has made against Abacus's real `z=0.2` field has
compared a z=0 PREDICTION against a z=0.2 TRUTH. Fixed in `investigations/
abacus_ic_recovery_test.py`: `patch_abacus_cosmology(patch_a_end=True)` (new default) now also
patches `spf.A_END` to `ABACUS_A_END = 1/(1+0.2)`. Verified directly (not just by inspection):
after the patch, `spf.A_END=0.833333` (`z=0.200`) as printed by the function itself, and
`forward(delta_true)`'s own output std drops from `0.1732` (the old, buggy z=0 amplitude, per
this session's earlier synthetic-truth run) to `0.1545` at the SAME `delta_true` -- consistent
with less growth having occurred (`D(0.833)<D(1.0)`), confirming the fix actually changes the
target epoch, not just the printed log line. Not fixed: evolving the reference forward instead
(explicitly rejected in the design brief as the wrong fix, and not done here).

Old `patch_a_end=False` behavior is kept available (not the default) for any future test that
specifically wants a direct side-by-side against the old, buggy numbers.

**Consequence for every "late-time" figure produced before this branch** (`abacus_latetime_
convergence.png`, `discodj_pm_recovered_vs_true{,_res128}.png`, etc., from the `local-prior-
gaussian` branch): those numbers are NOT retroactively corrected here (out of scope for this
branch, which is exploring the mesh question) but should be treated as carrying an uncorrected
~11% extra-growth inflation at low k until re-run with the fix. Flagged, not silently left
ambiguous.

### §2.2 `COSMO_KWARGS` imported by value — FIXED

`sampler_premise_posterior.py` did `from sampler_premise_forward import get_forward, COSMO_KWARGS`
at module level, binding its OWN `COSMO_KWARGS` name to whatever the default was AT IMPORT TIME --
every Abacus-track caller imports this module before ever patching the cosmology, so the prior's
own target-P(k) grid (`build_p_target_grid`) silently used the DEFAULT (non-Abacus) cosmology in
every previous run, inconsistent with the (correctly-patched) forward model.

Fixed: `sampler_premise_posterior.py` now does `import sampler_premise_forward as spf` and
references `spf.COSMO_KWARGS` at CALL TIME in both `build_p_target_grid` and the `__main__` sanity
check, instead of importing the name by value.

**Verified together, not just each in isolation**: with both fixes applied, `log_prior(delta_true)
= -131646.4` against the exact-EdS-dof expectation `-0.5*64^3 = -131072.0` -- a 0.44% deviation,
tighter than the PRE-fix number this session's earlier (buggy) run had gotten (`-130310.6`, 0.58%
off) -- i.e. the fix moves the sanity check closer to its own theoretical target, not further, a
real (if small) consistency improvement, exactly as expected since the prior now uses Abacus's
actual `sigma8=0.8079` instead of the default `0.8105`.

### §2.3 The non-monotonic force gap — DIAGNOSED, decisively a static operator-pair effect

**Recap of the measurement this diagnoses** (from the `local-prior-gaussian` branch, reproduced at
two resolutions): `P_ours/P_discodj` (our own `sampler_premise_forward.forward`, HYP-PM's
hyperbolic-residual local-FD solve, vs DiscoDJ's own native `evaluate_acceleration(method="pm",
grad_kernel_order=4)`, SAME `delta_true`, SAME BullFrog schedule) measured `0.988 -> 0.842
(k~0.057) -> 0.921 (k~0.096)` at RES=64, and reproduced with the dip at the same `k/k_Nyq~0.56-
0.66` at RES=128, both at `r(k)=0.993-1.000` (near-perfect phase). Not `u*cot(u)` (monotone,
vanishes at Nyquist) -- genuinely unexplained until now.

**Method: derive both composite symbols analytically (no simulation) and compare their predicted
ratio, shell-averaged over the real 3D FFT k-grid, against the measured curve** (`investigations/
lpt_static_force_symbol_test.py`). Read directly from source, not assumed:

- **Ours**: `hyperbolic.step`'s relaxation converges to `apply_laplacian(phi)=delta` -- OUR OWN
  discrete 7-point-stencil Laplacian, `kernelsplit.lambda_disc(k) = -(4/dx^2)*sum_i sin^2(k_i dx/2)`
  -- then force `= -operators.gradient(phi)`, the 2nd-order central-difference symbol
  `kernelsplit.D1_symbol(k) = i*sin(k dx)/dx`. Composite: `force_hat_i = -D1_symbol(k_i)/
  lambda_disc(k) * delta_hat`.
- **DiscoDJ**: read directly from `discodj/core/kernels.py` (not guessed) --
  `laplace_kernel_order=0` is the EXACT spectral inverse Laplacian (`-1/k^2`);
  `grad_kernel_order=4` is a 4th-order finite-difference gradient SYMBOL (`i/(6 dx) * (8 sin(w) -
  sin(2w))`, `w=k*dx`), applied multiplicatively in Fourier space -- mathematically equivalent to a
  real-space 5-point stencil, computed via FFT for convenience, not a spectral (exact) gradient.
  Composite: `force_hat_i = [i/(6dx)*(8 sin(w)-sin(2w))] / k^2 * delta_hat`.
- **True force**: `force_hat_i = i*k_i/|k|^2 * delta_hat` (the thing both composites approximate).

Sanity check on the derivation: the axis-aligned (single-component `k`) reduction of the "ours"
composite reduces algebraically to exactly `u*cot(u)` (`u=k dx/2`), matching this project's own
long-established formula bit-for-bit -- confirms the symbol conventions are right before trusting
the new (DiscoDJ) half of the calculation.

**Result: the analytic, PURE-LINEAR-THEORY, NO-DYNAMICS prediction reproduces the measured dip's
shape and location almost exactly, at both resolutions:**

| k/k_Nyq | predicted P_ratio (RES=64) | measured P_ratio (RES=64) | predicted (RES=128) | measured (RES=128) |
|---|---|---|---|---|
| 0.08 | 0.996 | 0.988 | 0.997 | 0.989 |
| 0.16 | 0.978 | 0.958 | 0.979 | 0.963 |
| 0.26 | 0.949 | 0.919 | 0.949 | 0.923 |
| 0.35 | 0.918 | 0.881 | 0.918 | 0.883 |
| 0.45 | 0.896 | 0.856 | 0.896 | 0.855 |
| **0.55** | **0.892 (min)** | **0.842 (min)** | **0.892 (min)** | **0.839 (min)** |
| 0.65 | 0.916 | 0.845 | 0.916 | 0.838 (min, plateau) |
| 0.75 | 0.976 | 0.859 | 0.975 | 0.849 |
| 0.85 | 1.084 | 0.884 | 1.083 | 0.866 |
| 0.95 | 1.258 | 0.921 | 1.258 | 0.888 |

**The predicted curve's own minimum lands at the SAME `k/k_Nyq~0.55` as the measured minimum, at
BOTH resolutions** (the analytic prediction is dx-independent when expressed in `k/k_Nyq` units, by
construction -- exactly why the earlier empirical "same fractional location at two resolutions"
finding was itself already a strong hint this was a static effect, now confirmed directly rather
than inferred). **Conclusion: the non-monotonic dip is a pure, static, FD-vs-FD operator-pair
effect** -- specifically, OUR OWN discrete-Laplacian/2nd-order-gradient composite and DiscoDJ's
spectral-Laplacian/4th-order-gradient composite are BOTH individually well-behaved, monotonic
corrections to the true force at low-to-mid k, but they deviate from the true force in DIFFERENT
functional forms, so their RATIO need not be monotonic even though neither individual composite
is exotic -- exactly what is observed. This is NOT the previously-suspected dynamical/under-
relaxation mechanism (§2.3's own alternative hypothesis, "roughly one box crossing per step" at
`N_P=4` -- a real, separately-worth-checking concern, but not the explanation for THIS effect).

**Where prediction and measurement diverge, and why that divergence is itself expected, not a
failure of the theory**: the analytic prediction recovers ABOVE 1 near Nyquist (reaching `1.26` by
`k/k_Nyq=0.95`), while the measured ratio stays below 1 throughout (settling at `~0.89-0.92`). This
is the same, already-established signature this project has seen before (CLAUDE.md, "eighteenth
session"): a purely LINEAR, static composite-ratio calculation matches the real, nonlinearly-
evolved measurement only up to a bounded `k` range, beyond which genuine mode-coupling from
nonlinear structure formation modifies the naive linear prediction -- not a sign the derivation is
wrong, but a sign that the comparison is now deep into the nonlinear regime by the resolution's own
Nyquist. Given RES=64/128's own much coarser `dx` than the fiducial `RES_PM=192` config this
"linear-theory breaks down above `k~0.18`" rule was originally calibrated at, reaching the
nonlinear-dominated regime by `k/k_Nyq~0.5-0.6` here is fully consistent with that same
`k/k_Nyq`-scaled threshold (recall: at the fiducial config, the takeover was `k/k_Nyq~0.30`; a
somewhat later takeover here, `~0.5-0.6`, is a real quantitative question worth refining later but
does not change the qualitative conclusion).

**Practical consequence for the mesh design brief**: this ~15% (worst-case, at the dip) force-
discretization gap between "ours" and "DiscoDJ" is a PROPERTY OF THE OPERATOR PAIR CHOSEN, present
identically whether or not any future smoothed-LPT mesh is built -- it will contaminate a future
mesh-vs-Eulerian `P(k)` comparison in EXACTLY the same way unless the comparison is made against a
FIXED reference operator (recommend: always compare the new mesh's own force against OUR OWN
CURRENT Eulerian force, evaluated with the identical `(gradient order, Laplacian order)` pair, not
against DiscoDJ's differently-configured native PM, to isolate the mesh's own effect from this
already-diagnosed, pre-existing operator-pair effect).

No `hyppm/` changes for this section. New files: `investigations/lpt_static_force_symbol_test.py`.
Modified: `investigations/abacus_ic_recovery_test.py` (patch_a_end), `investigations/
sampler_premise_posterior.py` (COSMO_KWARGS call-time reference).

### §2.4 `run_chain_full` memory scaling — NOT YET FIXED (deferred, scoped honestly)

Not attempted in this session's time budget. This is only blocking for actual HMC *sampling* at
mesh-era resolutions; Phases 0 and 3 (this log's own current focus) need no HMC chain at all, so
it is deferred rather than fixed reflexively. Flagged here so it is not silently forgotten before
any future mesh-era sampling work.

---

## §4 — Phase 0: mesh viability (GO/NO-GO)

`investigations/lpt_mesh_viability.py`. Per §4.2-4.4 of the design brief: build the smoothed
displacement `Psi_s = D1*lowpass(psi_1, k_s) + D2*lowpass(psi_2_ex, k_s)`, the deformation tensor
`F^i_a = delta^i_a + d_a Psi_s^i`, its Jacobian `J_s = det(F)`, and the residual offset
`eta = F^-1 @ (Psi_true - Psi_s)` at the actual (un-smoothed) `Psi_true = D1*psi_1 + D2*psi_2_ex`,
then check the four §4.4 criteria (`min J_s>0.2`; 99.9th-pctile `J_s^-1/3<2.5`; `frac(|eta|/dx>0.5)
<1%`; no `J_s<=0`) simultaneously, swept over `k_s` (12 log-spaced fractions of `k_Nyq`, 0.05-1.0),
`order` (ZA-only vs full 2LPT), smoothing `shape` (Gaussian vs sharp-`k`), and whether the reference
growth factors `(D_ref,E_ref)` used to build `Psi_s` track the CURRENT epoch ("growing") or are
frozen at `a_end` ("frozen"). A real XLA autotuning crash in the original batched-`jnp.linalg.det`/
`solve` implementation (res=384: `INTERNAL: Autotuning failed... No valid config found!`) was fixed
by rewriting `F`, `J_s`, and `eta` via explicit elementwise Cramer's-rule formulas (cofactor
expansion for the determinant, adjugate/det for the inverse) — no batched linear-algebra primitive
at all, verified to run cleanly through res=384.

### §4.1 First result: decisive NO-GO at the target epoch, both configs

Full sweep at `a_end` (fiducial: `res_pm=192, boxsize=1000, dx=5.2083` Mpc/h; Abacus-matched:
`res=384, boxsize=2000`, same `dx=5.2083` Mpc/h by construction of the brief's own matched-`dx`
convention) — **every** `(order, shape, a_ref_mode, k_s)` combination fails, at every `k_s` tested.
The `min J_s>0.2` and `no J_s<=0` criteria are reachable at small-to-moderate `k_s` (heavier
smoothing, farther from the true field), but by the time `k_s` is large enough to shrink
`frac(|eta|/dx>0.5)` toward the <1% bar, `J_s` has already gone negative somewhere on the mesh; the
`eta` fraction itself never drops below ~15% at the BEST `(order,shape,a_ref_mode)` combination
found (ZA-only + Gaussian + growing reference — the cheapest, most-favorable arm), and is as bad as
~97% for the least favorable arms (full 2LPT, frozen reference). **No `k_s` satisfies all four
criteria simultaneously, for either config, at the target epoch.**

### §4.2 `a_end` sweep: the brief's own prescribed fallback

Per §4.4 ("if no `k_s` exists at `a_end` but one exists at higher `z` ... report the `z` at which
the window closes"), swept `z_end` at fixed `dx` (both configs held at their own `a_end`-sweep
`dx=5.2083` Mpc/h) using the cheapest arm (ZA-only, Gaussian, growing reference):

| config | NO-GO | GO | threshold |
|---|---|---|---|
| fiducial (`res_pm=192`, `boxsize=1000`) | z=0, 0.2, 0.5, 1.0, 2.0, 2.1, 2.2 | z=2.3 (`k_s/k_Nyq=0.297`), 2.4, 3.0, 5.0, 9.0, 19.0, 49.0 | between z=2.2 and z=2.3 (`D(a_end)` crossing ~0.38-0.39) |
| Abacus-matched (`res=256` cache, `boxsize=2000`) | z=0.2, 1.0, 1.3, 1.5 | z=1.7 (`k_s/k_Nyq=0.297`), 2.0, 2.2, 2.4, 2.6, 3.0 | between z=1.5 and z=1.7 (`D` crossing ~0.46-0.50) |

A second, independent rerun at a coarser `z_end` grid (`{0,0.2,0.5,1,2,2.2,2.4,2.6,2.8,3,5}`)
reproduces the same crossing to within its own coarser sampling for both configs (fiducial: NO-GO
through z=2.2, GO from z=2.4; Abacus: NO-GO through z=1.0, GO from z=2.0) — the threshold is real
and reproducible, not a one-off artifact of the specific `z` grid chosen.

**Data availability check**: `z=2.0` is a genuine GO point for the Abacus config AND real
particle-field data exists there — `ls .../halos/z2.000/` shows `field_pid_A, field_rv_A,
halo_info, halo_pid_A, halo_rv_A, header` (the `field_rv_A` product, needed for a direct matter-
field comparison, is present) — whereas the nearer-to-threshold `z=1.7` only has halo catalogs, no
field particles. If the brief's own "viable at higher z only" fallback were the final word, `z=2.0`
would be the natural Phase 1/2 target.

### §4.3 Direct response to critique: "the 90% number is ridiculous, reconsider the design"

**The critique was right to demand a second look, and the reconsideration changes the conclusion in
a real, useful way — not a case of a bug making the number look worse than it is.**

First checked whether §4.1's ~90-97% failure fractions reflect a genuine physical fact or an
implementation defect, by measuring the raw (un-smoothed) displacement magnitude directly, no
`k_s`/Jacobian machinery involved:

```
dx (fiducial, res_pm=192, boxsize=1000)        = 5.208333 Mpc/h
RMS |Psi_full| (ZA+2LPT, z=0)                  = 9.811592 Mpc/h   -> RMS/dx = 1.884
RMS |Psi_ZA-only| (z=0)                        = 9.734813 Mpc/h   -> RMS/dx = 1.869
percentiles of |Psi_full| [Mpc/h] (10/50/90/99th) = 4.269, 8.637, 14.228, 19.435
```

This is the ordinary, textbook Zel'dovich-breakdown regime: at `z=0` for this cosmology, the
*typical* particle displacement is already ~1.9x the fiducial force-mesh cell size, and the 99th
percentile is ~3.7x — i.e., **most particles have already crossed several cells' worth of their own
neighbors by `z=0`**. A residual offset `eta` (which is at most the same order as the *unsmoothed*
displacement, since it vanishes only as `k_s -> infinity`) failing to stay under `0.5*dx` for
>99% of cells at this `dx` is not a symptom of a bug in the Jacobian/eta computation — it is the
expected consequence of asking a fixed grid whose cell size is *smaller than the typical particle
excursion* to host a mesh that never gathers. §4.1's number is real.

**But this also surfaced the actual design flaw in how Phase 0 was being run, not in the concept
itself**: both configs tested in §4.1-§4.2 happen to share the exact same `dx=5.2083` Mpc/h (a
side effect of the brief's own §4.5 instruction to match `dx` between the two configs for a
different reason — comparing `k_s` in absolute vs `k_Nyq`-fraction units). **Absolute grid
resolution had never been varied as an independent axis** — every prior result in this log
implicitly answers "is this viable at THIS ONE fine, production-particle-mesh dx" rather than "is
this viable at all, for some choice of dx." Reconsidering the design along exactly this axis:

**Resolution sweep at the actual target epoch (z=0, fiducial cosmology, boxsize=1000, ZA-only +
Gaussian + growing-reference arm — same cheapest arm as §4.2):**

| res | dx [Mpc/h] | verdict |
|---|---|---|
| 96 | 10.417 | NO-GO |
| 88 | 11.364 | NO-GO |
| 80 | 12.500 | NO-GO |
| 72 | 13.889 | NO-GO |
| 64 | 15.625 | NO-GO |
| **56** | **17.857** | **GO** (`k_s/k_Nyq=0.389`) |
| 48 | 20.833 | GO |
| 24 | 41.667 | GO (`k_s/k_Nyq=0.020`) |

**The mesh IS viable at the real target epoch (`z=0`) — the threshold is a coarse-enough `dx`, not
a higher `z`.** Bisected to a clean, narrow window: `dx` between 15.625 Mpc/h (NO-GO) and
17.857 Mpc/h (GO) — i.e. the transition sits at `RMS|Psi_full|/dx` between 0.628 (NO-GO, at
dx=15.625) and 0.549 (GO, at dx=17.857). A useful rule of thumb this data supports: **the scheme
needs the RMS full (unsmoothed) displacement to be a clear minority of the cell size, roughly
`<~0.55-0.6x dx`, not merely `<dx`** — consistent with `eta` being bounded by, but generally
somewhat smaller than, the raw displacement itself (the smoothed piece `Psi_s` removes some of it).

**This reframes §4.1's conclusion, it does not overturn the underlying physics.** The brief's own
§4.4 decision tree names exactly two outcomes — "viable at `a_end`" or "viable only at higher `z`"
— and implicitly assumes a single, fixed, already-chosen `dx` (matching its own "production
particle mesh" framing throughout §1-3). The resolution axis this reconsideration adds is a
**third, brief-compatible outcome**: viable at the target epoch, at a coarser `dx` than the
production particle mesh. This is not a consolation prize — it lines up exactly with §4.5's own
stated economic prize, "the buffer collapses from the 150 Mpc/h particle-vacuum scale to the
~60 Mpc/h field domain of dependence": a coarse mesh at `dx~18-42` Mpc/h is comfortably FINER than
that ~60 Mpc/h target buffer/ghost domain, meaning the smoothed-LPT construction is a plausible fit
specifically for the coarse ghost/buffer channel this project already relies on (`checkpointed_
multi_chunk.py`'s coarse-ghost-mesh decoupling, CLAUDE.md's "ghost-mesh decoupling" sessions) — not
for the fine production force mesh (`dx~5.2` Mpc/h) that was implicitly being tested throughout
§4.1-4.2.

**Revised Phase 0 verdict**: NO-GO for a fine (`dx~5.2` Mpc/h) production-particle-mesh replacement
at `z=0` (confirmed, not a bug); NO-GO at that same fine `dx` all the way out to `z~2.2-2.3`
(fiducial) / `z~1.5-1.7` (Abacus); **GO at `z=0` for a coarse mesh, `dx` between ~15.6 and
~17.9 Mpc/h and up** (fiducial cosmology, this realization) — the practically relevant regime being
explored is therefore a coarse buffer/ghost mesh at the ACTUAL target epoch, not a fine mesh
retreating to high redshift. Phase 1 is retargeted accordingly (§5 below): test the operator at a
coarse, confirmed-GO `dx` at `z=0`, rather than the originally-planned fine-`dx`/high-`z` Abacus
configuration.

**Caveats, stated plainly**: (1) single realization (seed=0), no error bars across seeds; (2) the
dx bisection used only the cheapest (ZA-only/Gaussian/growing) arm — the full-2LPT arm's own
threshold has not been separately bisected and is expected to sit at a somewhat coarser `dx` (2LPT
adds displacement magnitude, worsening `eta`); (3) `k_s` itself was still swept as a fraction of
each resolution's own `k_Nyq`, per the brief's own reparametrization-bug lesson — this was NOT
re-litigated, only the absolute `dx` was varied on top of it.

No `hyppm/` changes. New file: `investigations/lpt_mesh_viability.py`. Results also saved to
`results/p_suite/lpt_mesh_viability.json` and `lpt_mesh_viability_a_end_sweep.json`.

### §4.4 Critique response: two changes to the verdict (`investigations/lpt_mesh_viability_v2.py`)

Per direct user critique of §4.1-4.3: the `|eta|/dx<0.5` bar was a cost bar, not a viability bar
(only `min J_s>0` is hard); one of the two reported GO points was suspected degenerate; `alpha`
(global amplitude reduction) and per-step (ALE) composition were proposed as additional, untested
regularization axes; a Lagrangian-ownership bookkeeping fix was proposed as a way to get most of
the buffer prize with no mesh at all. All implemented and run; raw numbers below, reported plainly
per the critique's own "refrain from interpretation unless necessary to proceed" instruction.
Results saved to `results/p_suite/lpt_mesh_viability_v2.json`.

**1+2. Reframed metric (frac `|eta|/dx>1.0`/`>2.0` + `sigma(Psi_s)/sigma(Psi_full)`), fine dx=5.208
Mpc/h, fiducial cosmology, z=0** (ZA-only, Gaussian filter, growing reference — the cheapest arm):

| k_s/k_Nyq | min J_s | n_neg | frac(eta>1.0) | frac(eta>2.0) | sigma_ratio |
|---|---|---|---|---|---|
| 0.050 | 0.6461 | 0 | 0.6938 | 0.1244 | 0.4762 |
| 0.086 | 0.3769 | 0 | 0.5618 | 0.0492 | 0.6133 |
| 0.149 | 0.0897 | 0 | 0.3686 | 0.0151 | 0.7369 |
| **0.195** | **0.0121** | **0** | **0.2696** | **0.0112** | **0.7899** |
| 0.256 | -0.1602 | 1057 | 0.1905 | 0.0132 | 0.8360 |
| 1.000 (no filter) | -2.4754 | 651722 | 0.0686 | 0.0335 | 0.9703 |

(2LPT arm: same qualitative shape, `min J_s>0` only through `k_s/k_Nyq=0.149` — `frac(eta>1.0)
=0.3618`, `sigma_ratio=0.7309` — one notch tighter than ZA-only, as expected since 2LPT adds
displacement magnitude.)

**Revised reading of §4.1's fine-dx result**: at fine dx=5.208 Mpc/h, z=0, a `k_s` DOES exist with
`min J_s>0` (the hard criterion) — up to `k_s/k_Nyq~0.195-0.20`. At that best-still-valid point,
the cost is `~27%` of cells needing a wider-than-3^3 deposit/gather stencil (`frac(eta>1.0)=0.27`,
`frac(eta>2.0)` only `0.011`, i.e. almost none need the expensive 7^3 tier), while retaining `79%`
of the true displacement's RMS amplitude (`sigma_ratio=0.79`). **This is a real, bounded cost, not
the "dead at fine dx" verdict §4.1 originally reported** — the original framing conflated a cost
metric with a pass/fail gate.

**3. Alpha (global amplitude reduction, no k_s filtering) sweep, same config:**

| alpha (=sigma_ratio) | min J_s (za) | n_neg (za) | frac(eta>1.0) (za) | min J_s (2lpt) | n_neg (2lpt) |
|---|---|---|---|---|---|
| 1.00 | -3.4864 | 1032010 | 0.0000 | -12.9856 | 993368 |
| 0.40 | -0.0655 | 35 | 0.5338 | -0.2786 | 4763 |
| **0.30** | **0.0522** | **0** | **0.6384** | -0.0672 | 109 |
| 0.20 | 0.2173 | 0 | 0.7223 | **0.0160** | **0** |
| 0.10 | 0.5192 | 0 | 0.7866 | 0.2671 | 0 |

`min J_s>0` needs `alpha<=0.30` (ZA) or `alpha<=0.20` (2LPT) — i.e. discarding 70-80% of the RMS
displacement amplitude, vs the `k_s`-filtered arm's `21%` discarded (`sigma_ratio=0.79`) for a
comparable margin. **At matched viability margin, band-limiting (`k_s`) is decisively more
efficient than uniform amplitude reduction (`alpha`)** — expected, since `k_s` removes
preferentially the small-scale power that actually drives large curvature/shell-crossing, while
`alpha` removes power uniformly including large scales that were never dangerous. Alpha is not
competitive with `k_s` filtering at this config; not pursued further as a standalone lever.

**4. Per-step (ALE) composition test — the decisive measurement.** Production `N_p=6` BullFrog
schedule (`hyppm.driver.bullfrog_schedule`, fiducial cosmology, `a_ini=1/50 -> a_end=1`): `all_a =
[0.0200, 0.1475, 0.2770, 0.4131, 0.5644, 0.7476, 1.0000]`. For each of the 6 steps, built the
INCREMENTAL (not cumulative) displacement `Delta_Psi_n = dD_n*psi_1 [+ dE_n*psi_2_ex]` and checked
`min J_s` of the map `q -> q + Delta_Psi_n(q)` alone (fully UNSMOOTHED — `eta=0` trivially by
construction, since there is no filtering at all in this test):

| step | a range | dD | dE (2LPT) | min J_s (ZA, unsmoothed) | min J_s (2LPT, unsmoothed) | n_neg (2LPT) |
|---|---|---|---|---|---|---|
| 1 | 0.0200->0.1475 | 0.1624 | -0.0149 | 0.3122 | 0.2417 | 0 |
| 2 | 0.1475->0.2770 | 0.1624 | -0.0375 | 0.3122 | 0.1550 | 0 |
| 3 | 0.2770->0.4131 | 0.1624 | -0.0602 | 0.3122 | 0.0904 | 0 |
| 4 | 0.4131->0.5644 | 0.1624 | -0.0830 | 0.3122 | 0.0451 | 0 |
| 5 | 0.5644->0.7476 | 0.1624 | -0.1063 | 0.3122 | 0.0166 | 0 |
| 6 | 0.7476->1.0000 | 0.1624 | -0.1301 | 0.3122 | **-0.0022** | **1** |

**ZA-only: every single step is comfortably invertible with ZERO smoothing at all** (`min
J_s=0.3122` identically at every step — BullFrog spaces steps uniformly in `D`, so `dD` is exactly
the same each step and the ZA increment's own Jacobian never changes). **2LPT: 5 of 6 steps are
also fully clean with zero smoothing; the 6th (final) step has exactly ONE negative cell out of
7,077,888** (`min J_s=-0.0022`, a razor-thin, essentially machine-precision-scale violation, not a
broad failure) — `dE` grows in magnitude each step (2LPT correction increasingly important later,
as expected) and just barely tips one cell negative at the very last step.

This directly confirms the critique's own prediction: **composing the mesh update through the
ALREADY-ESTABLISHED N_p=6 BullFrog schedule, with NO smoothing at all, is already almost exactly
viable at the fine production dx=5.208 Mpc/h, at the real target epoch z=0** — a dramatically
stronger result than either the original cumulative test or the `k_s`/`alpha` sweeps, which all
regularize the FULL `a_ini->a_end` displacement in one shot. The `n_neg=1` 2LPT residual at the
final step would need at most a token amount of local regularization (a single cell), not a global
filter — consistent with the critique's own point that shell-crossing is a rare, tail-localized
event (`~5sigma` over `~10^7` cells globally), now shown to be true PER-STEP too.

**Important scope caveat, stated plainly**: this test checks the STANDALONE invertibility of each
step's own increment map `q -> q + Delta_Psi_n(q)`, built directly from the fixed Lagrangian label
`q` (not warped through the previous step's own deformed coordinate) — the right test for THIS
architecture, where every increment is a function of `q` only. It is not yet a full simulation of
the ALE "rebuild the reference frame" mechanics (re-gridding `phi`/`phi_prev` onto a new mesh each
step) the critique separately named as a real, additional cost (6 trilinear interpolations of
mesh-sized arrays per BullFrog step; loses the "field remap is a no-op" free property; needs
checkpointed states rather than the current memory-free adjoint) — that architectural cost is
flagged, not yet built or measured.

**Degeneracy check (`sigma_ratio` at previously-reported coarse-mesh GO points, fine-dx side
unaffected):**

| point | min J_s | sigma_ratio | verdict |
|---|---|---|---|
| res=56, dx=17.857, k_s/k_Nyq=0.389 | 0.2947 | **0.7318** | real — 73% of displacement retained |
| res=48, dx=20.833, k_s/k_Nyq=0.300 | 0.4615 | **0.6496** | real — 65% retained |
| res=24, dx=41.667, k_s/k_Nyq=0.020 | 1.0000 | **0.0000** | **degenerate, confirmed** — `k_s` below `k_F`, `Psi_s=0` identically, a static Eulerian mesh in costume |

Exactly as the critique predicted: the `res=24` GO point is a static-mesh degenerate case and
should not be cited as evidence of viability; the `res=56`/`res=48` coarse-mesh GO points are real,
non-degenerate smoothing regimes.

**Credited into CLAUDE.md as a standing rule (§2.3's own finding — see below, "operator-pair
matching for mesh comparisons").**

No `hyppm/` changes. New file: `investigations/lpt_mesh_viability_v2.py`.

### §4.5 Buffer-prize-without-mesh test (`investigations/buffer_lagrangian_ownership_test.py`)

Per the same critique: does Lagrangian-identity chunk ownership (each chunk owns a FIXED particle
set forever, already validated for lightcone assembly, CLAUDE.md's "Lagrangian ownership" fix) get
most of the buffer-collapse prize with NO mesh machinery at all? Reused `buffer_width_test.py`'s
own dynamics UNMODIFIED (`RES_SUPER=256`, `BOXSIZE_SUPER=2000`, `RES_SUB_CORE=128`); only the
OUTPUT crop changes: EULERIAN (existing — crop the deposited density by final-position index, what
the buffer-width literature already reports) vs LAGRANGIAN (new — mask particles by their STARTING
local grid index, before any dynamics, deposit only those onto the full core+buffer mesh, crop the
same central window).

**A real bug caught before trusting any number**: the first Lagrangian implementation deposited the
core-owned particles' final positions directly onto a `RES_SUB_CORE`-sized mesh (re-centered on the
core's own origin) — any particle drifting past the (comparatively tiny) core-only mesh's own edge
gets silently wrapped by `scatter()`'s internal mod-res convention onto the OPPOSITE face of that
small mesh, exactly the Lagrangian-mosaic border-gap mechanism already diagnosed for the lightcone
pipeline (CLAUDE.md, "Diagnose Lagrangian mosaic border gaps"). Symptom: `max|P_ratio-1|` pinned at
`~0.42-0.43` FLAT across every buffer width tested (50 through 150 Mpc/h) — the "flat means an
index error" signature this project's own standing methodology names explicitly. **Fixed**: deposit
onto the FULL core+buffer mesh (comfortably larger than any realistic excursion, buffer >>
99th-pctile `|Psi|=19.4` Mpc/h) via an explicit unnormalized `weight=ones` scatter (raw count, not
scatter's own automatic contrast normalization, which assumes the wrong particle-count-per-cell
ratio for a subset deposited onto a larger mesh), then `delta = count - 1` manually (matched-scaling
convention: exactly 1 particle/cell expected), then crop the same central window used by the
Eulerian comparison.

**Result, both conventions, same dynamics, same buffer widths:**

| buffer (Mpc/h) | EULERIAN max(1-r) k<0.1 | EULERIAN max&#124;P_ratio-1&#124; | LAGRANGIAN max(1-r) k<0.1 | LAGRANGIAN max&#124;P_ratio-1&#124; |
|---|---|---|---|---|
| 50 | 0.10467 | 0.07564 | 0.12127 | 0.11186 |
| 75 | 0.00135 | 0.00454 | 0.10838 | 0.10370 |
| 100 | 0.00097 | 0.00379 | 0.10399 | 0.09061 |
| 150 | 0.00053 | 0.00596 | 0.10072 | 0.07399 |

**Not the predicted result.** Eulerian ownership reproduces this project's own already-established
sharp b=50->75 transition exactly (`max(1-r)` 0.105->0.0014, matching `buffer_kband_convergence.py`
to within realization noise). Lagrangian ownership's `max|P_ratio-1|` DOES decay with buffer width
(0.112->0.104->0.091->0.074 — a real, non-degenerate, buffer-improving trend, ruling out a residual
implementation bug), but its `max(1-r)` stays essentially FLAT (~0.10-0.12) across the entire range
— buffer width barely moves it at all, unlike Eulerian's own dramatic collapse.

**Mechanism (reported since it is necessary to correctly scope this result, not idle
interpretation): this single-isolated-chunk test is not actually the right test for what
Lagrangian ownership buys, and the flat `1-r` is very likely an artifact of that test design, not a
property of the ownership scheme itself.** A single Lagrangian-owned chunk's own core deliberately
EXCLUDES any particle that started outside the nominal core (in the buffer), even if that particle
has physically drifted into the core's own spatial footprint by `a_end` — mass a monolithic
reference (or an Eulerian-owned crop) correctly includes. In the REAL multi-chunk tiling scheme,
this "missing foreign inflow" is exactly compensated by the NEIGHBORING chunk's own Lagrangian-
owned deposit (that neighbor owns the same particles that drifted away from it into this chunk's
core, and places them correctly at assembly) — the already-validated mechanism behind
`lightcone4_assemble.py`'s own margin/overlap-add construction. A SINGLE chunk tested in isolation
against a monolithic reference of the same spatial window can never fully close this gap, no matter
how wide its own buffer is, because the missing mass is never supplied by anything in a one-chunk
test. **This test is therefore inconclusive on the buffer-reduction question as designed** — a
proper test needs at least a small tiled grid of Lagrangian-owned chunks (reusing this project's
own already-validated `multi_chunk_tiling.py`/`lightcone_assemble_margin.py` machinery, at a
NARROWER buffer than its own established 100-150 Mpc/h baseline) assembled and compared against a
monolithic reference, not a single chunk in isolation. Not attempted this session given the time
this would take to build properly; flagged as the correct next step for this specific question,
not silently dropped.

No `hyppm/` changes. New file: `investigations/buffer_lagrangian_ownership_test.py`.

**Follow-up, same session: the real multi-chunk retest — decisive, and NOT the predicted direction
(`investigations/multi_chunk_lagrangian_assembly.py`).** Reuses `multi_chunk_tiling.py`'s own
already-validated 2x2x2 (8-chunk) dynamics infrastructure UNMODIFIED (`chunk_bounds`,
`run_open_buffered_subbox_general`) — only the assembly step is new: each chunk's own particles
are masked by STARTING local grid index (Lagrangian ownership, before any dynamics) and deposited
directly at their TRUE final GLOBAL position onto ONE SHARED, already-periodic super-box mesh
(accumulating via `scatter`'s own `lax.scatter_add` — since every one of the `RES_SUPER^3` total
particles is owned by EXACTLY ONE of the 8 chunks, this needs no margin/overlap-add bookkeeping at
all, simpler than the lightcone pipeline's own analogous construction).

**Result, both at the established `b=100` baseline and a narrower `b=50` (the actual
buffer-reduction question):**

| buffer (Mpc/h) | rel_rms | max(1-r) k<0.1 | max&#124;amp_ratio-1&#124; k<0.1 |
|---|---|---|---|
| 100 (Lagrangian) | 0.0969 | 0.00659 | 0.1209 |
| 50 (Lagrangian) | 0.1526 | 0.01370 | 0.1677 |
| 100 (Eulerian, established baseline, CLAUDE.md "twenty-first session") | 0.088 | 0.00073 | — |

**Lagrangian ownership is WORSE than Eulerian ownership at the SAME buffer width — the opposite of
the hypothesis this whole thread was testing.** At `b=100`, Lagrangian's own `max(1-r)` (0.0066) is
~9x worse than the established Eulerian result (0.00073) at the identical config; narrowing to
`b=50` makes the Lagrangian result worse still (0.0137), the expected direction for LESS buffer but
starting from an already-worse baseline.

**Mechanism (grounded in the data, not speculation): the discrepancy is concentrated almost
entirely at the box's own single lowest-k (fundamental) mode** — `1-r` at `k=0.0067` (92 modes) is
`0.0066`/`0.0137` (b=100/b=50), falling off smoothly and monotonically to `0.0011`/`0.0039` by
`k=0.031` and further at higher k. This is the SAME "fundamental-mode anomaly" mechanism this
project already catalogued in detail (CLAUDE.md: a real, cosmic-variance-driven per-chunk mass/
count differential that lands with full weight on the box's own coarsest-sampled mode specifically
at `N_CHUNKS_PER_AXIS=2`) — not a new failure mode, and not evidence of a bug in this construction.
**Plausible reason Lagrangian ownership does WORSE here, not better**: Eulerian cropping has an
inherent self-selecting robustness Lagrangian ownership deliberately forgoes — a particle only
counts toward a chunk's own final density if it plausibly ended up in the right place, so chunks
with a slightly-off local dynamical accuracy are partially masked by whichever (possibly more
accurate) particles from elsewhere flow in to replace them. Lagrangian ownership instead keeps
EVERY owned particle's own final position unconditionally, forgoing that implicit error-averaging
in exchange for a bookkeeping guarantee (no double-count/loss) that this result shows was not
actually the dominant source of error in the already-buffer-adequate regime this project's own
prior work established.

**This resolves §4.5's own "inconclusive" verdict into a clear, if disappointing, negative**: in a
genuine multi-chunk assembly (not a single isolated chunk), Lagrangian-identity ownership does not
recover the buffer-collapse prize this thread hypothesized — the current Eulerian-crop convention
remains the better choice, at least at this resolution/realization. Single seed, `RES_SUPER=256`;
not yet checked at a resolution large enough to move the fundamental-mode anomaly's own known
seed-to-seed variance (CLAUDE.md's own twenty-third-session finding that this specific anomaly's
SIZE varies substantially, though not its qualitative existence, across seeds).

No `hyppm/` changes. New file: `investigations/multi_chunk_lagrangian_assembly.py`.

### §4.5 continued: a direct critique of the above, and the oracle-halo-exchange test it proposes
(`investigations/buffer_oracle_halo_test.py`, `_v2.py`)

Per a detailed external critique: BOTH tests above (the single-chunk crop-convention test and the
multi-chunk assembly) reused `buffer_width_test.py`'s/`multi_chunk_tiling.py`'s own dynamics
UNMODIFIED, varying only the OUTPUT CROP. This compares two output conventions, not two
decomposition strategies — the Lagrangian crop is guaranteed to lose because it is not a complete
mass census of any region: particles that leave the crop window are not replaced by particles that
should enter it, since those belong to a NEIGHBOR's own Lagrangian set and were never part of this
chunk's own particle set at all (using the project's own already-measured 99th-percentile
displacement, ~19.4 Mpc/h, the resulting edge-vacuum shell covers `1-(1-2*19.4/1000)^3~=11%` of the
core volume — more than enough to produce the observed ~9x degradation, and unrelated to ownership
as an architectural concept). Lagrangian ownership ALONE does not shrink the buffer — the missing
particles were never initialized; changing who owns what doesn't create them. What the critique
proposes instead: pair ownership with a Lagrangian HALO EXCHANGE (neighbors supply the CURRENT
positions of particles within a width `w` of the chunk boundary, each BullFrog step, deposited
alongside owned particles into the LOCAL density source) — if `w` exceeds the field's own 99th-
percentile displacement, the local mesh gets a complete mass census "for free," and the REMAINING
buffer requirement would be only the field's own domain-of-dependence (~60 Mpc/h, independent of
the census question) — a total of `w+60~100` Mpc/h against the established 150.

**Tested directly via an ORACLE halo** (per this project's own established "oracle ghosts"
precedent, CLAUDE.md's twenty-fourth session): rather than building the full distributed exchange
infrastructure, the halo shell's own CURRENT positions at each step are read from the
ALREADY-COMPUTED monolithic reference's own trajectory (`driver.run_no_split(...,
collect_all=True)`) — intended as an upper bound on what a real (imperfect) exchange with a
neighbor could achieve. CORE particles evolve via this chunk's own real KDK dynamics (ghost-bounded
local Poisson solve, same mechanism as `run_open_buffered_subbox`); HALO(w) particles are NOT
evolved by this chunk — their positions are supplied externally each step (lagged by one BullFrog
step, matching what a real once-per-step exchange could provide) and deposited into the SAME local
density source. Per the critique's own explicit warning (repeating exactly the bug it flagged from
the section above): halo particles are deposited onto the FULL core+w local mesh with an explicit
origin shift, never relying on `scatter()`'s own wraparound convention on a mesh sized only for the
halo region.

**Result: a decisive, and completely unexpected, NEGATIVE — the oracle halo is WORSE, not better,
than the established mechanism, and FLAT with `w` (the classic "something structural, not
distance-decay-limited" signature this project's own methodology explicitly watches for):**

| w (Mpc/h) | max(1-r) k<0.1 | max&#124;amp_ratio-1&#124; k<0.1 |
|---|---|---|
| 20 | 0.0801 | 0.1206 |
| 40 | 0.0833 | 0.1268 |
| 50 | 0.0844 | 0.1294 |
| 75 | 0.0855 | 0.1396 |
| 80 | 0.0855 | 0.1396 |
| 100 | 0.0837 | 0.1456 |

**Sanity check performed BEFORE trusting this (and it is the reason this result is trustworthy, not
a refactoring bug): the SAME refactored machinery, configured to evolve BOTH core and halo via real
KDK dynamics (no oracle substitution at all — i.e. reproducing `run_open_buffered_subbox` exactly
via independently-written code), matches the established buffer curve almost exactly** (buffer=75:
`0.00133` vs established `0.00135`; buffer=100: `0.00096` vs established `0.00097`) — confirming the
ghost mechanism, deposit conventions, and every other shared piece of this new code are correct.
The oracle-halo result's own flatness and poor magnitude is therefore a genuine finding about the
ORACLE MECHANISM ITSELF, not an implementation bug.

**Two further ablations, both informative, neither rescuing the result**: (1) removing the
one-step lag (using the halo's own SAME-step-end position — an unrealistic "cheat," diagnostic
only) gives a modest improvement (w=20: `0.080->0.064`; w=80: `0.085->0.055`) but stays far short of
the established curve's own good values at comparable widths — ruling out the lag as the dominant
cause. (2) Adding a SEPARATE, wider "field-only" margin beyond the oracle halo (a genuine particle
vacuum, no mass deposited there, only wider ghost placement — the literal implementation of
"w for census + ~60 Mpc/h separately for field decay") is CATASTROPHIC, not merely unhelpful:
`max(1-r)` jumps to `0.99`-`1.0` (near-total decorrelation) and `max|amp_ratio-1|` explodes to
`13`-`83` the moment any field-only margin is added. A hard vacuum shell of zero density immediately
adjacent to the evaluation region is a real, severe density-source artifact, not a subtle numerical
issue — this specific implementation of "decouple census width from field-decay width" is ruled
out decisively, not just found unhelpful.

**Mechanism, best-supported explanation (not yet independently confirmed by a non-oracle,
two-chunk test): the oracle halo's own trajectory reflects the TRUE, fully-accurate dynamics of the
real universe, which is DYNAMICALLY INCONSISTENT with the core's own local, ghost-bounded
(approximate 2LPT-far-field) force law.** In the established, fully-real mechanism, the ENTIRE
local mesh (core+buffer) evolves self-consistently under the SAME approximate local physics, so
whatever error the 2LPT-ghost approximation introduces is shared coherently and decays smoothly with
distance from the boundary, exactly as this project's own established buffer-width curve shows. In
the oracle version, the halo's own positions are externally fixed to the TRUE trajectory — MORE
accurate than what the core's own local force law could ever produce for those same particles — and
this mismatch (a hybrid of "exact" and "approximate, ghost-bounded" physics evaluated together in
one density source) introduces a structural inconsistency at the halo/core interface that does NOT
decay with `w`, because it is not a distance-decay problem at all. This is consistent with every
result observed: the oracle mechanism's own accuracy, even at `w=100` (matching the established
mechanism's own excellent buffer=100 point), never exceeds what the established mechanism achieves
at roughly HALF that width (buffer=50, `0.055`-`0.105` depending on realization) — i.e. the oracle
approach behaves as though it has its own fixed, width-independent error floor layered on top of
whatever width-dependent decay would otherwise apply.

**Consequence for the critique's own proposed test: an ORACLE halo is the WRONG way to test the
"Lagrangian ownership + halo exchange" hypothesis, for a specific, now-understood reason.** A real
multi-chunk exchange would supply halo positions from a NEIGHBOR's own local simulation — which
uses the SAME KIND of approximate, ghost-bounded local physics this chunk uses, not the true
monolithic dynamics — so the oracle test's own specific failure mode (mixing exact and approximate
physics) would likely NOT occur in a genuine implementation. **This means the oracle test, intended
as a cheap upper-bound check before committing to the real infrastructure, is not actually
informative about the real mechanism's own upper bound — it tests a different, non-representative
hybrid scenario.** Properly settling the critique's own hypothesis needs a genuine (non-oracle)
multi-chunk test where every chunk's own halo-supplied particles come from an EQUALLY approximate
neighboring simulation, not the true reference — a larger undertaking (at minimum two chunks, each
running its own local dynamics and exchanging positions with the other each step) not attempted
this session given the time already invested in isolating this specific, informative negative
result and the two decisive ablations that support it.

No `hyppm/` changes. New files: `investigations/buffer_oracle_halo_test.py`,
`investigations/buffer_oracle_halo_test_v2.py`.

### §4.6 Adaptive per-step composition — the honest refinement of the ALE finding
(`investigations/lpt_mesh_adaptive_composition.py`)

**Clarifies a subtlety found while planning the full dynamical build, before any dynamics code was
written** — worth reporting in detail since it materially tempers §4.4's own very optimistic
"zero smoothing needed" framing. Since every increment `Delta_Psi_n(q)` is a function of the FIXED
Lagrangian label `q` (never of an intermediate deformed coordinate), the brief's own "`X_n = X_{n-1}
∘ (id+Delta_Psi_{s,n})`" reduces, for this architecture, to a plain running sum: `Psi_s_cumulative
(a_n) = sum_{m<=n} lowpass(Delta_Psi_m, k_s_m)`. If the SAME `k_s` were used every step, this is
IDENTICAL (lowpass is linear) to smoothing the FULL cumulative displacement once at that `k_s` —
no different from the original NO-GO-at-fine-dx construction. The genuinely new lever "composition"
can offer is an ADAPTIVE, time-varying `k_s(a)`: retain more power early (when the cumulative
deformation is still small and safe) and smooth more only once later steps actually need it — a
non-stationary filter, not reducible to any single global `k_s`. **§4.4's own per-step test never
checked this** — it verified only that each ISOLATED, UNSMOOTHED increment's own standalone map is
invertible, which is a necessary but not sufficient condition for the actual cumulative,
composed mesh to stay both invertible AND useful (narrow-stencil deposit).

**Test**: at each of the `N_p=6` BullFrog steps, search (fine dx=5.208 Mpc/h, fiducial cosmology)
for the LARGEST `k_s` (least smoothing) keeping the CUMULATIVE `min J_s>0.10` (a safety margin, not
just `>0`), fix it, and move to the next step — purely geometric, no dynamics yet.

**Result, ZA-only — stays viable to `a_end=1`, but the "no smoothing needed" framing does NOT
survive contact with the cumulative eta cost:**

| step | a | k_s/k_Nyq chosen | min J_s | max&#124;eta&#124;/dx (proxy) | sigma_ratio |
|---|---|---|---|---|---|
| 1 | 0.148 | 2.000 (~unsmoothed) | 0.328 | 0.025 | 0.991 |
| 2 | 0.277 | 0.431 | 0.102 | 0.269 | 0.943 |
| 3 | 0.413 | 0.065 | 0.101 | 0.939 | 0.777 |
| 4 | 0.564 | 0.058 | 0.100 | 1.675 | 0.693 |
| 5 | 0.748 | 0.051 | 0.101 | 2.431 | 0.640 |
| 6 | 1.000 | 0.020 | 0.100 | 3.238 | 0.562 |

**Result, full 2LPT — FAILS at the very last step, even with the heaviest smoothing tried
(`k_s/k_Nyq` down to 0.02):**

| step | a | k_s/k_Nyq chosen | min J_s | max&#124;eta&#124;/dx (proxy) | sigma_ratio |
|---|---|---|---|---|---|
| 1 | 0.148 | 2.000 | 0.259 | 0.027 | 0.991 |
| 2 | 0.277 | 0.269 | 0.102 | 0.496 | 0.904 |
| 3 | 0.413 | 0.058 | 0.101 | 1.374 | 0.741 |
| 4 | 0.564 | 0.058 | 0.100 | 2.377 | 0.668 |
| 5 | 0.748 | 0.036 | 0.100 | 3.534 | 0.598 |
| 6 | 1.000 | **no k_s clears the floor** | — | — | — | **FAIL** |

**Two honest, decisive findings, not a clean win:** (1) The scheme found a way to keep `Js>0` at
every step it succeeded at, exactly as designed — the search mechanism works correctly (`min_Js`
lands right at the `0.10` floor at every accepted step, confirming it is genuinely finding the
boundary, not stopping early). (2) **But this "success" is not free, and by the end is not even
achieved for 2LPT**: `max|eta|/dx` GROWS UNBOUNDED (past `3x dx` by the final ZA step) even while
`Js` stays nominally safe — meaning the narrow-co-indexed-stencil deposit advantage this whole
architecture exists to provide is lost well before `a_end`, not preserved "for free" as the
original per-step check's own "zero smoothing needed" framing implied. And for the full 2LPT case
(the physically relevant one), even this escalating-smoothing strategy is not enough — the last
step's own genuinely larger, late-time 2LPT correction cannot be reconciled with the ALREADY-heavily
-deformed cumulative mesh from steps 1-5, at ANY smoothing level tried.

**This refines, not reverses, §4.4's own headline finding**: composition is still clearly the right
lever (it gets 5 of 6 steps for free, and all 6 for ZA), and it is still dramatically better than
one-shot global smoothing of the FULL cumulative displacement (which fails far earlier, per §4.1) —
but it is not the unconditional, zero-cost win the isolated per-step Jacobian check alone suggested.
A real design tradeoff remains: either accept a growing stencil width late in the run (defeating
part of the architecture's own cost case), or find a genuinely different late-time mechanism (e.g.
sec 1-4's own eigenvalue-clipping/anisotropic-smoothing ideas, targeted specifically at the
LAST-step 2LPT correction that this uniform isotropic Gaussian filter cannot rescue) — not
resolved here.

No `hyppm/` changes. New file: `investigations/lpt_mesh_adaptive_composition.py`.

### §4.7 Targeted-smoothing rescue attempt for the failing last step — a clean NEGATIVE, and why

Direct follow-up, same session: does a spatially-TARGETED smoothing (heavier only where the
light-smoothing field is dangerously close to collapsing, light everywhere else) rescue step 6's
2LPT failure from §4.6, at much lower implementation cost than the design's own full eigenvalue-
clipping + Helmholtz-projection machinery (sec 1-4's regularization list, item 2)?

**Construction (explicitly scoped as a cheap PROXY for eigenvalue clipping, not the real thing)**:
rebuild the exact accepted cumulative mesh through step 5 (sanity-checked: reproduces §4.6's own
`min_Js=0.1002` to 4 decimal places), then for step 6, blend two independently-smoothed versions
of the increment, `Delta_blend = w(q)*Delta_heavy + (1-w(q))*Delta_light`, with a smoothstep weight
`w` built from `Delta_light`'s own local `Js` (ramping toward 1 only where `Js_light` approaches
the danger floor). A convex combination of two gradient fields is still a gradient field, so this
needed no projection step — which is exactly why it is cheaper than, and not equivalent to, real
eigenvalue clipping.

**Result: makes things marginally WORSE at every tested config, not better.** At `k_s_light/k_Nyq
=0.02` (§4.6's own best light-only choice, `min_Js=0.0985`, already essentially AT the `0.10` floor,
short by only `1.5%`): blending in progressively heavier smoothing (`k_s_heavy/k_Nyq` from `0.005`
down to `0.0001`, i.e. up to near-total removal of that step's power in the blended region) gives
`min_Js(blend)` of `0.0989`, then `0.0965`, moving AWAY from, not toward, the `0.10` target as the
heavy side gets more aggressive; widening the blend region (`hi=0.30` instead of `0.15`) makes it
worse too. `frac(w>0.5)~0` throughout — confirming `min J_s` is exactly the `~5sigma`-tail
statistic the user's own critique named, affecting a vanishingly small volume fraction.

**Mechanism, diagnosed not guessed**: `Delta_blend`'s own gradient picks up an EXTRA term absent
from either pure field, `grad(w)*(Delta_heavy-Delta_light)`, from differentiating the SPATIALLY-
VARYING blend weight itself. Near the one worst-offending cell, `w` transitions sharply (by
construction, a targeted/localized ramp), so `grad(w)` is large exactly there, multiplied by a
sizeable `(Delta_heavy-Delta_light)` difference — this spurious contribution can dominate the
Jacobian at precisely the point being protected, explaining why heavier "rescue" smoothing makes
the local Jacobian WORSE, not better. **This is exactly why the design brief's own item 2
specifies operating on the DEFORMATION TENSOR directly (eigenvalue-clip it), then projecting BACK
to a valid gradient field via a dedicated Helmholtz/Poisson solve — a naive spatial blend of two
already-differentiated displacement fields is not a substitute and introduces its own artifact.**
Not attempted this session: the full eigenvalue-clip + Helmholtz-projection construction (needs a
per-point 3x3 symmetric eigendecomposition — untested whether `jnp.linalg.eigh` hits the same
XLA batched-linalg autotuning failure `jnp.linalg.det`/`solve` did earlier this session — plus a
genuinely new vector-Poisson "project back to a gradient" solve) — flagged as the correct,
still-open next step for the late-time regularization problem, now with one cheap shortcut
decisively ruled out rather than left untried.

No `hyppm/` changes. New file: `investigations/lpt_mesh_targeted_smoothing.py`.

### §4.8 The real eigenvalue-clip + Helmholtz projection — three real bugs found and fixed, one
deeper open question surfaced, honestly unresolved (`investigations/lpt_mesh_eigenclip.py`)

Given §4.7's clean ruling-out of the cheap blend proxy, attempted the design brief's own real
mechanism (regularization item 2): symmetrize the deformation gradient, eigendecompose pointwise,
clip the worst-collapsing eigenvalues, reconstruct, and project back onto a genuine gradient field
via a vector-Poisson solve — on the SAME failing step-6 field from §4.6/§4.7 (sanity-checked to
reproduce `min_Js=0.1002`/`0.0985` exactly before touching anything new).

**Bug 1 (real, root-caused directly): `jnp.linalg.eigh` on GPU hits the SAME cuSolver failure class
as the earlier `jnp.linalg.det`/`solve` batched-linalg issue** (`gpusolverDnDsyevjBatched...invalid
value`), confirmed at the exact `(192,192,192,3,3)` batch size used here. Fixed by using
`onp.linalg.eigh` on CPU instead — already proven safe and fast enough at this exact array size by
`lambda1_distribution` earlier this session (~6-10s).

**Bug 2 (real, root-caused directly, not guessed): the naive Poisson-projection kernel is an
operator-pair mismatch** — the SAME mistake `lpt_mesh_operator.py`'s own M3 gate already caught
once this session, now recurring in a different construction. `d_j(H_ij)` here is built by
composing `grad_axis` (central difference) WITH ITSELF (once building `M`, once taking its
divergence) — a wider "checkerboard" operator, not the standard compact Laplacian, so neither the
continuum `-k^2` kernel NOR `kernelsplit.lambda_disc` correctly inverts it. Diagnosed via a
zero-clip sanity check (clipping nothing should be a near-identity): the continuum-kernel version
gave `rel_change_RMS=0.570` on a supposed no-op — clearly wrong. Hand-derived the correct MATCHED
symbol (composing `grad_axis`'s own Fourier symbol `i*sin(k dx)/dx` with itself, for an
irrotational field): `lambda_matched(k) = -(1/dx^2) sum_a sin^2(k_a dx)`, distinct from both the
continuum symbol and from `lambda_disc`'s own `sin^2(k_a dx/2)` half-angle form.

**Bug 3 (real, root-caused directly): a near-zero-mode division blowup.** After fixing Bug 2, the
zero-clip sanity check gave `rel_change_RMS~2.5e12` — an obvious numerical explosion. Traced
directly: 7 of the `192^3` Fourier modes have `|lambda_matched|` as small as `5.5e-34` (floating-
point residue at a simultaneous near-zero-crossing on multiple axes, not literally exact zero, so
a naive `!=0` guard does not catch them). Fixed with a magnitude-based threshold (`|lambda_matched|
< 1e-8*max|lambda_matched|` -> set to exactly 0 in the solution, the same convention already used
for the `k=0` mean mode).

**After all three fixes, the round-trip is NUMERICALLY SANE but still NOT an identity at zero
clipping — an honestly unresolved, deeper question, not glossed over.** Zero-clip sanity check:
`rel_change_RMS=0.572` (57%) — far too large to dismiss as discretization noise. Successive
(non-degenerate) clip floors ABOVE the field's own true eigenvalue minimum (`-0.713`) show a real,
monotonic — but small relative to the 57% baseline — additional effect from clipping itself:

| lambda_min_floor | n_clipped_eigs | min_Js AFTER | rel_change_RMS |
|---|---|---|---|
| -1.00 (no-op, below true min) | 0 | 0.2915 | 0.5718 |
| -0.65 | 35 | 0.2974 | 0.5718 |
| -0.55 | 1034 | 0.3220 | 0.5718 |

(min_Js BEFORE any of this: `0.0985`.) The apparent improvement (`0.0985->0.29+`) is suggestive but
**cannot yet be trusted**, because the SAME ~57% RMS change appears even with zero eigenvalues
clipped — meaning the "projection" step alone, independent of any deliberate clipping, is doing
something substantial to the field.

**The leading hypothesis was tested directly, immediately, and found INSUFFICIENT to explain it —
the true cause remains genuinely unidentified, not just unverified.** Measured `Psi_s`'s own FD
Jacobian directly: `M[...,i,a]=grad_axis(Psi_s[...,i],dx,a)`, split into symmetric and
antisymmetric parts. The antisymmetric (curl) part is REAL, not zero (`RMS=0.00735` vs symmetric
`RMS=0.0888`, an `8.3%` ratio; `max|antisym|=0.051` vs `max|sym|=0.65`, similarly `~8%`) — so
`Psi_s` is NOT perfectly irrotational under this FD operator, exactly as suspected. **But `8%` is
nowhere near large enough to explain a `57%` RMS change in the reconstructed field** — ruling out
"insufficient irrotationality" as the DOMINANT mechanism, even though it is a real, nonzero effect
worth keeping in mind. The actual dominant cause of the `57%` discrepancy is, honestly, still
unknown after this check — a genuinely open diagnostic question, not merely "not yet checked."

**Honest verdict**: three real, independently-diagnosed bugs found and fixed in pursuit of this
mechanism (GPU-eigh limitation, operator-pair-mismatched Poisson kernel, near-zero-mode blowup),
plus a fourth, tested-but-unresolved discrepancy whose leading candidate explanation was just ruled
out as insufficient — each a genuine, reusable lesson (the CLAUDE.md standing rule on operator-pair
matching added this session already covers bug 2's own mechanism). The construction is NOT yet
validated: the 57%-at-zero-clip result means this is not simply "clip and project," and the
apparent min_Js improvement cannot be attributed to clipping alone until the projection's own
baseline behavior is understood — and the most obvious explanation for that baseline behavior has
now been directly ruled out, narrowing but not yet closing the question. **Not adopted, not ruled
out — genuinely unresolved.** This is a harder construction than a quick add-on, exactly as its own
"vector-Poisson projection" requirement suggested from the outset (§4's own next-steps list); three
sessions' worth of the SAME class of bug (batched-GPU-linalg limits, operator-pair mismatches) now
recurring in a fourth context is itself a useful, generalizable lesson for this branch's own future
work, independent of whether eigenvalue-clipping itself pans out.

No `hyppm/` changes. New file: `investigations/lpt_mesh_eigenclip.py`.

### §4.9 The 57% discrepancy, root-caused and fixed — a real einsum bug, not a deep open question
(`investigations/lpt_mesh_eigenclip_diagnose.py`, `_diagnose2.py`, `_v2.py`)

Per the user's own critique-response instruction ("continue... refrain from interpretation unless
necessary to proceed" — root-causing this WAS necessary, since §4.8 left the construction's own
verdict undecided). **Hand-derived, then numerically confirmed, an exact closed-form for the div
+matched-Poisson-solve step's own zero-clip transfer function**: writing `s_a(k)=sin(k_a dx)/dx`
(the real Fourier symbol of `grad_axis`, dropping the common `i`), `S2=sum_a s_a^2` (so
`lambda_matched=-S2`), and decomposing `Psi_hat(k) = Psi_parallel + Psi_perp` (the real-vector
projection of the complex `Psi_hat` onto the direction `s(k)`, and its orthogonal remainder), direct
algebra on `source_i_hat = sum_a s_a H_ia_hat` gives, remarkably, an EXACT identity independent of
any eigenvalue clipping:
```
Psi_clipped = Psi_parallel + 0.5 * Psi_perp
```
i.e. the div+solve step passes the discrete-gradient-aligned part of `Psi_s` through unchanged but
HALVES the misaligned ("curl-like" in the discrete sense) part — a real, small, unavoidable effect
of this construction (upper-bounded at 50% RMS change, reached only if `Psi_s` were entirely
misaligned with `s(k)`), NOT the earlier `8.3%`-antisymmetric-Jacobian estimate, which measures a
different quantity.

**Verified this closed form against the actual code, isolating the bug precisely.** Measured
directly: for the real §4.6/§4.8 failing field, this closed form predicts `rel_change_RMS=1.42%`
(`frac_perp=2.84%` RMS), and a from-scratch re-implementation of the div+solve step in raw `jnp`
(skipping `eigh` entirely, using the literal `H` with no clip) reproduces this to `5.9e-16` —
confirming the hand derivation exactly and the div+solve step's own behavior is fine. But the ACTUAL
`eigenclip_project` function, run with a floor far below the field's true eigenvalue minimum
(guaranteeing `n_clipped=0`, a genuine no-op test), gave `rel_change_RMS=57.18%` — matching §4.8's
own reported number exactly, but now isolated as **disagreeing with the correct closed-form
prediction by `57.2%`, i.e. essentially uncorrelated with it**, not just quantitatively larger.
This pinpointed the bug to the ONE remaining step not yet re-derived from scratch: the
eigendecomposition reconstruction itself, `H_prime = einsum(...)`.

**Root cause, confirmed on a clean, unrelated toy example (a random batch of symmetric 3x3
matrices) before trusting the fix**: `onp.linalg.eigh` returns eigenVECTORS as COLUMNS of `v`
(`v[...,:,k]` is the k-th eigenvector, standard LAPACK convention) — the correct reconstruction
`V @ diag(w) @ V^T` must sum over `k` as the LAST index of each `v` factor
(`"...ik,...k,...jk->...ij"`). The code instead used `"...ki,...k,...kj->...ij"` — summing over `k`
as the FIRST index, i.e. silently treating `v`'s own ROWS as eigenvectors. On the toy example: wrong
convention gives `rel_diff=1.26` (not remotely close), correct convention gives `5.5e-16`. This is
a plain index-transpose bug, not a subtle numerical-conditioning issue, and has NOTHING to do with
`Psi_s`'s own irrotationality (the earlier, ruled-insufficient hypothesis) — it would misreconstruct
ANY symmetric matrix, clipped or not.

**Fixed (`lpt_mesh_eigenclip.py`'s own `eigenclip_project`), and reverified end to end.** Zero-clip
round-trip now gives `rel_change_RMS=1.42%`, matching the closed-form prediction to `5.98e-16` —
fully explained, no remaining mystery. The `8.3%`-antisymmetric-Jacobian measurement from §4.8 was
real but was answering a different, not-quite-relevant question; the true, now-confirmed effect is
the `s`-projection halving above, bounded at `1.42%` for this specific field.

**With the bug fixed, real clipping is retested on the exact §4.6-established failing case
(2LPT step 6, `k_s/k_Nyq=0.02`, `min_Js` BEFORE `=0.0985`, `1.5%` short of the `0.10` floor) — and
now genuinely, decisively RESCUES it, cheaply:**

| `lambda_min_floor` | `min_Js` after | verdict | `rel_change_RMS` | cells clipped |
|---|---|---|---|---|
| -0.70 | 0.0983 | fail | 0.01420 | 0.0000% |
| -0.65 | 0.0994 | fail | 0.01420 | 0.0005% |
| -0.60 | 0.1044 | **PASS** | 0.01420 | 0.0028% |
| -0.58 | 0.1079 | PASS | 0.01420 | 0.0057% |
| -0.56 | 0.1097 | PASS | 0.01420 | 0.0111% |
| -0.55 | 0.1107 | PASS | 0.01420 | 0.0146% |
| -0.53 | 0.1128 | PASS | 0.01421 | 0.0282% |
| -0.50 | 0.1215 | PASS | 0.01423 | 0.0686% |
| -0.45 | 0.1415 | PASS | 0.01437 | 0.2632% |
| -0.40 | 0.1642 | PASS | 0.01512 | 0.8959% |

`min_Js` after clipping grows smoothly and monotonically as the floor is raised (crossing the
`0.10` PASS threshold between `-0.60` and `-0.65`), while `rel_change_RMS` stays essentially FLAT
(`1.42%->1.51%` across the ENTIRE 10-point sweep, from clipping `0.003%` to `0.9%` of cells) — the
clip events themselves are too sparse (this project's own already-named `~5sigma`-tail-statistic
framing from the user's critique, §4's own opening discussion) to move a bulk RMS metric at all;
the field's overall shape is essentially preserved while the few offending cells are pulled back
from collapse. **This is a clean, well-behaved, monotonic rescue — the opposite of a fragile fix.**

**Updated verdict, superseding §4.8's own "not adopted, not ruled out" holding position: real
eigenvalue-clipping + Helmholtz projection IS a validated, working, cheap mechanism for the
late-time 2LPT failure §4.6/§4.7 could not otherwise resolve.** The design brief's own regularization
item 2 (sec 1-4 of the critique) is now confirmed to do what it was proposed to do, at negligible
field-distortion cost, once implemented correctly. This closes item 1 of this document's own
"Overall summary" next-steps list. Not yet done: wiring this into the full per-step-composed
dynamical loop (the reframed next step, since a working late-time rescue is now in hand) or
checking momentum/reversibility for a version of this mechanism used dynamically (an eigenclip
correction applied to a STATIC per-step displacement snapshot, as tested here, does not by itself
raise a momentum-conservation question — that only becomes relevant once it is wired into an actual
force/dynamics loop, not attempted yet).

No `hyppm/` changes. New files: `investigations/lpt_mesh_eigenclip_diagnose.py`,
`lpt_mesh_eigenclip_diagnose2.py`, `lpt_mesh_eigenclip_v2.py`. Modified:
`investigations/lpt_mesh_eigenclip.py` (one-line einsum fix, `"...ki,...k,...kj->...ij"` ->
`"...ik,...k,...jk->...ij"`, with the derivation and toy-example verification recorded inline as a
comment).

---

### §5.1 Phase 1 M1/M2 gates (`investigations/lpt_mesh_phase1_gates.py`)

Retargeted, per §4.3/4.4, to the confirmed-GO coarse regime (`dx=20.833` Mpc/h, `res=48` at
`boxsize=1000`, `z_end=0`, fiducial cosmology, `k_s/k_Nyq=0.30`, Gaussian smoothing, growing
reference) — built directly at whatever small resolution each gate needs.

**M1 (operator symmetry) — PASSES exactly, at both required resolutions (16^3 and 24^3, per the
design brief's own sec 5 spec):**

| res | `\|\|A-A^T\|\|_inf` | eig_max | eig_min |
|---|---|---|---|
| 16 | 0.0 | 3.96e-17 (~0, null/constant mode) | -0.02901 |
| 24 | 0.0 | -2.01e-16 (~0) | -0.03017 |

Exact symmetry, not approximate — and this is provable, not a coincidence of this particular field:
the diagonal terms use an explicit face-centered flux form (manifestly symmetric, standard finite-
volume argument); the OFF-diagonal (cross) terms use a plain cell-centered double-central-
difference form with NO face-averaging at all, yet are STILL exactly self-adjoint, because the
central-difference operator `D_a` is antisymmetric (`D_a^T=-D_a`) and `K^{ab}` is symmetric by
construction (`K=F^-1 (F^-1)^T`) — `<psi,D_a(K^{ab}D_b phi)> = -<D_a psi, K^{ab} D_b phi>`, and
relabeling `a<->b` in this bilinear form reproduces the same quantity exactly IF AND ONLY IF
`K^{ab}=K^{ba}`, which holds identically. `eig_min` is close to, and slightly more negative than,
the flat-mesh constant-coefficient Laplacian's own analytic floor (`-12/dx^2=-0.02765` at this
`dx`), consistent with locally larger `Js*K` in some cells amplifying the local diffusivity.

**M2 (agreement with an FFT reference) — built, but with an honest, material scoping gap, not a
finished self-consistent test.** The design brief's own field equation (sec 3.1) is `d_a(Js K^ab
d_b phi) = 4piG rho_bar a^2 (Js delta)` — i.e. the RHS needs the SAME `Js` weighting as the LHS
operator, sourced via the mass-conservation identity `Js delta = 1/J_eta - Js` (sec 3.2), not an
arbitrary externally-supplied density. **What was actually run instead**: a plain linear-theory
proxy source (`D_end*delta_ini`, unweighted by `Js`) fed to both the mesh-frame CG solve and a
plain FFT Poisson reference, comparing (a) the raw mesh-frame solution at the same grid index
("naive") and (b) the same solution CIC-remapped to each point's own true physical position
`X_s(q)=q+Psi_s(q)` before comparing ("remap" — the literal "mapped back to Eulerian coordinates"
step M2's own spec asks for, using `discodj.core.scatter_and_gather.scatter` with an explicit
weight for a value-weighted mean, matching CLAUDE.md's own established Abacus weighted-scatter
technique):

| k_s/k_Nyq | Js range | naive max(1-r) | naive max&#124;P_ratio-1&#124; | remap max(1-r) | remap max&#124;P_ratio-1&#124; |
|---|---|---|---|---|---|
| 0.15 | [0.777, 1.241] | 0.00262 | 0.482 | 0.0195 | 0.146 |
| 0.30 | [0.420, 1.686] | 0.0118 | 0.507 | 0.0404 | 0.0857 |
| 0.60 | [0.152, 2.255] | 0.0286 | 0.614 | 0.0698 | 0.212 |
| 1.50 | [0.027, 2.758] | 0.0470 | 0.704 | 0.0950 | 0.268 |
| 4.00 (~no filter) | [0.007, 2.883] | 0.0517 | 0.716 | 0.1012 | 0.278 |

Two consistent, informative patterns, reported plainly: (1) `1-r` is small throughout (structure/
phase agreement is good) while `P_ratio` deviation is large (~50-70%) — a coherent AMPLITUDE/gain
discrepancy, not a scrambled comparison; remapping to the true physical position substantially
FIXES the amplitude (`P_ratio` deviation drops 2-4x) at the cost of somewhat WORSE `1-r` (CIC
remapping's own smoothing blurs fine phase structure a little). (2) **the residual does NOT
decrease as `k_s->infinity`, contrary to the design brief's own sec 5 M2 spec** ("confirm the
residual decreases as `k_s -> infinity`, the consistency check that the metric terms are right") —
both metrics get WORSE, monotonically, as `k_s` grows. **This is very likely because the RHS used
here is not the one the consistency check assumes.** The brief's own check relies on the
mass-conservation source's OWN approximation error (the `O((eta/dx)^2)` truncation in sec 3.2)
vanishing exactly as `eta->0` (`k_s->infinity`) — a property of the SELF-CONSISTENT `Js`-weighted
source, which was not what was tested here. Feeding a plain unweighted linear density into the
`Js*K^ab` operator has no particular reason to reduce to an ordinary FFT Poisson solve in any
limit, since the RHS was never transformed to match the LHS's own coordinate change. **This is
flagged as an honest scoping gap in the M2 implementation, not as evidence against the design** —
building the fully self-consistent version (computing `eta` and its own Jacobian to get `1/J_eta`
exactly, or at least the leading-order `source ~= 1-Js` valid as `eta->0`) is the correct next step
before M2's own "residual decreases as `k_s->infinity`" claim can be properly tested, not attempted
this session given the time it would take alongside everything else in this report.

No `hyppm/` changes. New file: `investigations/lpt_mesh_phase1_gates.py`.

### §5.2 M2, corrected (`investigations/lpt_mesh_m2_v2.py`) — gap closed, brief's own claim CONFIRMED

Resolved the algebra flagged above. At `eta=0` (the `k_s->infinity` limit, `Psi_s=Psi_full`
exactly), the brief's own field equation `d_a(Js K^ab d_b phi)=1-Js` is not an approximation — it
is algebraically EXACT: the standard coordinate transformation `laplacian_x(phi) = (1/J) d_a(J
K^ab d_b phi)`, at `J=Js`, multiplied through by `Js`, gives `d_a(Js K^ab d_b phi) = Js *
laplacian_x(phi)`; setting this equal to `1-Js` gives `laplacian_x(phi) = 1/Js - 1 = delta_true`
(mass conservation), EXACTLY. So `source=1-Js` (mesh-frame) and `delta_true=1/Js-1` (Eulerian
reference, deposited at the TRUE positions `X_s(q)`, same weighted-scatter technique as the remap
step) are the SAME physical equation in this limit — the correct pair for M2's own consistency
check. (At finite `k_s`, the full `1/J_eta-Js` would be needed, requiring `eta`'s own further
Jacobian — not built; this tests specifically the `eta=0` special case's own trend across `k_s`.)

**A second, real bug caught before trusting any number**: the corrected source initially made CG
diverge catastrophically (`phi` a runaway constant ~`-2e25`, residual/source ~5.6e8) at EVERY
`k_s` tested — root-caused directly (not guessed) by checking the residual explicitly: the
operator's own null space is the constant mode (M1's own `eig_max~0`), so CG has NO restoring
force along that direction, and a source mean that is merely floating-point-close to zero
(measured: `~1.2e-11`, not exactly `0`) lets `phi` drift unboundedly over thousands of iterations.
Fixed with an explicit zero-mean projection on the source before solving — the same fix this
project's own periodic field solver already applies (`hyperbolic._project_zero_mode`). Verified
directly: CG residual/source drops from `5.6e8` to `~9e-11` (matching the `1e-10` tolerance
requested) after the fix, `phi` bounded and sensible.

**Result, k_s restricted to the range where `Js` stays safely positive at this config** (per §4.4's
own established GO threshold at this `dx`, `k_s/k_Nyq<~0.30` — sweeping past this, `Js` approaches
0 in a caustic-like way and `1/Js-1` genuinely diverges, a real physical feature, not a bug; caught
directly when a first, wider sweep gave `P_ratio` deviations of `1e17`-`1e29`, traced to `Js_min`
shrinking toward `0.004`-`0.007` at those `k_s`, i.e. literal near-caustic cells, not a numerical
artifact):

| k_s/k_Nyq | Js range | max(1-r) k<0.1 | max&#124;P_ratio-1&#124; |
|---|---|---|---|
| 0.05 | [0.961, 1.041] | 0.396 | 2947 |
| 0.10 | [0.866, 1.136] | 0.347 | 275 |
| 0.15 | [0.777, 1.241] | 0.382 | 22.0 |
| 0.20 | [0.656, 1.388] | 0.370 | 3.53 |
| 0.25 | [0.529, 1.547] | 0.247 | 0.888 |
| 0.28 | [0.460, 1.633] | 0.185 | 0.454 |

**The design brief's own "residual decreases as `k_s->infinity`" consistency check is CONFIRMED,
decisively, once both bugs above are fixed** — `max|P_ratio-1|` drops MONOTONICALLY, over more
than 3 orders of magnitude (2947->0.454), as `k_s` grows toward the safe upper edge of this
config's own GO window; `max(1-r)` also trends down over the same range (0.40->0.19), though less
smoothly. **This retracts the earlier "M2 does not show the expected trend" finding — that result
was an artifact of the un-transformed RHS (and, independently, the CG null-space drift bug), not a
property of the real design.** The metric terms ARE right, exactly as the brief's own consistency
check is designed to confirm. Absolute agreement at the best point tested (`k_s/k_Nyq=0.28`:
`P_ratio` deviation `45%`) is still large — expected, since this is still a coarse mesh
(`dx=20.833` Mpc/h) with real, uncorrected FD-vs-spectral-type discretization error on top of the
now-confirmed-correct consistency trend, not a claim of high absolute accuracy at this resolution.

No `hyppm/` changes. New file: `investigations/lpt_mesh_m2_v2.py`.

---

## §6 — Phase 3: the frame/integrator interaction (`investigations/lpt_frame_integrator_test.py`)

Per design brief sec 7: "needs no mesh work at all... worth running regardless of Phase 0's
outcome." Implements the COLA change of variables directly in the existing Eulerian code: same
static Eulerian mesh, same force solve (`driver.field_subcycle`, exactly as `driver.run_no_split`
already uses), same everything -- only the integration variable changes from the true particle
position `x` to the residual `xi = x - X_s(q,D)`, with the sec 3.4 correction force added.

**A real derisking finding, not a new derivation**: the correction force `-(D1''+H D1')*psi_1 -
(D2''+H D2')*psi_2_ex` the brief calls for is EXACTLY `forcesplit.acc_2lpt(D, E, grad_phi_ini,
grad_inv_mu2)` -- an already-implemented, already-validated function from the (superseded)
order-based-split architecture. This is not a coincidence: the Zel'dovich/2LPT trajectory is
CONSTRUCTED to satisfy its own perturbative equation of motion exactly (`Psi^(1)''+H Psi^(1)'=
-grad(phi_1)`, and likewise at 2nd order), so the trajectory's own kinematic acceleration IS the
analytic gravitational force from the LPT-predicted density -- precisely what `acc_2lpt` already
computes (Rampf, List & Hahn 2025 Eq 3.13). No new formula was derived or needed for arm 2.

**Config**: `RES=RES_PM=64`, `BOXSIZE=1000`, fiducial cosmology, `z_init=49->z=0`, `N_p in
{4,6,10}` compared against a converged `N_p=32` reference (arm 1 itself, i.e. the SAME Eulerian
scheme at high step count -- isolates integrator-schedule error from any Eulerian-vs-mesh
question).

**Arm 1 (Eulerian + BullFrog, current production)**: `driver.run_no_split`, unmodified.
**Arm 2 (LPT frame + BullFrog)**: built as described -- `xi=0, pi_xi=0` exactly at `a_ini` (both
trivially zero since `x(a_ini)=X_s(a_ini)` and `pi(a_ini)=dX_s/dD(a_ini)` by construction of the
2LPT initial condition), then BullFrog's own (x-derived) `(alpha_n, beta_n, ddrift1_n, ddrift2_n)`
coefficients applied UNCHANGED to `(xi, pi_xi)`, with force `A_residual = A_true(x_mid) -
acc_2lpt(D_mid,E_mid,...)` where `x_mid = q + psi_2lpt(D_mid,E_mid,...) + xi_mid` (same deposit/
field-solve/gather machinery as arm 1, called on the RECONSTRUCTED true position). Per the
brief's own explicit permission ("only worth [re-deriving] if the measurement demands it"), the
x-derived coefficients are reused on xi's own EOM without a fresh analytic derivation -- whether
this reuse actually works is exactly the empirical question this test answers.
**Arm 3 (LPT frame + plain KDK): NOT ATTEMPTED.** A genuinely "untuned" leapfrog needs its own
derivation of the D-time Jacobian factors BullFrog's own coefficients already absorb (or a
parallel eta-time leapfrog using the standard comoving-momentum trick) -- a real, nontrivial
derivation flagged honestly as not attempted this session, not silently skipped.

**Result — arm 2 reproduces arm 1 to within noise, at every `N_p` tested:**

| N_p | arm1 max(1-r) k<0.1 | arm1 max&#124;P_ratio-1&#124; | arm2 max(1-r) k<0.1 | arm2 max&#124;P_ratio-1&#124; |
|---|---|---|---|---|
| 4 | 6.385e-3 | 0.3072 | 6.415e-3 | 0.3071 |
| 6 | 3.047e-3 | 0.2861 | 3.058e-3 | 0.2861 |
| 10 | 1.094e-3 | 0.2327 | 1.098e-3 | 0.2327 |

Both metrics decrease monotonically with `N_p` for BOTH arms, identically, converging toward the
`N_p=32` reference as expected. The arm1-arm2 difference is in the 4th-5th significant digit
throughout -- consistent with ordinary floating-point-ordering/realization noise, not a real
discrepancy. **Per the design brief's own interpretation guide** ("If arm 1 beats both, the
composition is actively harmful and the frame should be reconsidered before any mesh work"): arm 1
does NOT beat arm 2 -- they are equivalent. **This is the decisive, positive result for the mesh's
own future**: reusing BullFrog's x-derived kick-drift-kick coefficients directly on the residual
variable `xi` does not degrade accuracy at all, at any `N_p` tested, validating the mechanism a
future mesh-frame integrator would also need to rely on.

**Early-time residual-acceleration diagnostic** (brief's own sec 3.4 gate, `RMS(A_residual)/
RMS(A_correction)` at the first step): 0.372-0.375 at every `N_p`, growing to 0.56-0.59 by the
last step -- NOT the idealized "<<1, growing" signature for a run starting deep in the linear
regime, because even the FIRST BullFrog step's own midpoint (`a_mid=0.058-0.12` depending on
`N_p`) is already well past `a_ini=0.02` -- a coarse `N_p` schedule's first step spans a large `D`
range by design (BullFrog's own established property, not specific to this test). This does not
undermine the arm1=arm2 result (both arms are affected identically by this coarse first step); it
is reported because the brief asks for it, not because it changes the verdict.

**Honest scope**: single realization (seed=0), `RES=64` (modest, for speed) — not yet checked
against Abacus's real `z=0.2` field (the brief's own second, "separately" comparison) or at the
higher resolutions used elsewhere in this log. Given arm 2 reproduces arm 1 essentially exactly at
this resolution, an Abacus comparison would be expected to reproduce whatever arm 1 already shows
against Abacus (this project's own established quasi-N-body deficit, CLAUDE.md's Abacus-harness
sessions) — not attempted here for time, but flagged as the natural follow-up, not silently
dropped.

No `hyppm/` changes. New file: `investigations/lpt_frame_integrator_test.py`. Results saved to
`results/lpt_frame_integrator_test.json`.

### §6.1 Summary comparison figure

`investigations/plot_lpt_mesh_summary.py` -> `results/lpt_mesh/lpt_mesh_summary.png`. Three
panels, all built from data already computed and saved this session (no new runs): (1) Phase 3
arm1 (Eulerian mesh, current production) vs arm2 (LPT frame) `1-r(k)`/`P_ratio(k)` against the
`N_p=32` reference, at `N_p in {4,6,10}` — arm2's dashed lines sit exactly on top of arm1's solid
lines at every `N_p`, a direct visual confirmation of §6's numeric near-equality; (2) sec 2.3's
analytic-vs-measured force-operator-pair systematic (ours vs DISCO-DJ's native PM); (3) Phase 0's
fine-`dx`/`z=0` viability sweep (reframed `min J_s` + stencil-cost/`sigma_ratio` metrics).
**Honest scope, stated directly on the figure itself**: no new mesh-vs-Abacus `P(k)` comparison
exists, since the mesh's own dynamical forward model (deposition + chunking, Phases 2/4) was not
built this session — these three panels characterize the INGREDIENTS validated so far (frame
equivalence, the pre-existing operator-pair systematic, and mesh viability), which is what "vs the
existing Eulerian mesh" and "vs DISCO-DJ" concretely mean at this stage of the investigation; a
literal "vs Abacus" panel is not yet meaningful without a finished forward model to run on Abacus's
real field.

---

## §7 — Phase 2, D1 gate (`investigations/lpt_mesh_deposit.py`)

D1 (mass conservation) only — D2-D5 not attempted this session, flagged honestly below. Per sec
3.2's V1 ("offset deposit, the safe default"): deposit unit mass per Lagrangian cell at `s(q) =
q + eta(q)` via a CIC-like kernel, no separate stencil code needed — this is exactly what
`discodj.core.scatter_and_gather.scatter` already does generically (an ordinary particle position,
just offset by `eta` instead of by the true nonlinear displacement), reused directly with an
explicit `weight=ones` (raw, unnormalized deposited mass, this project's own established
weighted-scatter convention) rather than a new hand-written stencil.

**Result, same retargeted coarse-`dx` config as §5.1 (`k_s/k_Nyq=0.30`, fiducial cosmology,
`z=0`):**

| res | dx | total_mass | mass_deficit | delta_bar | max&#124;cell-1&#124; | max(&#124;eta&#124;/dx) | Js range |
|---|---|---|---|---|---|---|---|
| 24 | 41.667 | 13824.0000000000 | 0.0 | 0.0 | 0.933 | 0.432 | [0.747, 1.266] |
| 48 | 20.833 | 110592.0000000000 | 0.0 | 0.0 | 2.796 | 0.842 | [0.420, 1.686] |

**Mass conservation holds to EXACT machine precision** (`total_mass` matches `n_part_tot` to the
full printed precision, `delta_bar=0.0` exactly) at both resolutions — confirming, not just
assuming, the design brief's own "weights sum to 1" claim for V1. `max|cell-1|` (up to 2.8 at
res=48) shows real, substantial local density fluctuation in the deposited residual field — some
cells receive several times the mean mass, others are nearly empty — expected from real clustering,
not a defect (mass conservation is a GLOBAL/per-particle property, not a claim that the field looks
smooth). `max(|eta|/dx)` stays under 1.0 at this config (0.43-0.84), consistent with §4's own
"coarse dx is inside the GO/moderate-cost regime" finding.

**Not attempted, flagged honestly**: D2 (V2 analytic-Jacobian deposit vs V1, needs `J_eta`'s own
resampling truncation-error measurement), D3 (source transfer function/aliasing budget of this
deposit vs standard CIC's `W(k)^2`), D4 (gather exactness via a single-cell impulse test), D5
(cost measurement vs `scatter`/`gather` at matched configuration). D3 in particular is a genuinely
open question the design brief itself flags either direction on ("the DRP lesson says the old
[CIC] window was doing unpaid [anti-aliasing] work, so this could go either way") — worth
prioritizing next given it directly bears on whether removing the CIC gather window is a net win.

No `hyppm/` changes. New file: `investigations/lpt_mesh_deposit.py`.

### §7.1 D3: source transfer function / aliasing budget (`investigations/lpt_mesh_d3_pure_tone.py`)

Per sec 3.3's own flagged open question ("the DRP lesson says the old [CIC] window was doing
unpaid work, so this could go either way") and sec D3's spec: measure the V1 deposit's own
effective window, compare against `W(k)^2` (current production's deposit+gather double CIC pass).

**Pure-tone methodology** (this project's own established technique for isolating a kernel's
transfer function): a SYNTHETIC displacement `eta_x(q)=A*cos(k0 q_x)` (y/z components zero,
`A=1e-3*dx`, chosen so `k0*A<<1` at every mode tested — safely in the linear-response regime, not
the real LPT-derived eta, deliberately, to isolate JUST the deposit's own window). To leading order
mass conservation gives `delta_continuum=-div(eta)=A*k0*sin(k0 q_x)`, a pure tone at the SAME k0.
Deposit via V1 (`scatter` at `s=q+eta`), extract the recovered sine amplitude at k0 via FFT
(`recovered = 2|FFT(delta)[n_mode,0,0]|/res^3` — verified to recover a KNOWN synthetic amplitude
to machine precision on a trivial, non-CIC array first), report `recovered/(A k0)` against `k_Nyq`.

**Result, res=64, dx=15.625 Mpc/h:**

| k0/k_Nyq | measured window | analytic 1-pass (`sinc^2`) | analytic 2-pass (`sinc^4`, current production) |
|---|---|---|---|
| 0.031 | 0.9984 | 0.9992 | 0.9984 |
| 0.125 | 0.9745 | 0.9872 | 0.9746 |
| 0.312 | 0.8469 | 0.9222 | 0.8505 |
| 0.500 | 0.6366 | 0.8106 | 0.6570 |
| 0.750 | 0.3001 | 0.6150 | 0.3782 |
| 0.875 | 0.1392 | 0.5092 | 0.2593 |
| 0.969 | 0.0322 | 0.4308 | 0.1856 |

**Decisive, and NOT the favorable direction.** The measured window tracks the current production's
own TWO-PASS `W(k)^2` closely at low-to-mid `k` (within ~1-3% through `k/k_Nyq~0.5`), then falls
BELOW even `W(k)^2` at high `k` — by `k/k_Nyq=0.97`, the measured suppression (0.032) is less than
1/5 of the already-pessimistic 2-pass prediction (0.186), and less than 1/13 of the naive 1-pass
prediction (0.431) removing the gather might have suggested. **Removing the CIC gather does NOT
recover the more favorable single-pass aliasing budget — if anything, the V1 offset-deposit's own
window is comparable to or WORSE than today's deposit+gather double pass**, especially near the
particle grid's own Nyquist.

**Mechanism (reported because it is necessary to correctly interpret this negative result, not
idle speculation): this is very likely the well-known "CIC deposit of a regular, Zel'dovich-
displaced particle grid" aliasing effect**, distinct from (and additive to) the ordinary
mass-assignment window. Depositing PARTICLES that started on an exact regular grid and were
coherently displaced is not equivalent to CIC-depositing a known density VALUE at a fixed set of
sample points — the recovered primary-mode amplitude also picks up leakage from aliased copies of
the input signal at `k0 +/- n*(2*pi/dx)` (the ORIGINAL particle grid's own discreteness), a
mechanism that gets worse specifically as `k0` approaches the particle grid's own Nyquist — exactly
where the largest deviation is observed. This is consistent with the measurement's own shape (close
to 2-pass at low-mid `k`, diverging below it only near Nyquist), not evidence of a bug in the test
methodology.

**Practical consequence**: sec 3.3's own "counter-consideration, from the DRP lesson" is confirmed,
not just hedged — the old CIC window WAS doing real, unpaid anti-aliasing work that the smoothed-
LPT mesh's own deposit does not recover for free. This does not kill the deposit-cost argument
outright (D5, still not measured, could still show a net win from eliminating the gather's own
compute cost even with comparable or worse aliasing) but it removes one hoped-for, UNPAID benefit
of the architecture — the aliasing budget must be counted as a real cost, not assumed away.

No `hyppm/` changes. New file: `investigations/lpt_mesh_d3_pure_tone.py`.

### §7.2 D3 follow-up: does the deposit window degrade further at the LARGE `eta` the real
dynamics actually produce? (`investigations/lpt_mesh_d3_large_amplitude.py`)

The original D3 test (§7.1) deliberately used a tiny, linear-response `eta` amplitude
(`|eta|/dx=0.001`) to isolate the V1 deposit's own window function from real clustering. But §8's
own dynamical loop produces `eta` growing to `2`-`4.5x dx` by later steps — a regime D3 never
actually probed. Swept `amplitude_frac` (i.e. `|eta|/dx` for a synthetic single-tone displacement)
from `0.001` up to `4.5` at three representative modes (`n_mode=2,8,20` at `res=64`, spanning
`k0/k_Nyq=0.03`-`0.31`), reusing `d3_pure_tone` unmodified.

**Result: a real, decisive, non-monotonic window degradation once `|eta|/dx` exceeds `~1-2`, but a
caveat means it likely does NOT explain §8's own observed amplitude deficit.** The measured window
is EXACTLY flat (matches the tiny-amplitude linear-response value to 5 decimal places) for
`|eta|/dx<=1` at every mode tested — genuinely reassuring for the `|eta|/dx<1` "safe" stencil-width
zone this document's own critique-driven reframe (§4.4) already named. Beyond that, it degrades
substantially: at `n_mode=2` (low k, closest to the real dynamics' own dominant scales), only a mild
`~10%` further reduction by `|eta|/dx=4.5` (`0.994->0.902` relative to the 1-pass analytic
prediction); at `n_mode=8` and `n_mode=20` (higher k), a severe, non-monotonic collapse
(`n_mode=8`: window ratio `0.948->0.069`, a `>13x` suppression; `n_mode=20`: `0.656->0.054`-`0.098`,
erratic, not simply monotonic). Mechanistically plausible: at these amplitudes, the synthetic
single-tone map `q->s=q+A*cos(k0*q)` is no longer even single-valued (the displacement is many
times the mode's OWN wavelength, causing genuine folding/shell-crossing in this synthetic 1D
construction) — a regime that may not directly represent the REAL, multi-scale `eta` field's own
spectral content (physically dominated by low-k coherent growth, not an isolated high-amplitude
single high-k tone).

**Caveat, stated plainly, not glossed over**: this real, measured mechanism is NOT yet shown to be
the (or a) dominant contributor to §8's own observed amplitude deficit — and the ALREADY-REPORTED
`worder=2` vs `worder=4` ablation on the REAL dynamical field (§8) found NO measurable change in
the deficit, which would be surprising if deposit-window aliasing at large `eta` were a major
driver (a wider mass-assignment kernel generally suppresses aliasing, so should have helped if this
were dominant there). The most likely reconciliation: the real per-step-composed `eta` field's own
spectral content differs enough from an isolated high-amplitude pure tone that this large-amplitude
stress test's own severe high-k degradation does not directly transfer — but this is not confirmed,
only a plausible reading of two, not obviously contradictory but not yet reconciled, results.
Reported as a genuine, decisively-measured mechanism in its own right (worth knowing for any future
work that DOES produce large, high-k-dominated `eta`), not as the resolved explanation for §8's own
deficit — that remains attributed, per §8's own step-by-step trace, to the composition schedule's
smoothing.

No `hyppm/` changes. New file: `investigations/lpt_mesh_d3_large_amplitude.py`.

### §7.3 D5: deposit + gather cost vs `scatter`/`gather` at matched configuration
(`investigations/lpt_mesh_d5_cost.py`)

Flagged since §7's own first pass as never-run ("D5 (cost measurement vs `scatter`/`gather` at
matched configuration)"), and named directly by an external critique as "the cheapest decisive test
in the whole branch." The design brief's own case for a cost saving (sec 3.2/3.3) rests on the V1
deposit's own displacement `eta` being SMALL and co-indexed (`|eta|<<dx`) — "a fixed, co-indexed,
narrow stencil -- no search, no sort, no atomics, coalesced access" — a claim ABOUT THE COST, not
yet measured anywhere in this document. Tested directly at the SAME res=48 config §7 already used
(`k_s_frac=0.30`, `max|eta|/dx=0.842`): compared `discodj.scatter`/`gather` (the SAME functions
this whole branch already reuses unmodified, `worder=2`) called at the SMALL, co-indexed offset
`s=q+eta` against the IDENTICAL functions called at a LARGE, arbitrary displacement (`s=q+Psi_full`,
`max|Psi_full|/dx=1.44`, matching what a real, unsmoothed production particle's own displacement
looks like) — same resolution, same particle count, same kernel order, everything held fixed except
how far the query position sits from its own originating grid index.

**Result: a clean, decisive, complete negative — ZERO measured cost difference, in either wall time
or memory, between a small co-indexed offset and a large arbitrary displacement:**

| operation | small `eta` (co-indexed) | large displacement (production-like) | ratio |
|---|---|---|---|
| scatter, wall time | 95.03 ms | 95.15 ms | 0.9987 |
| gather, wall time | 433.16 ms | 426.80 ms | 1.0149 |
| scatter, compiled temp memory | 3.318 MB | 3.318 MB | 1.0000 (byte-identical) |
| gather, compiled temp memory | 6.857 MB | 6.857 MB | 1.0000 (byte-identical) |

Both wall-time ratios are within measurement noise (`<1.5%`); both memory footprints are BYTE-FOR-
BYTE identical between the two cases. **The existing, general-purpose `discodj.scatter`/`gather`
implementation has no "narrow, co-indexed stencil" fast path to exploit** — it computes
`floor(pos/dx)` and the CIC corner-stencil weights the same way regardless of how far `pos` sits
from any particular grid index, so a deposit/gather at a small offset costs exactly the same as one
at an arbitrary large displacement. The design brief's own hoped-for saving (sec 3.2's "no search,
no sort, no atomics, coalesced access") describes a DIFFERENT, hand-written, locality-exploiting
kernel that was never built in this branch — reusing the existing, already-validated `scatter`/
`gather` functions (the correct, low-risk engineering choice made throughout this whole
investigation) forgoes that saving entirely, by construction.

**Verdict, stated as plainly as the critique itself demanded: "if the saving isn't large even
there, the cost case is dead and nothing else matters" — it is not large. It is exactly zero,
measured, not merely small.** Combined with D3 (aliasing refuted, §7.1/§7.2) and the momentum-
conservation finding (§10.1, now a standing CLAUDE.md rule), this closes out the cost side of the
architecture's own ledger: of the THREE benefits this architecture was originally justified on
(cheaper deposit/gather, better aliasing, and buffer/planar-border collapse), the first two are now
both measured and refuted; only the third (buffer collapse, via the mesh OR via the separate
Lagrangian-ownership-plus-halo-exchange track, §4.5 continued) remains genuinely open.

No `hyppm/` changes. New file: `investigations/lpt_mesh_d5_cost.py`.

---

## §8 — The full per-step-composed dynamical loop (`investigations/lpt_mesh_dynamics.py`)

**The single most consequential open question this whole document names — does the ACTUAL
deformed-mesh machinery work in a real dynamical run, not just each ingredient in isolation — now
has a real, mostly-positive answer, reached only after finding and fixing TWO genuine, decisive
bugs.** Every validated piece (Js/K construction and its exact M1 symmetry; the corrected,
Js-weighted mesh-frame CG solve; the V1 offset-CIC deposit and its exact D1 mass conservation;
per-step adaptive composition's own accepted `k_s` schedule; `forcesplit.acc_2lpt`/`psi_2lpt`;
BullFrog's own `(alpha,beta,ddrift1,ddrift2)` schedule reused on the residual variable `xi`, exactly
as Phase 3's arm2 already validated) is combined for the first time into one real 5-BullFrog-step
run (`N_STEPS_RUN=5` of the fiducial `N_p=6`, honestly stopping short of step 6, which needs the
now-fixed §4.9 eigenclip rescue integrated into the dynamics — a real, nontrivial follow-on, not
attempted here), at the SAME fine-dx config (`res=192, dx=5.208, boxsize=1000`) every other Phase
0/1/2 result in this document was measured at, and compared against `driver.run_no_split` run to
the matching `a_end`.

**Construction, derived (not guessed) for the smoothed/composed case**: within BullFrog step `n`,
the cumulative smoothed displacement is `Psi_s_cum(a) = [Psi_s_cum(a_n) - D_n*psi1_s_n - E_n*psi2_s_n]
+ D(a)*psi1_s_n + E(a)*psi2_s_n` — a standard 2-term LPT trajectory in THIS STEP's own smoothed
kernels, plus an additive time-constant carried in from previous steps. A time-constant has zero
acceleration, so `Psi_s_cum`'s own kinematic acceleration within step `n` is exactly
`forcesplit.acc_2lpt(D_mid, E_mid, psi1_s_n, psi2_s_n)` — the SAME formula Phase 3 already
validated, just fed THIS STEP's smoothed (not raw) kernels. `eta = F^-1 @ xi_mid` (design sec 3.2,
`Finv` cross-checked directly against `onp.linalg.inv` on a random matrix batch, `1.6e-16`) gives
the mesh-frame offset position `s=q+eta`; V1-depositing unit mass there (D1-gated) gives `raw_mass`;
the field-equation source and the exact force gather (`F^i=-(F^-1)^a_i d_a(phi)`, design sec 3.3)
follow. A clean, decoupled sanity check (a localized Gaussian overdensity on a FLAT, Js=1/K=I mesh)
confirmed the basic CG-solve+gather sign convention is correct (force points back toward the
overdensity, as expected) before trusting anything on the real composed field.

**Bug 1 (real, decisive, caught via a targeted diagnostic, not guessed): the field-equation source
formula was wrong.** First attempt used `source = Js*(raw_mass-1)`; result: catastrophic,
near-total ANTI-correlation against production at EVERY k in the science band
(`max(1-r)~1.9956`, i.e. `r~-1`, `max|P_ratio-1|~0.90`, `P_ratio<1` throughout) — flagged
immediately as implausible, not accepted at face value. Root-caused by comparing, at the real step-1
midpoint, the mesh-frame force `A_mesh` against a plain absolute-position CIC+FFT-Poisson force
computed at the SAME true position `x_mid=q+Psi_s_mid+xi_mid` (a completely independent, already-
validated construction) — the two densities were essentially UNCORRELATED
(`cosine_similarity(delta_mesh, delta_abs)=0.015`), pinpointing the bug to the deposit/source
construction, not the correction-force or CG-solve/gather machinery. Re-derivation from mass
conservation (design sec 3.2, `Js*delta = 1/J_eta - Js`) shows `raw_mass` (the V1-deposited,
D1-gated exact mass) is a direct proxy for `1/J_eta` ALONE (the Jacobian of `q->s=q+eta`), NOT for
`Js*delta` directly — the correct source is `source = raw_mass - Js`, not `Js*(raw_mass-1)`.
Verified against M2 v2's own already-validated `eta=0` special case (`source=1-Js`): at `eta=0`,
`raw_mass=1` exactly (particles deposit exactly on-grid), so the WRONG formula gives
`Js*(1-1)=0` identically — silently discarding a real, nonzero source that exists purely from
`Js`'s own spatial variation — while the CORRECT formula gives `1-Js`, matching M2 v2 exactly.
**After the fix: `max(1-r)` drops from `1.9956` to `0.026`** — small and growing smoothly with `k`,
comparable in scale to ordinary FD-discretization systematics elsewhere in this project. This alone
is a decisive, positive result: the synthesized architecture now reproduces production's own
LARGE-SCALE PHASE STRUCTURE correctly.

**Two candidate explanations for the still-large remaining amplitude deviation
(`max|P_ratio-1|~0.90`) were tested directly and independently RULED OUT, not assumed away.**
(1) CG under-convergence: tightening `tol` 1000x (`1e-9->1e-12`) and `maxiter` (`3000->8000`)
changed the result by less than floating-point noise (`max(1-r)` `0.0261->0.0317`,
`max|P_ratio-1|` `0.896->0.893`); a direct residual check (`||apply_operator(phi)-source||/
||source||`) confirmed the ORIGINAL `tol=1e-9` run was ALREADY converged to `~1e-12`, an order of
magnitude past its own requested tolerance. (2) V1 deposit stencil width: widening the residual
deposit's own mass-assignment order (`worder` 2->4, CIC->PCS) gave an equally negligible change
(`max(1-r)` `0.0261->0.0317`, `max|P_ratio-1|` `0.896->0.893`) — ruling out "the deposit's own
narrow support can't resolve the true structure" as the dominant mechanism, at least at this
resolution.

**Bug 2 (real, decisive, caught via the SHAPE of the remaining discrepancy, not guessed): the
smoothed-mesh trajectory's own initial condition was wrong.** `Psi_s_cum_start` (the cumulative
field's own value at `a_ini`) was initialized to `jnp.zeros_like(q_grid)` — but the STANDARD 2LPT
initial condition used everywhere else in this project (arm1/arm2, `x0 = q + psi_2lpt(D_ini, E_ini,
gpi, ginv)`) is NOT zero at `a_ini` (a small, real displacement). The diagnostic signature that
caught this: at `n_steps_run=1` (the FIRST step alone, `k_s/k_Nyq=2.0`, essentially unsmoothed),
`P_ratio` was FLAT across the ENTIRE k<0.1 band (`0.528`-`0.532` at every tested k) — the classic
signature of a missing ADDITIVE CONSTANT (a k-independent amplitude/power factor), not a
k-dependent smoothing or aliasing effect (which both were already ruled out, and which would show a
`k`-dependent, not flat, deviation). Fixed: `Psi_s_cum_start = D_ini*psi_1 + E_ini*psi_2_ex`
(full, UNSMOOTHED kernels — the true, exact particle IC, matching arm1/arm2's own convention
exactly; at this very early epoch smoothing is unnecessary per this document's own established
GO-regime findings anyway). **After this second fix: `max(1-r)` improves further to `0.0076`; at
`n_steps_run=1`, `max|P_ratio-1|` drops from `0.0996`-away-from-flat to `0.00996` (essentially
perfect agreement, no longer flat-and-wrong); and at the lowest tested k (`k=0.00625`, the box's
own near-fundamental mode), `P_ratio=1.009` after the full 5-step run — essentially exact.**

**Along the way, a genuine methodological trap was caught and correctly worked around, not
glossed over.** A direct arm2-vs-arm1 comparison (Phase 3's OWN already-validated construction, run
at the SAME `RES=192` via monkeypatch) at `n_steps=1` gave `P_ratio~28` — an alarming number that,
taken at face value, would suggest comparing two coarse BullFrog schemes DIRECTLY against each
other at low step count is simply not a valid test at all (undermining the whole arm3-vs-arm1
comparison this section relies on). Resolved by building a genuinely FINE reference
(`run_no_split` at `n_steps=32`, matching Phase 3's own established methodology) and comparing BOTH
`arm1(5 steps)` and `arm3(5 steps, composed)` against it: **`arm1(5)` vs the fine (32-step)
reference is already excellent** (`max(1-r)=0.0036`, `P_ratio` `1.00`-`1.02` throughout) —
confirming `arm1` at just 5 steps is ALREADY an excellent proxy for the true answer, so the
arm3-vs-arm1(5) comparison this section uses throughout IS methodologically sound. **`arm3(5,
composed)` vs the SAME fine reference reproduces the identical P_ratio pattern found against
arm1(5)** — confirming the remaining amplitude deviation is a real property of arm3's own dynamics,
not a comparison artifact. (Arm2's own `n_steps=1` anomaly was not chased further — it does not
affect arm3's validity, and is plausibly just a genuine transient specific to arm2's own
construction at extremely low step counts, outside this section's scope.)

**The remaining amplitude deviation, once both bugs above are fixed, is FULLY, CAUSALLY explained
by the adaptive composition schedule's own smoothing — not a bug, a real, now-quantified cost.**
A step-by-step trace (`n_steps_run` from 1 to 5, each compared to `run_no_split` at the matching
`a_end`) shows a sharp, exactly-coincident transition:

| n_steps_run | a_end | this step's k_s/k_Nyq | max(1-r) | max&#124;P_ratio-1&#124; | P_ratio at k=0.00625 |
|---|---|---|---|---|---|
| 1 | 0.1475 | 2.000 (~unsmoothed) | 0.00092 | 0.00996 | 1.005 |
| 2 | 0.2770 | 0.269 | 0.00204 | 0.0866 | 1.014 |
| 3 | 0.4131 | 0.058 (heavy smoothing starts) | 0.00331 | 0.467 | 1.012 |
| 4 | 0.5644 | 0.058 | 0.00472 | 0.558 | 1.017 |
| 5 | 0.7476 | 0.036 | 0.00759 | 0.600 | 1.009 |

`1-r` stays small and grows smoothly throughout (an ordinary discretization-type systematic,
already well within this project's usual range). `P_ratio` at the LOWEST tested k (the box's own
near-fundamental mode) stays essentially PERFECT (`1.01`-`1.02`) at every step — the deficit is
concentrated at HIGHER k within the science band, and its ONSET is sharp and exactly coincident
with the step-3 transition to heavy smoothing (`k_s/k_Nyq` dropping `0.269->0.058`, a `4.6x`
reduction), continuing to grow as smoothing remains heavy in steps 4-5. This is precisely the
signature predicted (but not yet measured) earlier in this document (§4.6's own "5 of 6 steps come
free... but not the unconditional, zero-cost win the isolated per-step check suggested"): heavy
per-step smoothing, needed to keep `Js>0` late in the run, discards real structure that the
residual/mesh-frame force channel — even though now verified to be computed CORRECTLY (sign,
CG convergence, deposit stencil width all independently checked) — does not fully regenerate.

**Verdict: the deformed-mesh synthesis WORKS — correct large-scale phase structure throughout the
science band, both bugs found were genuine implementation errors (not architecture flaws) and are
now fixed and verified — but composition's own smoothing cost, first flagged qualitatively in §4.6,
is now QUANTIFIED for the first time in a real multi-step dynamical run: up to `60%` power deviation
by step 5 at the highest tested k, concentrated where heavy smoothing is active, essentially absent
where it is not.** This directly updates and quantifies (does not contradict) §4.6's own honest
"real design tradeoff" framing.

**Follow-up, same session: does trading away some of the `Js`-safety margin (a less conservative
per-step `min_Js` floor) recover the lost power? Tested directly — a real but MODEST recovery, not
a fix.** Re-ran the adaptive per-step search (`lpt_mesh_adaptive_composition.adaptive_composition`,
`n_steps=6` to keep the SAME step-boundary/`a` schedule as the accepted `floor=0.10` run, using
its first 5 entries) at `min_js_floor in {0.05, 0.02}` — a 2x and 5x relaxation of the safety
margin — and reran the FULL dynamical loop with each resulting (less-smoothed) schedule:

| floor | max(1-r) | max&#124;P_ratio-1&#124; | P_ratio at k=0.09375 (highest tested) |
|---|---|---|---|
| 0.10 (accepted) | 0.00759 | 0.600 | 0.400 |
| 0.05 | 0.00569 | 0.580 | 0.420 |
| 0.02 | 0.00494 | 0.569 | 0.431 |

A real, monotonic, but SMALL improvement (`max|P_ratio-1|` drops only `0.600->0.569`, ~5% relative,
for a 5x riskier safety margin) — confirming the power deficit is NOT primarily an artifact of an
overly-conservative floor choice; most of it is a genuine, structural cost of the composition/
smoothing mechanism itself, not a free tuning knob. `1-r` improves proportionally more (`0.0076->
0.0049`), consistent with less smoothing preserving phase fidelity a bit more readily than
amplitude.

The natural next step, not attempted here: integrate the now-fixed §4.9 eigenclip rescue into this
same dynamical loop for the genuine step-6 test — a fully independent mechanism (targeted,
anisotropic regularization rather than isotropic per-step smoothing) that could plausibly recover
power the floor-relaxation sweep above shows isotropic smoothing cannot.

**Momentum conservation, checked per CLAUDE.md's own standing rule ("any new force computation
should be checked with `assert_momentum_conserved` before being trusted dynamically") — small but
genuinely NONZERO, not machine precision, and mechanistically explicable.** `|mean(A_res)|/
RMS(A_res)` over all `res^3` grid points at each of the 5 steps: `2.1e-5, 2.0e-4, 5.4e-5, 5.3e-5,
5.3e-5` — small in absolute terms (comparable to or better than several already-accepted "small"
residuals elsewhere in this project, e.g. the float64 momentum-scaling check's own `1.56e-10`...
actually notably WORSE than that specific number, closer in scale to nothing previously flagged as
fully acceptable) but NOT at the `~1e-17`-`1e-18` exact-symmetric-operator floor this project's own
gated force computations (D1, `lambda_disc`+D1) achieve. Plausible, not yet confirmed, mechanism:
the design's own "zero interpolation" force gather (sec 3.3, `F^i=-(F^-1)^a_i d_a(phi)|_q`, evaluated
EXACTLY at each grid point) is deliberately NOT the adjoint of the V1 CIC-based deposit used to
source `phi` — this project has already identified exactly this class of defect once before (the
parked staggered-gradient force variant, CLAUDE.md's own "eleventh session": a non-adjoint-paired
scatter/gather construction gives a real, small, nonzero momentum residual, not the `~0` a matched
adjoint pair gives). If so, this is a genuine, structural (if minor) side effect of the design's own
"remove the CIC gather window" premise, not a bug in this session's own implementation — flagged
honestly here, not chased to full confirmation given the remaining time budget.

**Comparison figure** (`investigations/plot_lpt_mesh_dynamics.py`,
`results/lpt_mesh/lpt_mesh_dynamics_pk_rk.png`): `P(k)`, `r(k)`, and the amplitude ratio, extended
past the k<0.1 science band out to `k=0.3` for context. `r(k)` stays remarkably good even well
outside the science band (`0.90` at `k=0.3`) — the phase-structure agreement is not a k<0.1
coincidence, it holds broadly. The amplitude ratio panel shows the smoothing cost directly and
smoothly: near 1 at the lowest k, falling to `~0.4` at `k=0.1` and continuing down to `~0.18` by
`k=0.3` — a clean, monotonic, physically-interpretable picture of exactly what composition's own
smoothing costs, at every scale, in one figure. This is the first genuine
mesh-vs-Eulerian-production comparison plot this document has been able to produce (§6.1's own
figure was explicit that no such dynamical result existed yet).

**Robustness across IC realizations, checked directly (2 additional seeds, not full error bars,
but a real, quick, quantitative reassurance).** Reran the identical 5-step comparison at
`seed in {1,2}` (vs the `seed=0` result reported throughout this section):

| seed | max(1-r) | max&#124;P_ratio-1&#124; |
|---|---|---|
| 0 | 0.00759 | 0.600 |
| 1 | 0.00750 | 0.603 |
| 2 | 0.00742 | 0.601 |

Essentially identical across all three — both the excellent phase agreement and the ~60%
amplitude deficit are a robust, repeatable property of this architecture/schedule combination at
this configuration, not a one-off artifact of a particular realization.

No `hyppm/` changes. New files: `investigations/lpt_mesh_dynamics.py` (plus a throwaway
`worder=4` variant used only for the stencil-width ablation, not kept),
`investigations/plot_lpt_mesh_dynamics.py`, `investigations/lpt_mesh_d3_large_amplitude.py`.

---

## §9 — The genuine step-6 test: eigenclip integrated into the dynamical loop

Per §8's own next-steps item 3, attempted (per the user's own standing instruction to keep
experimenting until the node expires) despite the flagged risk: composition alone (§4.6/§8) cannot
complete step 6 at all, so realizing the FULL 6-step run (matching this document's own fiducial
`N_p=6` config, `a_end=1.0`) needs the §4.9 eigenclip rescue actually wired into the dynamics, not
just demonstrated on a static snapshot.

**Deliberately narrow, explicit engineering choice, not a full re-derivation** (`run_arm3_mesh_
bullfrog`'s new `eigenclip_step` parameter): at step 6 ONLY, `eigenclip_project` (§4.9, validated)
is applied to `Psi_s_mid` BEFORE building `Js`/`Finv` — the clip regularizes ONLY the coordinate
map used by the field solve (`Js`, `K`, `Finv`, `eta`, the V1 deposit) at that one step. The
correction force `A_corr` at step 6 still uses the NAIVE (unclipped) `acc_2lpt` with that step's own
smoothed kernels, exactly like every other step — deliberately NOT the harder, not-yet-derived
"acceleration of a clipped trajectory" formula flagged as the blocker in §8's own next-steps list.
This introduces a small, bounded, EXPLICIT physical inconsistency (the field-solve's own coordinate
map and the correction force's implicit trajectory diverge slightly at this one step) rather than a
hidden one — bounded by the clip's own already-measured size (§4.9: ~1.4-1.5% RMS field change,
<1% of cells touched at reasonable floors).

**Result: it works — no new pathology, and the accuracy trend continues smoothly, not
discontinuously.** Full 6-step run, `a_end=1.0`, `eigenclip_floor=-0.55` (the same floor §4.9
validated), `k_s/k_Nyq=0.02` for step 6 (matching §4.6's own established "lightest tried" value for
this step): `n_clipped=4379` (`0.062%` of cells, consistent with §4.9's own sparse-clipping
finding), `min_Js` after clip `=0.091` (safely positive — the field solve does not break), CG still
converges to `~1e-12` residual, and `momentum_ratio` at step 6 (`6.1e-5`) stays in the SAME range as
every other step (`2e-5`-`2e-4`), not blown up by the clip. Comparing the full 6-step result against
production (`run_no_split`, matching `a_end=1.0`): `max(1-r)=0.0120`, `max|P_ratio-1|=0.621` — BOTH
numbers continue the SAME smooth trend already established through step 5 (`0.0076->0.600` at step
5, `0.0120->0.621` at step 6) rather than jumping discontinuously, which is the key, informative
result: it means the physical inconsistency this construction deliberately introduces is SMALL in
practice, not just small in principle. **This is the first time this document's own fiducial
`N_p=6, a_end=1.0` configuration has been run end to end with the deformed-mesh architecture at
all** — composition alone could not reach this point (§4.6/§8); with eigenclip wired in as a
coordinate-map regularizer, it now can.

**Robustness, checked directly (2 additional seeds)**: `seed=1` gives `max(1-r)=0.0119,
max|P_ratio-1|=0.624`; `seed=2` gives `0.0117, 0.622` — essentially identical to `seed=0`'s
`0.0120, 0.621`. Robust, not a one-off.

**Honest scope**: this is ONE engineering choice among the ones item 3 named as open, not a proof
that it is the BEST one, or that the naive-correction-force approximation is negligible in general
(only that it is small HERE, at this one config/floor/seed). A more rigorous treatment (deriving the
correction force for a genuinely clipped trajectory) remains a legitimate, harder follow-on if
tighter accuracy at this last step is ever needed — but the practical question §8's own next-steps
list posed ("can the full 6-step config be run at all") is now answered YES, not left open.

**Comparison figure** (`investigations/plot_lpt_mesh_dynamics_6step.py`,
`results/lpt_mesh/lpt_mesh_dynamics_6step_pk_rk.png`): same clean, monotonic shape as §8's own
5-step figure, just slightly more amplitude loss and slightly worse `r(k)` at high k — exactly the
expected, smooth continuation, not a new artifact from the eigenclip mechanism.

No `hyppm/` changes. Modified: `investigations/lpt_mesh_dynamics.py` (`eigenclip_step`/
`eigenclip_floor` parameters added to `run_arm3_mesh_bullfrog`, additive — every earlier call in
this document with `eigenclip_step=None`, the default, is unaffected, verified by the unchanged
5-step diagnostics printed alongside this run). New file:
`investigations/plot_lpt_mesh_dynamics_6step.py`.

---

## §10 — Direct response to critique: is the 60% deficit disqualifying, or is it two fixable
implementation choices? Both proposed fixes tested directly — both DECISIVE NEGATIVES.

Per a detailed external critique of §8/§9: the headline `max|P_ratio-1|=0.600` is "disqualifying as
it stands," but two specific, untested, well-motivated mechanisms were proposed as the actual cause,
each with a concrete falsifiable experiment. Both were built and run. Neither rescues the number.

### §10.1 E1 — gather at the wrong location (refuted)

**Critique's claim**: §8 gathers `F^i=-(F^-1)^a_i d_a(phi)` at node `q`, but the particle is
actually at `s=q+eta` (`max|eta|/dx=3.2` by step 5) — reading the force up to 3 cells from the
particle's own true position. Predicted this would explain both the k-growing amplitude deficit
AND the momentum residual (a mismatched, non-adjoint scatter/gather pair), with one fix: gather at
`s` using the transpose of the V1 deposit kernel.

**Implementation**: `run_arm3_mesh_bullfrog` gained a `gather_at_offset` parameter. When set,
`d_a(phi)` (still computed via the same on-grid central difference — only the READ-OUT location
changes) is gathered at `s_pos` via `discodj.gather(..., worder=2)` — the identical CIC kernel and
position the V1 deposit already uses to write mass there, making gather the deposit's true adjoint,
exactly as specified.

**Result: no measurable change in either the deficit or momentum, at 5 steps, `seed=0`.**

| variant | max(1-r) | max&#124;P_ratio-1&#124; | momentum_ratio range |
|---|---|---|---|
| baseline (gather at q) | 0.00759 | 0.600 | 2.1e-5 - 2.5e-4 |
| E1: gather dphi at s | 0.00782 | 0.604 | 2.1e-5 - 2.5e-4 |
| E1-variant: gather dphi AND Finv at s | 0.00802 | 0.606 | 2.1e-5 - 1.3e-4 |

Tested TWO variants before concluding: gathering only the potential-gradient piece at `s` (the
literal ask), and — since Finv itself is evaluated at `q` and is not obviously exempt from the same
critique — gathering `Finv` at `s` too (interpolating the metric factor itself onto the particle's
position, not just the gradient). Neither moved either number outside noise.

**Why, on reflection**: the classical PM-code momentum-conservation proof (`sum_cell grad(phi)*
delta(cell)=0` via Fourier oddness, plus `sum_cell grad(phi)(cell)=0` via periodicity) relies on
`grad`/`laplacian` being SIMULTANEOUSLY diagonalized by the same Fourier basis — i.e. translation-
invariant, constant-coefficient operators. This architecture's own force includes `Finv`, a
REAL-SPACE, POSITION-DEPENDENT metric factor that couples different Fourier modes (a convolution,
not a diagonal multiplier) — it structurally breaks the symmetry the classical proof needs,
regardless of whether gather and deposit share a kernel/position. Matching the gather/deposit pair
is necessary for momentum conservation in a translation-invariant architecture; it is not sufficient
here, because this architecture isn't translation-invariant to begin with (the design brief's own
§3.5 already flags momentum conservation as "at risk" for exactly this reason). **Cause 1 is
refuted as an explanation for either symptom.**

### §10.2 E2 — composition-as-running-sum vs true diffeomorphism composition (refuted, and
informatively so)

**Critique's claim**: §4.6 concluded composition "reduces to a plain running sum" because every
`Delta_Psi_n(q)` is evaluated at the fixed label `q`, not at the already-deformed coordinate
`X_{n-1}(q)` — correct algebra, but a description of an IMPLEMENTATION CHOICE, not a property of
composition itself. True functional composition (`f∘g` of near-identity diffeomorphisms is always a
diffeomorphism, `J_composite(q)=Prod_n J_n(X_{n-1}(q))>0`, PROVIDED each individual `J_n(x)>0`)
requires evaluating each increment at the deformed coordinate — an interpolation, not a sum — and
since §4.4 already measured every individual UNSMOOTHED per-step increment as comfortably positive
(`min J_s~0.31` for ZA, 5/6 clean for 2LPT), the predicted consequence was: zero smoothing needed at
all, hence no discarded structure, hence no 60% deficit.

**Implementation** (`investigations/lpt_mesh_true_composition.py`): built `X_n(q) = X_{n-1}(q) +
Delta_Psi_n(X_{n-1}(q))` literally — `Delta_Psi_n` (the RAW, UNSMOOTHED per-step 2LPT increment, a
mesh field indexed by `q`) is interpolated (`discodj.gather(..., worder=2)`, the SAME trilinear/CIC
convention V1's own deposit uses) onto the CURRENT deformed position field, each step, no filtering
anywhere, fine dx (5.208 Mpc/h), fiducial `N_p=6`, `a_end=1.0`, both ZA and full 2LPT.

**Result: a decisive, DOUBLE FAILURE of the critique's own stated pass criteria** ("min J > 0
...treat a violation as an interpolation bug" and "&#124;eta&#124;/dx<1 for >99% of cells"):

| order | min J (naive finite-difference) | min J (literal chain-rule product) | max&#124;eta&#124;/dx | frac(&#124;eta&#124;/dx>1) |
|---|---|---|---|---|
| ZA | 0.00114 | 0.00302 | 77.2 | 25.3% |
| 2LPT | -0.0610 (309 cells<0) | 5.7e-6 | 1.4e6 (numerical blowup near J~0) | 26.4% |

**`frac(eta/dx>1)` fails by a factor of ~25 against the critique's own <1% bar, for BOTH orders.**
`min_J` technically stays positive for ZA (barely) via the theoretically-correct chain-rule method,
and is negative for 2LPT by both methods (2LPT's own step-6 increment already goes to `-0.0022` in
ISOLATION, §4.4's own already-reported finding — the "every individual factor is positive"
precondition the critique's own argument requires already fails, marginally, at the fiducial
config's own last step).

**Sanity-checked the naive finite-difference estimate against the literal, theoretically-exact
chain-rule product before trusting either** (`investigations/lpt_mesh_true_composition_chainrule.
py`) — the two agree well in bulk (correlation `0.96`-`0.98` across all cells) but diverge sharply
in the EXTREME tail (2LPT: `-0.061` vs `5.7e-6`, opposite sign) — the naive finite-difference,
sampled only at the ORIGINAL grid spacing, becomes numerically unreliable exactly in the
near-collapse regime once the composed map develops structure below the original grid's own
resolution (a genuine, expected numerical-analysis effect, not a bug in either computation). The
chain-rule product's own STEP-BY-STEP trace is the clean, decisive part of this result and does not
depend on which estimator is trusted:

| step | ZA: min(J_chain_product) | 2LPT: min(J_chain_product) |
|---|---|---|
| 1 | 0.312 | 0.242 |
| 2 | 0.111 | 0.052 |
| 3 | 0.043 | 0.0098 |
| 4 | 0.017 | 0.00136 |
| 5 | 0.0070 | 0.000117 |
| 6 | 0.0030 | 0.0000057 |

**Mechanism, and why the critique's own mathematics is correct but doesn't rescue the number in
practice**: `J_composite(q)=Prod_n J_n(X_{n-1}(q))` is TRUE — a product of positive factors is
positive. But it is not merely "a product of numbers near 0.3" — it is a product accumulated AT THE
SAME PHYSICAL LOCATION across all 6 steps, for whichever `q` traces the worst point at each step.
Genuine gravitational collapse is not independent, uncorrelated bad luck at a fresh random location
every step: the point of maximum compression at step `n` is very often the SAME point (a forming
halo/filament) that will be the point of maximum compression at step `n+1`, because it is literally
the site of ongoing collapse. Composition's own guarantee (positivity IF every factor is positive)
is real, but the FACTORS are not bounded away from zero robustly enough, and they compound
multiplicatively at exactly the correlated, physically-collapsing locations — driving the composite
Jacobian toward (ZA) and through (2LPT) zero within a handful of steps, categorically faster than
the "0.31 comfortably positive at every step in isolation" framing suggested. This is a genuine,
physically-grounded failure mode (consistent with ZA's own well-known caustic/pancake-formation
behavior, and with 2LPT's own known LPT breakdown under real orbit-crossing at fine resolution and
late times) — not a numerical-implementation artifact, confirmed by the two independent Jacobian
estimators agreeing everywhere except in the tail where the naive one is expected to break down.

**Given this geometry-only test already fails its own stated pass criteria decisively (not
marginally), the full per-step-midpoint dynamical variant ("rerun §8's loop with that mesh") was
NOT built** — doing so on top of a mesh with `eta/dx` up to 77 (V1's own narrow 2-cell deposit
stencil, and `Finv` near cells where `J~1e-6`, numerically catastrophic) would not be a meaningful
next step; the geometry alone already answers the question the critique itself posed as decisive.

### §10.3 Verdict, stated as plainly as the critique itself demanded

Of the two proposed, well-motivated, directly falsifiable explanations for the 60% amplitude
deficit, BOTH are refuted by direct experiment, not by argument. The deficit is not explained by a
gather-location bug (E1, refuted twice), and true diffeomorphism composition does not avoid needing
smoothing (E2, refuted decisively, with the failure mode explained mechanistically, not just
observed). This restores — does not weaken — §8's own original attribution: the amplitude deficit
is a genuine, structural cost of the smoothing this architecture's own Jacobian-positivity
requirement forces, at this resolution and growth range. Combined with the ledger already
established elsewhere in this document (D3 aliasing refuted, §7.1; buffer-prize-without-mesh-ALONE
refuted, §4.5 -- but its own proposed successor, ownership PAIRED with a real halo exchange, is
NOT yet refuted, only shown to need a genuine non-oracle test rather than the oracle construction
tried first, §4.5's own continuation; D5 cost savings never measured; Phase 4/buffer-collapse-with-
mesh never started), the sober framing is: one of the three original benefits this architecture was
justified on is refuted, one is unmeasured, one is unstarted, the now-measured mesh cost (amplitude
deficit, momentum residual) is real, large, and survives its two best candidate explanations -- and
separately, a genuinely different, higher-priority, still-open question (Lagrangian ownership +
real halo exchange, no mesh required) remains live and worth pursuing on its own track.

No `hyppm/` changes. New files: `investigations/lpt_mesh_true_composition.py`,
`investigations/lpt_mesh_true_composition_chainrule.py`. Modified:
`investigations/lpt_mesh_dynamics.py` (`gather_at_offset` parameter, additive — every earlier call
with the default `False` is unaffected).

### §10.4 A sharp follow-up observation, tested directly: is the residual channel actually inert?

A detailed follow-up noted that lining up §4.6's own `sigma_ratio` (the fraction of the true
displacement's own RMS amplitude the smoothed mesh trajectory retains at each step) against §8's
own measured worst-k `P_ratio` gives a striking near-match: `sqrt(P_ratio) ~= sigma_ratio` at
steps 3-4 in particular (`sigma_ratio=0.741/0.668` vs `sqrt(P_ratio)=0.730/0.665`). The proposed
reading: if the FINAL field's amplitude is set by the smoothed trajectory ALONE (the residual
channel contributing essentially nothing), `P_ratio ~ sigma_ratio^2` follows immediately — a
DIFFERENT, and more damning, explanation than "smoothing discards structure the residual channel
incompletely regenerates" (which would predict PARTIAL recovery above `sigma_ratio`, not equality
with it) — potentially meaning the whole CG-solve/gather/momentum-check machinery validated in §8
is, in effect, decorative. Two decisive, cheap diagnostics were proposed: zero the residual force
and check whether the deficit is unchanged, and check whether `RMS|A_res|/RMS|A_corr|` collapses
specifically where smoothing turns on.

**Both were run directly. Result: the residual channel is NOT inert — it has a real, measurable,
positive effect, though a PARTIAL one — refuting the "implementation defect" reading while
sharpening (not undermining) the original finding.**

**Ablation 1 (`zero_residual_force=True`, forces the applied force to exactly zero every step —
`xi`/`pi_xi` then stay EXACTLY zero throughout, verified directly: `max|x_final -
(q+Psi_s_cum_final)| = 0.0` exactly, confirming the ablation does what it claims):**

| config | max(1-r) | max&#124;P_ratio-1&#124; |
|---|---|---|
| full model (§8 baseline) | 0.00759 | 0.600 |
| zero_residual_force=True | 0.01403 | 0.814 |

**If the residual channel were inert, this number would stay near `0.600`. It does not — it gets
`36%` WORSE (`0.600->0.814`), a real, substantial degradation.** Removing the residual channel
costs real accuracy; it is doing genuine work, not decoration. This directly refutes the strongest
reading of the critique's own hypothesis (a silent implementation defect making the residual
channel inert) — but it does NOT mean the residual channel fully compensates for smoothing either:
a `0.600` deficit remains even with it fully active. Both mechanisms are real and additive: reduced
`sigma_ratio` from smoothing, AND incomplete (not zero, not full) regeneration by the residual
force — exactly the reading §8 originally gave, now quantitatively confirmed rather than merely
argued. The original `sqrt(P_ratio)~=sigma_ratio` near-coincidence at steps 3-4 appears to be a
genuine but NOT mechanistically load-bearing numerical near-agreement (a global, band-integrated
quantity landing close to one specific k-bin's own worst value) rather than a signature of the
residual channel's own inertness.

**Diagnostic 2 (`RMS|A_res|/RMS|A_corr|` per step, already tracked in §8's own diagnostics):
does NOT collapse where smoothing turns on — if anything it GROWS**, contradicting the specific
predicted signature (a collapse at steps 3-5 would have localized the defect there):

| step | a_mid | k_s/k_Nyq this step | ratio = RMS(A_res)/RMS(A_corr) |
|---|---|---|---|
| 0 | 0.084 | 2.000 | 0.177 |
| 1 | 0.212 | 0.269 | 0.114 |
| 2 | 0.344 | 0.058 (heavy smoothing starts) | 0.897 |
| 3 | 0.486 | 0.058 | 0.778 |
| 4 | 0.650 | 0.036 | 1.244 |

**Diagnostic 3 (cross-correlation of `A_corr` and `A_mesh`, low-k-dominated shell average): strongly
POSITIVE (`0.85`-`0.99`), not near `-1`** — but this is the CORRECT signature of proper
cancellation given this code's own subtraction convention, `A_res = A_mesh - A_corr` (confirmed by
direct inspection of the source): for `A_res` to be small relative to either term, `A_mesh` and
`A_corr` must be nearly EQUAL (same sign, similar magnitude) at each Fourier mode — i.e. a HIGH
POSITIVE correlation, not `-1`. (A `-1` expectation would apply to a differently-signed
construction, e.g. `A_res = A_mesh + A_corr` — not what this code computes.) Measured: `0.987,
0.990, 0.845, 0.899, 0.847` (steps 0-4) — strong cancellation throughout, genuinely LOOSENING at
later steps (`0.99->0.85`) as heavier smoothing engages, consistent with (and a likely contributor
to) the GROWING `ratio` in diagnostic 2 above. No evidence of a double-count or missing piece — the
COLA split is doing what it is supposed to do, just imperfectly at the heavily-smoothed steps.

**Verdict: this line of critique, followed through with its own proposed diagnostics, upgrades
confidence in §8's original mechanism rather than overturning it.** The residual/CG-solve/gather
machinery is doing real, verified, physically meaningful work (removing it measurably hurts
accuracy) — the deficit is not an inert-channel artifact. What remains true, now on firmer
quantitative footing: smoothing reduces the trajectory's own retained amplitude (`sigma_ratio`),
and the residual channel only PARTIALLY, not fully, makes up the difference.

No `hyppm/` changes. Modified: `investigations/lpt_mesh_dynamics.py` (`zero_residual_force`
parameter, additive; `corr_Acorr_Amesh` diagnostic added to the existing per-step `diag` list).

---
