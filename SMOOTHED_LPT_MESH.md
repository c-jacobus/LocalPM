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
