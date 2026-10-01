# GRAVITY_SPLIT_SOLVER.md — Two-level split gravity for production field-level solves

**Status:** design, pre-registered. Freeze §6 (predictions) at a tagged commit before any arm is run.
Results go to `GRAVITY_SPLIT_RESULTS.md`. Any retraction is logged with its failure mechanism.

**Depends on (reuse, do not reimplement):**
- `FFT_FREE_IC_LPT.md` — L0 coarse grid (`dx_lo`), shared `sigma_m` grid, separable Gaussian-sum
  and derivative-of-Gaussian (DoG) kernels, discrete-symbol fitting harness, Lebedev isotropy test.
- Horowitz (2026), arXiv:2607.10983 — JAX geometric multigrid, jaxdecomp pencil sharding, V-cycle
  staged as one compiled executable. Same solver instance as the IC L0 level (screened coefficient
  `kappa = 0` here).
- Existing Quijote comparison harness (512^3, 1 Gpc/h, matched phases). Arms differ **only** in the
  force solver.
- Wiener-filter survey-geometry pipeline (GridSpec footprint, randoms-derived mask) — G7 only.

---

## 0. The decision this spec makes

Whether to replace the damped-wave relaxation (**W**) as the production gravity solver with a
two-level split:

```
phi = phi_L + phi_S
phi_L : global, on the IC L0 grid (dx_lo), geometric multigrid    — long range
phi_S : per chunk, on the fine grid (dx_hi), no global coupling   — short range
```

**Accepted cost:** one global coarse sync per force evaluation, forward and adjoint.

**Scope of the IC precedent.** The IC design justifies the L0 *grid and solver*. It does not
justify the *frequency*. ICs need one global solve. Gravity needs `2 * N_steps` per gradient. That
frequency is priced in G6. It is not assumed free.

**Why consider it.** W buys causal locality at the price of `O(N)` passes per solve, a 4.1x chunk
volume buffer, and a `(phi, phi_prev)` warm-start carry that may make forces history-dependent
(audited in G0). The split's candidate production arm (**S-G**) has three properties W lacks:

- **no iterative fine-grid solve at all;**
- forces that are a **pure function of current positions;**
- a buffer set by the split scale rather than a causal horizon.

---

## 1. Hard constraints

| id | constraint |
|---|---|
| C1 | No FFT anywhere in the production path. FFTs appear only in diagnostic REF arms. |
| C2 | Aperiodic domains with isolated boundary conditions. |
| C3 | At each step, the force is a deterministic pure function of particle positions. There is no solver state across steps, and every reduction is deterministic. This is required for bit-reversibility. |
| C4 | Reverse-mode gradients use O(1) memory in solver iterations: no tape through iterations. |
| C5 | No parameter is tuned on simulated P(k). `alpha` is chosen by the analytic error budget (G2). `eps_soft` stays at its current production value and is not retuned. |
| C6 | Deposit, gather, integrator (BullFrog), step count, ICs and phases are identical across arms. |

---

## 2. Architecture

### 2.1 Split

```
G_sigma(k) = exp(-k^2 sigma^2 / 2),    sigma = alpha * dx_lo
target total potential response:  T(k) = exp(-k^2 eps^2 / 2) / k^2     (Gaussian-softened Newton)
```

`dx_lo` is inherited from `FFT_FREE_IC_LPT.md`: default 7.0 Mpc/h at `k_s = 0.15`, giving 860^3
over 6 Gpc/h. If IC G1 changes `k_s`, this spec follows it. **`alpha` is the only split knob.**

At the default `alpha = 1.8`: `sigma = 12.6 Mpc/h` and `k_split ~ 1/sigma ~ 0.08 h/Mpc`.

### 2.2 Long-range chain (per force evaluation)

1. Deposit **core-owned** particles onto the chunk's fine grid, using the production deposit
   (the same deposit the short range uses). Buffer particles are excluded to prevent double
   counting.
2. Apply the separable `G_sigma` on the fine grid (3 x 1D passes, support `4 sigma`).
3. Restrict to the chunk's L0 patch with `R = P^T` (scaled).
4. Perform a **deterministic** sharded sum of patches into the global L0 field (see §2.8).
5. Solve on L0 with multigrid:
   - `n_V` symmetric V-cycles of the Horowitz 7-point solver, from a **zero initial guess**;
   - followed by `n_DC = 2` defect-correction sweeps to the 4th-order wide stencil
     `(-1, 16, -30, 16, -1)/12` per axis.
6. Fetch the chunk's L0 potential patch plus the transfer-stencil halo.
7. Prolong to the fine grid with `P` = tensor-product 6-point Lagrange (quintic) interpolation.
8. Take `-grad phi_L` on the fine grid with 4th-order central differences, add it to the
   short-range force field, and do **one** gather.

Choices and reasons:
- **Why the gradient is taken on the fine grid, not L0.** The FD truncation error scales as
  `(k dx)^4`. At the transition scale `dx_hi/dx_lo = 1/3.5`, so the fine-grid gradient is ~150x
  more accurate than a coarse-grid one.
- **Why the start is cold.** A zero initial guess keeps C3 (no cross-step state). Cold multigrid
  is cheap on L0.
- **Adjoint.** Implement as `custom_vjp`. Every stage is either symmetric (`G_sigma`, symmetric
  V-cycle, defect correction on a translation-invariant stencil) or has an explicit transpose
  (`R = P^T`, `grad^T = -div`). The backward pass is therefore the same chain in reverse order,
  with the same fixed cycle counts and no tape. The dot-product test (G1, G5) is the proof
  obligation.

### 2.3 Short-range, arm S-G: Gaussian-sum, no solve

```
K_S(k) = exp(-k^2 eps^2 / 2) / k^2  -  <R_L(k)> / k^2
       ~ sum_m c_m exp(-k^2 sigma_m^2 / 2)                on the shared sigma_m grid
F_S,i  = - sum_m c_m (d_i G_{sigma_m}) * rho             DoG kernels, support 4 sigma_m
```

**The compensation.** `<R_L(k)>` is the offset- and direction-averaged discrete response of the
§2.2 chain, computed from plane-wave probes in G2. The short range thereby absorbs the chain's
**coherent** error; only the incoherent part (offset- and direction-dependent) is left. §2.5
explains why that distinction is load-bearing.

**Uncompensated ablation (S-G0).** Set `<R_L> -> G_sigma`. Then

```
K_S = integral_{eps^2/2}^{sigma^2/2} exp(-t k^2) dt
```

which is completely monotone, so it has an exact positive Gaussian-mixture representation. Fit it
with NNLS. The cancellation ratio `kappa_c = sum|c_m| / sum c_m` has known limit 1.
- `K_S(0) = (sigma^2 - eps^2)/2 != 0`, so `kappa_c` is well-posed. This avoids the degeneracy that
  retired `C_fit` in the IC work.
- The compensated fit may need negative coefficients near the transition. `kappa_c` measures that
  cancellation.

**Fitting.** Extend the IC `sigma_m` grid upward to cover `sigma`. The IC coefficient sets carry
zero weight on the new terms. Fit the **discrete symbol** of the sampled or cell-averaged kernels
over the fine Brillouin zone, using the IC harness unchanged.

**Softening.** `eps` equals the production `eps_soft`. The fine-grid floor for undersampled
Gaussians (`eps < dx_hi`) is handled exactly as in the IC doc. This gives exact Gaussian softening
with no extra parameter.

**Roofline** (575^3 chunk, `alpha = 1.8`, ~8–12 terms, ~8 1D passes per term, A100):
- bandwidth-bound at ~0.05–0.1 s per force evaluation;
- compute ~0.03 s.

The measured number is what counts. Report both, given the 450x `s3` gap seen elsewhere.

### 2.4 Short-range, arm S-W: wave, restricted to short range

Solve `lap_h phi_S = 4 pi G (1 - G_sigma) rho` on core plus buffer:
- zero Dirichlet boundary values, cold start;
- fixed pass count chosen in G1;
- the same fine Laplacian and gradient as W.

**Purpose.** S-W is the controlled ablation. Its small-scale force is identical to W, so W versus
S-W isolates the effect of the coarse base and the smaller buffer.
- Expected passes scale with `sigma/dx_hi`, not `N`. The source has negligible power below `1/sigma`.
- S-W is not compensated, because its short response is not a Gaussian sum.

### 2.5 Why coherent response errors matter: growth amplification

A coherent fractional force error `epsilon` at scale `k` perturbs the growing mode.

```
EdS:  D ∝ a^(1 + 0.6 epsilon)   =>   dP/P ≈ 1.2 epsilon ln(a / a_i)
```

For `a_i ~ 0.02`, this gives `dP/P ~ 4.7 epsilon`.
- A **0.1% coherent** error at `k ~ 1/sigma ~ 0.08 h/Mpc`, in the core of the inference band,
  therefore produces **~0.5% in P**.
- Incoherent errors largely average out of P(k).
- The agent computes the exact amplification with the code's ΛCDM growth ODE and the harness
  `a_i`, and reports it.

**Corollary for W.** A coherent low-k response error of ~−0.3% in W would by itself predict the
~1.3% growth deficit. G0 measures `<R_W(k)>`, and P8 tests that attribution.

### 2.6 Leading-order error budget for the long chain (pre-registered, verified in G2)

Define `x = k dx_lo`. Each entry is the peak over `k` of (component error) × `G_sigma`, relative to
the total potential. The figures are pointwise worst-case over sub-cell offset.

| component | peak formula | alpha = 1.0 | 1.4 | 1.8 |
|---|---|---|---|---|
| 7-point coarse Laplacian | `0.0613 / alpha^2` | 6.1% | 3.1% | 1.9% |
| 4th-order coarse (via DC) | `0.0241 / alpha^4` | 2.4% | 0.63% | 0.23% |
| quintic transfer (each of P, R) | `0.0525 / alpha^6` | 5.3% | 0.70% | 0.15% |
| `G_sigma` aliasing at coarse Nyquist | `exp(-(pi alpha)^2 / 2)` | 0.72% | 6e-5 | 1e-7 |
| buffer `4 sigma + 25` Mpc/h (sCOLA displacement) | — | 53 | 64 | 75 Mpc/h |
| chunk volume factor (1 Gpc/h core) | — | 1.35 | 1.44 | 1.52 |

**Default: `alpha = 1.8`, 4th-order coarse operator, quintic transfers.** The predicted worst-case
total is ~0.53%, mostly incoherent. The coherent part is compensated in S-G.

Going from `alpha = 1.4` to 1.8 costs 6% in chunk volume and ~30% in short-range taps, and cuts the
error 3–5x. W's buffer, for comparison, is 4.1x.

### 2.7 Chunk topology

- **Chunks keep redundant overlapping buffers.** There is no per-step particle exchange.
- **Buffer particles** get the long-range force from L0 and the short-range force from in-chunk
  neighbours.
- **Edge error.** Short-range errors at the outer edge penetrate inward over time. The buffer is
  `4 sigma + 25 Mpc/h`, and G6 sweeps it.
- **Out-of-survey mass (production, G7).**
  - Default (option A): coarse particles at L0 spacing, generated from the L0 IC field, in L0
    Lagrangian cells not owned by any fine chunk core. They are evolved by the long-range force
    only, with the same integrator. An ownership mask on L0 Lagrangian cells prevents double
    counting.
  - Ablation (option B): the 2LPT-evolved L0 field as the source, with no particles.

### 2.8 Determinism (C3)

The L0 sharded sum must use a fixed-order reduction tree, or fixed-point integer accumulation.
Either way it must match whatever mechanism the fine deposit already uses for bit-reversibility.
Floating-point atomics or unordered all-reduce in the coarse sum break C3 silently.

---

## 3. Arms

| arm | long range | short range | history-free | production candidate |
|---|---|---|---|---|
| **W** | — (full wave, current) | damped wave, warm start | audit (G0) | baseline |
| **S-W** | L0 MG, §2.2 | wave, short only, cold | yes | fallback |
| **S-G** | L0 MG, §2.2 | Gaussian-sum, compensated | yes | **primary** |
| S-G0 | L0 MG, §2.2 | Gaussian-sum, uncompensated | yes | ablation |
| REF-iso | fine Hockney-Eastwood isolated FFT, exact `T(k)`, same deposit and gather | — | yes | diagnostic only |

REF-iso isolates solver error from deposit and gather error. Its forward-model run defines the
mesh-plus-steps floor at this resolution.

---

## 4. Metrics

Metrics marked **[K]** have an analytically known limit.

| metric | definition | limit |
|---|---|---|
| **[K]** response `R(k)` | plane-wave probes, `rho = cos(k·x + phi_0)` on the grid (no particles), `|k|` bins × Lebedev directions × sub-cell offsets | `T(k)` |
| **[K]** coherent / incoherent error | mean / RMS over directions and offsets of `R/T − 1`, per `|k|` bin | 0 |
| **[K]** `kappa_c` | `sum|c_m| / sum c_m` | 1 (positive fit) |
| **[K]** dot-product test | `(<u, A v> − <A^T u, v>) / (|u||A v|)` per linear stage and for the full chain | 0 (fp32 roundoff) |
| **[K]** momentum | `|sum F| / sum |F|` | 0 short range; bounded by transfer non-invariance for long range |
| **[K]** 1LPT exactness | low-k growth versus linear `D(a)` | exact |
| **[K]** bit-reversal | forward then reverse integration, compared with the ICs | 0 (current W criterion) |
| **[K]** chunking error | `1 − r` between chunked and single-domain runs of the **same** arm, core only | 0 |
| cost | forward and adjoint wall time per force evaluation, per component, versus roofline | — |
| accuracy | `1 − r(k)` (primary) and `P_ratio` versus Quijote, bands `≤0.1, 0.1–0.3, 0.3–0.5, 0.5–1.0` | — |
| gradient | cosine similarity and relative error versus the REF-iso gradient, per k band | 1 / 0 |
| inference | MAP wall time to target `1 − r(k)`, final `1 − r`, `eta(k) = r / r_W` | — |

---

## 5. Gates

Run gates in order. Stop and report at each failure. Never tune past a failure.

**G0 — W baseline audit.** No changes to W. Report:
- config and passes per step at production;
- the relaxation output versus the converged operator at the same positions (the unmeasured
  leg from the solver review);
- `<R_W(k)>` from cold start and from the steady-state warm start;
- forward and adjoint `c_solve` at the production chunk size;
- the measured buffer factor.

Also answer this question, and **report it, do not fix it:** does `(phi, phi_prev)` cross step
boundaries, and how does the reverse pass reconstruct it?

**G1 — L0 multigrid integration.**
- Instantiate Horowitz MG on the IC L0 grid with isolated boundary conditions, and add defect
  correction.
- Measure the convergence factor per V-cycle.
- Choose `n_V` and `n_DC` by the known-limit criterion: algebraic error `≤ 0.1 ×` the
  discretization error at `k = 1/sigma` (from §2.6).
- Run the dot-product test on the full forward-and-adjoint chain.
- Time the solver single-GPU and sharded, including the compiled kernel-launch count.
- Choose the S-W pass count by the equivalent criterion on its short-range residual.

**G2 — Chain response and kernel fit (probes, no particles).**
- Compute `<R_L(k)>` and its incoherent spread for `alpha ∈ {1.0, 1.4, 1.8}` × {7-pt, 4th-order}
  × {trilinear, quintic}. Compare against §2.6.
- Fit S-G and S-G0 kernels. Report fit residual and `kappa_c`.
- Report the total coherent and incoherent response error versus `T(k)` for all arms, including
  W from G0.
- **Selection rule for `alpha`:** the smallest `alpha` with S-G coherent error `≤ 1e-4` and
  incoherent error `≤ 0.5%` in every bin. Selection is **never** made from P(k).

**G3 — Particle-level force.**
- Configurations: Poisson random, Quijote z=1 positions, Quijote z=0 positions.
- Measure every arm against REF-iso: force error versus pair separation (two-particle tests)
  and versus k.
- Also measure momentum and self-force.

**G4 — Forward model versus Quijote.** Use the harness unchanged for all arms, including a
REF-iso forward run. Report:
- the band table;
- low-k growth versus linear `D(a)`;
- the change in the ~1.3% amplitude deficit per arm.

**G5 — Gradients.**
- Dot-product tests for every stage.
- Directional finite-difference checks in fp64 at reduced resolution.
- Gradient cosine and relative error per band versus REF-iso.
- Bit-reversal round trip.
- Momentum.

**G6 — Production cost and chunking.**
- Chunks: 1 Gpc/h core at `dx_hi = 2` (~575^3 with buffer) on Perlmutter A100.
- Per-step forward and adjoint breakdown: deposit, `G_sigma`, restrict, sync, MG, prolong, short
  range, gather, integrator. Each against its roofline.
- Chunking error: tile a 2 Gpc/h self-consistency volume with 2^3 chunks, and compare against a
  single-domain run of the same arm.
- Buffer sweep `b ∈ {0.5, 0.75, 1.0, 1.25} ×` default. W runs at its own buffer.
- Sync share of step time at 8, 64, and 256 GPUs.

**G7 — DESI geometry.**
- Footprint from the Wiener pipeline, 6 Gpc/h bounding box, ~8% occupancy.
- Fine chunks tile footprint plus buffer; out-of-survey mass per §2.7 option A, with B as ablation.
- Report cost per gradient (all steps, forward and adjoint), memory per GPU, and GPU count.
- Zoom-boundary artefact: in-core `1 − r` versus a run with one extra ring of fine chunks.

**G8 — Inference-level.**
- MAP on a matched-phase Quijote mock.
- Hold the bias model fixed at current production.
- Use the same optimizer and the same schedule, with the Doeser multiscale schedule if it has
  landed and plain otherwise.
- Use a sub-footprint if full DESI is intractable at this stage.
- Report wall time to W's converged `1 − r(k)`, final `1 − r` per band, and `eta(k)`.

**G9 — Decision and write-up** (§9).

---

## 6. Pre-registered predictions

Freeze before running. Each has a kill condition.

| id | gate | prediction | kill condition / meaning |
|---|---|---|---|
| P1 | G1 | Convergence factor `≤ 0.1` per V-cycle; `n_V ≤ 4` cold with `n_DC = 2` meets the criterion; dot-product `≤ 1e-6` (fp32). | Dot-product fails → `R ≠ P^T` or boundary asymmetry. **Stop.** |
| P2 | G2 | Measured worst-case chain errors are within 2x of §2.6 for every combination. | >2x anywhere → the leading-order analysis is wrong. Retract the table with its mechanism before proceeding. |
| P3 | G2 | S-G0: all `c_m ≥ 0`, `kappa_c = 1`. S-G: `kappa_c ≤ 2`. Fit residual `≤ 1e-4` (or the IC harness's achieved accuracy, if worse). | `kappa_c > 5` → compensation is ill-conditioned. Fall back to S-G0 and a larger `alpha`. |
| P4 | G2 | The selection rule picks `alpha = 1.8`. `alpha = 1.0` fails the incoherent bound under either stencil. | — |
| P5 | G1/G6 | S-G `c_solve ≤ W/10` per force evaluation (roofline 0.05–0.1 s). | `≥ W/3` → coarse overhead or kernel launches dominate. The wave's GPU fit is the real asset. |
| P6 | G6 | Buffer factor 1.52 (S) versus 4.1 (W). S-G chunking error `1 − r ≤ 1e-3` at `k ≤ 0.5` at default `b`. The error decreases monotonically in `b` and saturates by 1.0x. | Not saturated at 1.25x → edge-error penetration exceeds the sCOLA estimate. |
| P7 | G6 | Sync `≤ 10%` of step wall time at 64 GPUs. | `> 25%` → per-step global coupling is not viable at this frequency. |
| P8 | G4 | W vs S-W `P_ratio` differs `≤ 0.5%` at `k ≤ 0.3`, **unless** G0 shows a coherent `<R_W>` error. In that case the difference matches the §2.5 prediction from `<R_W>` to within 30%. **Prior: H0**, i.e. G0 shows coherent error `< 0.1%` at `k < 0.1` and the growth deficit is not solver-caused. | Tests the attribution of the 1.3% deficit in either direction. |
| P9 | G3/G4 | S-G versus the REF-iso forward run: `P_ratio` within 0.5% at every `k ≤ 1`. S-G is closer to REF-iso than W in the `[0.5, 1]` band. S-G versus S-W at `k ≤ 0.1`: within 0.3%. | S-G deviates from REF-iso by >0.5% → the fit or softening floor is wrong. |
| P10 | G5 | S-G bit-reversal passes W's existing criterion. Gradient cosine versus REF-iso `≥ 0.999` in every band up to `k_Nyq/2`. Short-range momentum at roundoff. Total `|sum F| / sum |F| ≤ 1e-3`. | Momentum `> 1e-3` → transfer transpose bug. |
| P11 | G7 | DESI per-gradient cost S-G `≤ W/10` (P5 × buffer 2.7, less a coarse overhead of ~10–20% of in-survey fine work). | `< 3x` → the split is not worth the per-step coupling. |
| P12 | G8 | S-G reaches W's converged `1 − r(k)` in `≤ 1/5` of W's wall time. Final `1 − r` is equal within ±5% relative per band. **Secondary, low confidence:** fewer iterations for `k < 0.05` modes, via global coarse coupling. | Final `1 − r` worse by >5% in any band → accuracy loss propagates to inference. **Blocks promotion.** |

---

## 7. Hazards

| hazard | mechanism | mitigation / detection |
|---|---|---|
| Coherent transition error amplified in growth | §2.5: ~4.7x from force error to P error | Compensated `K_S`; G2 coherent metric; G4 growth test |
| Undersampled narrow Gaussians | `eps_soft < dx_hi` | Discrete-symbol fit and IC-doc floor; Lebedev isotropy test at high k |
| Isolated boundary conditions on L0 bias tides near survey edge | truncated domain | L0 padding per Horowitz; REF-iso comparison near the edge in G7 |
| Zoom boundary (fine/coarse mass handoff) | spurious force at the ownership edge | Handoff sits in the buffer; G7 extra-ring test |
| Per-step global sync | loses whole-trajectory chunk independence (scheduling, fault isolation) | P7; if it fails, consider multiple-time-stepping of `phi_L` (out of scope here) |
| Nondeterministic coarse reduction | fp atomics or unordered all-reduce | §2.8; bit-reversal test in G5 catches it |
| Double counting | buffer particles deposited to L0 | Core-ownership mask; total-mass check on L0 each step |
| JAX kernel-launch overhead on coarse MG levels | many small kernels | Horowitz single-executable staging; launch count reported in G1 |
| Chunked-inference assumptions | long-range coupling across chunks | Prior stays exactly separable (single fine latent). If chunks are separate programs, the adjoint must mirror the forward sync explicitly |
| Moving-mesh compatibility | Gaussian sums assume constant coefficients on an Eulerian grid | Out of scope. If the variable-coefficient Lagrangian mesh is adopted, S-G must be revisited; S-W remains compatible |

---

## 8. Build order and deliverables

Build in this order:

1. G0 audit (no new code beyond probes)
2. `hyppm/gravity/split/probes.py`
3. `long_range.py` (G1)
4. `short_range_gsum.py` and kernel fits (G2)
5. `short_range_wave.py` (S-W)
6. G3–G5 harness wiring
7. `chunk_sync.py` with deterministic reduction (G6)
8. G7 geometry integration
9. G8 MAP comparison

Deliverables:
- the modules above;
- `investigations/gravity_split_*.py`, one per gate;
- `GRAVITY_SPLIT_RESULTS.md`, containing:
  - the headline table below, filled in;
  - per-gate pass/fail against §6;
  - the retraction log.

| | W | S-W | S-G | S-G0 | REF-iso |
|---|---|---|---|---|---|
| `c_solve` forward / adjoint (s, per force eval, production chunk) | | | | | — |
| buffer factor | | | | | — |
| DESI cost per gradient (GPU-h) | | | | | — |
| coherent / incoherent response error at `k_split` | | | | | 0 / 0 |
| `1 − r`, four bands | | | | | |
| `P_ratio`, four bands | | | | | |
| low-k growth versus `D(a)` | | | | | |
| gradient cosine versus REF-iso | | | | | 1 |
| bit-reversal / momentum | | | | | |
| MAP wall time to target, final `1 − r` | | | | — | — |

---

## 9. Decision rule (G9)

**Promote S-G** if all of the following hold:
- G2 and G3 pass;
- G4 shows non-inferiority to W in every band (P9 holds);
- G5 passes (P10);
- G7 shows `≥ 3x` per-gradient cost reduction;
- G8 shows no final `1 − r` degradation.

**Promote S-W** if S-G fails on accuracy but S-W passes the same criteria.

**Keep W** if both fail. Record the measured justification, and G0's history-dependence finding,
in `GRAVITY_SPLIT_RESULTS.md`.

**Non-goals:**
- fine-grid global multigrid;
- any FFT in production;
- tuning `alpha` or `eps` against simulated P(k);
- moving-mesh variants.
