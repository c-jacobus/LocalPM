# Local-precision Gaussian prior (branch local-prior-gaussian)

> **Consolidated 2026-10-01** from `LOCAL_PRIOR_IMPLEMENTATION.md`, `LOCAL_PRIOR_PHASE0_CLOSURE.md`, `NEXT_STEPS_2LPT_AND_SAMPLER.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** DORMANT -- Phase 0 closed via the P13 off-ramp; Phase 1 never started. Task A (local 2LPT, G6) and Task B (sampler premise) concluded.


---

<!-- ORIGINAL FILE: LOCAL_PRIOR_IMPLEMENTATION.md -->
# ORIGINAL FILE: `LOCAL_PRIOR_IMPLEMENTATION.md`

# Local-Precision Gaussian Prior for Chunk-Decomposed Field-Level Inference

**Implementation brief for Claude Code.** Target repo: `LocalPM` (`hyppm`).
Read `CLAUDE.md` (non-negotiables, workflow) and the "Full architecture cost/accuracy
recap" section of `RESULTS.md` before starting.

---

## 0. Why this exists (read this first, it determines every design choice below)

This project's forward model has a **sparse Jacobian with bounded support** — that is
its one structurally unique property (two-chunk causality test, fourteenth session:
`1e-13` interior agreement with a deliberately wrong boundary beyond ~100-125 Mpc/h,
and `1.8e-13` with an asynchronous neighbour schedule). For field-level inference (FLI)
that sparsity is worth orders of magnitude, because a local proposal costs only local
recomputation.

**That economic argument is currently false**, because the Gaussian prior on the initial
conditions is diagonal in *Fourier* space and therefore dense in real space. Any
gradient evaluation or IC update that touches the prior currently requires a
full-resolution global FFT, which:

- reintroduces global all-to-all communication (the exact thing the architecture exists
  to avoid),
- makes a single-chunk proposal cost the same as a whole-box proposal, destroying the
  local-update saving,
- scales badly at the target volume (a distributed `5120^3` FFT moves ~537 GB of field
  2-3x per transform).

**Goal of this work:** replace the Fourier-diagonal prior with an operator that is
*local plus a small global coarse block*, so that a prior gradient costs one
nearest-neighbour halo exchange plus one small allreduce, and a single-chunk update
touches only that chunk plus a halo.

### The decisive design asymmetry

Do **not** build the coloring operator `S^{1/2}`. Build the **precision** `S^{-1}`.

- `sqrt(P(k)) ~ k^{-1.5}` at high k is a *smoothing* operator. Real-space support of
  order the correlation length. Hopeless as a short stencil.
- `1/P(k) ~ k^{+3}` at high k is a *differential* operator. Short stencil. Tractable.

Everything below follows from that.

### The form to build

```
Q  =  Q_loc(lambda_disc)        +   R^T  Delta_hat  R
      |                             |
      | polynomial in the discrete  | diagonal in the COARSE Fourier basis;
      | Laplacian symbol; applied   | tiny mesh (160^3 for a 10 Gpc box);
      | as p successive 7-point     | R is a cascaded factor-2 decimation,
      | stencil applications        | prolongation is EXACTLY R^T
```

**Sparse + low-rank, not a rational/Helmholtz function of the Laplacian.** The SPDE
literature (Lindgren, Rue & Lindström 2011; and the fractional/rational extension,
Bolin & Kirchner ~2020 — *verify these references before citing them anywhere, do not
take the years on trust*) generally uses rational forms, which require a screened
*solve* on every gradient evaluation. Sparse + low-rank requires only stencil
applications plus one small reduction. Also: a compactly supported `Q_loc` makes a
block's conditional precision *exactly* local, whereas a rational `Q` decays
exponentially but never terminates.

### Cost of a degree-p polynomial

`p` successive 7-point stencil applications, with a `p`-cell halo. **Linear in degree,
not `(2p+1)^3`.** This is the fact that makes a high enough degree affordable — see
§2.3 on why the degree needs to be larger than instinct suggests.

---

## 1. Non-negotiables: how this work interacts with them

Check `CLAUDE.md` for exact current wording. Three interactions must be handled
explicitly, not silently:

### 1.1 "No FFT in the hot path" — a bounded, documented exception, with a strict fallback

The coarse block as specified uses one `160^3` FFT **per prior-gradient evaluation**,
i.e. genuinely in the hot path. This is a deliberate exception on the following grounds,
and the justification must be written into `CLAUDE.md` alongside the code, not left
implicit:

- The mesh is `160^3` (~4M cells), replicated on every rank. Cost ~1 ms.
- It requires **no global transpose and no all-to-all**: one small allreduce in, a
  redundant local FFT, and a broadcast-free local result.
- It is `O((L_T/dx_c)^3)` and independent of the fine resolution — it does not grow as
  the science resolution grows.

**Strict fallback if the exception is judged unacceptable:** replace the diagonal coarse
block with an explicit low-rank form `U D U^T` over the `N_mode` largest-scale modes
(`N_mode` a few hundred to a few thousand). Then the global part is a dense but tiny
matvec plus an allreduce of `N_mode` scalars, and **no FFT appears anywhere in the hot
path**. This is strictly more faithful to the non-negotiable and only modestly more
code. Implement the diagonal version first (simpler to verify), but structure
`prior_coarse.py` so the coarse block is behind one interface with two backends
(`backend="fft"` / `backend="lowrank"`), and report both costs.

### 1.2 Bit-reversibility — not required here, and worth stating why

`Q` is **symmetric by construction**, so the adjoint of the prior-gradient operation is
the operation itself. No tape, no checkpointing, no `step_inverse` analogue. This is a
genuine simplification relative to the dynamics path — say so in the write-up rather
than leaving a reader to wonder whether reversibility was overlooked.

### 1.3 "Never edit validated core files"

All new code goes in `investigations/`. Nothing in `hyppm/` is touched until a gate
passes and the user signs off on promotion (the same path `test_b2`/`test_e3`/`test_e4`
took). Reuse, do not reimplement:

- `hyppm/operators.py` — `apply_laplacian` (the periodic `jnp.roll`-based one),
  dense assembly for spectrum checks.
- `hyppm/attic/telescoped_long_channel.py` — `local_restrict` / `prolongate`, the
  already-validated adjoint-consistent pair (thirteenth session). Read them before
  writing a cascade; the adjoint bookkeeping is already solved there.
- `investigations/composite_ratio_fit.py` — the exact-3D-symbol machinery and the `S4`
  invariant (`s4_operator`). The same anisotropy problem recurs here.
- `hyppm/diagnostics.py` — `power_spectrum`, cross-power, `r(k)`.

---

## 2. The operator, in detail

### 2.1 Reference configuration

Use these numbers for the target-scale discussion; **run development at the toy scales in
§4**, not at target scale.

| Quantity | Value |
|---|---|
| Total box `L_T` | 10,000 Mpc/h |
| Fine mesh | `5120^3`, `dx = 1.953` Mpc/h (matches the existing 1 Gpc / 512 convention) |
| Chunk decomposition | 10 x 10 x 10, one GPU per chunk |
| Chunk core | `512^3` cells = 1000 Mpc/h |
| Coarse global mesh | `160^3`, `dx_c = 62.5` Mpc/h (factor 32 = five factor-2 stages) |
| `k_F(L_T)` | 6.283e-4 h/Mpc |
| `k_Nyq(fine)` | 1.609 h/Mpc |
| `k_Nyq(coarse)` | 0.0503 h/Mpc |
| `k_split` (initial guess) | ~0.04 h/Mpc — **Phase 0 determines the real value** |

### 2.2 The fit problem

Let `lambda_disc(k) = -(4/dx^2) * sum_i sin^2(k_i * dx / 2)` — the **exact discrete 3D
symbol** of `operators.apply_laplacian`. Do not substitute `-k^2`. This is the same
lesson as the force-correction work: the discrete symbol is anisotropic near Nyquist and
the continuum approximation fails exactly where the fit is hardest.

Fit coefficients `a_0..a_p` of

```
Q_loc_symbol(k) = sum_{j=0..p} a_j * lambda_disc(k)^j
```

such that

```
Q_loc_symbol(k) + M(k) * Delta(k)  ~=  1 / P_target(k)
```

over the band, where `M(k)` is the **measured** composite transfer function of the
low-rank block (see §2.5 — do not assume `M = 1`).

**Fit in log space** (`log Q` vs `log(1/P)`), weighted per mode by the number of modes in
its shell, over `k_split <= k <= k_Nyq(fine)`.

Three constraints, all cheap to impose on a k-grid:

1. `Q_loc_symbol(k) > 0` for every representable `k` — necessary for positive
   definiteness of the local block.
2. `Q_loc_symbol(k) <= 1/P_target(k)` for `k < k_split` — so that
   `Delta = 1/P - Q_loc >= 0` and the low-rank block is PSD. Together with (1) this
   gives `Q > 0` **by construction**, not by hope.
3. `Delta(k)` tapered smoothly to zero above `k_split` (a raised-cosine taper over
   `[k_split, 1.5*k_split]` is fine). A hard cutoff will ring.

If the shell-to-shell scatter in the fit residual exceeds tolerance near Nyquist, add the
second invariant `S4 = sum_i sin^4(k_i * dx / 2)` as additional basis functions
(`a_j lambda^j + b_j lambda^j S4` etc.), reusing `s4_operator`.

**Expect `S4` to genuinely help here, unlike the force case.** In the force work `S4`
won the static fit and then lost the dynamical test, because the fit target (linear
theory) was only valid below `k ~ 0.18`. Here there is **no downstream nonlinear
dynamics to overturn a static fit** — the operator *defines* the prior, so the static
symbol check *is* the ground truth. If `S4` improves the symbol residual, adopt it.

### 2.3 Degree: BAO sets it, and it is larger than instinct suggests

`1/P_target` carries the acoustic oscillation: period `Delta_k ~ 2*pi/r_s ~ 0.06` h/Mpc,
amplitude a few percent, damping out by `k ~ 0.4`. That is roughly **8 oscillations
inside the local band**, so at ~2 degrees of freedom per oscillation, expect **degree
12-20**, not 3-4.

Cost: 12-20 stencil applications and a 13-21 cell halo. Affordable. But a degree-4 fit
will leave a ~3% *rippled* residual in `P_eff(k)` that will look like a mystery if this
paragraph has not been read. Phase 0 measures the degree requirement directly.

### 2.4 Cosmology dependence

If cosmological parameters are sampled, `a_j` (and `Delta`) are functions of
`(Omega_m, sigma_8, n_s, h, ...)`. **Refit offline on a parameter grid and interpolate
with a spline.** Smooth, differentiable, microseconds. Do not refit inside the sampler.

### 2.5 The low-rank block, and the normalization trap

`R` is a decimation (low-pass then subsample); prolongation is `R^T` (zero-insert then
the same symmetric filter). The composite `R^T Delta_hat R` does **not** have symbol
`Delta(k)`: it has symbol `~ |h_hat(k)|^2 * Delta(k) * (normalization)`, plus aliasing
contributions.

**Do not assume `M(k) = 1` and do not derive it on paper.** Measure it:

1. Apply the full composite operator `R^T (Delta_hat = 1) R` to a **unit impulse** on a
   periodic test mesh.
2. FFT the result. For a translation-invariant periodic operator this yields the exact
   symbol `M(k)`, at machine precision, in one shot.
3. Feed the measured `M(k)` into the fit of §2.2.

This is the single most likely place for a silent factor-of-`F^3` error (see the
thirteenth session's own unnormalized-FFT bug: raw coefficients at two resolutions
differed by exactly `(192/48)^3 = 64`). Assert the impulse-response test before
trusting any fit.

### 2.6 The restriction cascade

Factor 32 in **five factor-2 stages**, each a short (9- or 11-tap) half-band FIR applied
separably per axis via `jnp.roll`-based shift-and-add, then subsample by 2.

Two reasons this is the right structure, both already measured in this repo:

- Thirteenth session: "a milder coarsening step helps MORE than proportionally, not just
  proportionally" — direct evidence for cascading over one aggressive jump.
- Thirtieth session: `jax.lax.conv_general_dilated` loses to shift-and-add / dense matmul
  at production resolution; roll-based shift-and-add was the one genuine speed win in
  the narrow-kernel investigation. Keep it.

**Prolongation must be the exact adjoint of restriction**, stage by stage, in reverse
order (the fix from the thirteenth session's momentum-conservation defect). Verify to
`1e-14` with a random-vector inner-product test (§5, T4) before anything else uses it.

Stopband requirement: the IC field has `k^3 P(k) ~ const` at high k, i.e. comparable
power per logarithmic interval, so folded power is not negligible. **Budget 30-40 dB
stopband attenuation.** A 3-5 stage half-band cascade delivers this; a single narrow
(TSC/PCS-width) kernel does not — that is exactly the "no stopband" failure already
measured for narrow mass-assignment kernels.

### 2.7 Communicate per stage, not once with a fat halo

This is a load-bearing implementation detail. A 9-tap 5-stage cascade needs
`4 + 8 + 16 + 32 + 64 = 124` **fine** cells of halo if done as a single exchange:
`6 * 512^2 * 124 * 4 B ~= 780 MB` per chunk. Instead exchange a halo **at each stage's
own resolution**:

| Stage | Mesh | Halo | Bytes/chunk |
|---|---|---|---|
| 1 | `512^3` | 4 | ~25 MB |
| 2 | `256^3` | 4 | ~6.3 MB |
| 3 | `128^3` | 4 | ~1.6 MB |
| 4 | `64^3` | 4 | ~0.4 MB |
| 5 | `32^3` | 4 | ~0.1 MB |
| **total** | | | **~34 MB** in 5 rounds |

23x less data, at the cost of 5 communication rounds instead of 1. On any real
interconnect this is the right trade; make it configurable
(`cascade_comm="per_stage" | "single_halo"`) and **measure both** (T11).

---

## 3. The three operations, and their communication cost

### 3.1 Prior gradient — the workhorse

`grad log prior = -Q delta`. Called every HMC/gradient step. Per chunk:

1. Exchange a `p`-cell halo (p = polynomial degree, ~13-21) with 6 neighbours:
   `6 * 512^2 * 13 * 4 B ~= 82 MB`.
2. Apply `Q_loc` as `p` successive `apply_laplacian` calls (Horner form — see §3.4),
   entirely locally.
3. Restrict to coarse via the 5-stage cascade (§2.7) -> `16^3` per chunk.
4. **Allreduce** into the replicated `160^3` coarse field: `160^3 * 4 B = 16.4 MB`.
5. One `160^3` FFT per rank (redundant on purpose), multiply by `Delta_hat`, inverse FFT.
6. Prolongate with `R^T` back to the chunk, add to the local result.

**Total global coupling: one 16 MB allreduce.** No transpose, no all-to-all. Compare to a
distributed `5120^3` FFT: 537 GB of field moved 2-3x.

### 3.2 Prior draw — initialization only

Needed once per chain (and for prior-predictive checks). Two options; **implement one,
verify it against `Q`, do not ship both without a cross-check**:

- **(A) Chebyshev/Lanczos** approximation of `Q^{-1/2} z` using only `Q`-matvecs.
  ~`sqrt(cond(Q_loc))` iterations (expect ~100). No FFT beyond the coarse block. Preferred:
  it consumes exactly the operator that is being validated, so it cannot silently disagree
  with it.
- **(B) Band-split coloring**: exact coloring of the coarse band on the `160^3` mesh, plus
  a local FIR for the high band with kernel width `~1/k_split ~ 25` Mpc/h. Cheaper per
  draw, but it is a *second* definition of the prior and must be checked against `Q`
  (T7-adjacent) or it will drift.

### 3.3 Local update — the reason for all of this

Perturb `delta` inside one chunk. Recompute:

- the **likelihood** over `(L_core + 2*b)^3`, with `b` the dynamical buffer
  (~150 Mpc/h, set by the particle-vacuum scale of the twenty-fifth session, not the
  ~60 Mpc/h field light cone);
- the **prior** over `(L_core + 2*p*dx)^3` plus one coarse-block update.

Because `Q_loc` is *compactly* supported, a block's conditional precision is **exactly**
local. Provide `prior_local_update(delta, chunk_index, delta_new)` returning the change in
`log prior` **without** touching other chunks' fine data, and assert it against a full
recomputation at toy scale (T12).

### 3.4 Numerical hygiene in the polynomial

Evaluate `Q_loc` in **Horner form** on the operator, not by forming powers:

```
y = a_p * x
for j in (p-1, ..., 0):
    y = apply_laplacian(y, dx) + a_j * x       # note: L applied to y, not to x
```

`lambda_disc` ranges over `[-12/dx^2, 0]`, so `lambda^p` spans ~`(12/dx^2)^p` — at
`dx=1.953` and `p=16` that is `~10^24`. **Rescale**: fit in the variable
`mu = lambda_disc * dx^2 / 12 + 1` (or any affine map to `[-1, 1]`) and use a
**Chebyshev basis in `mu`**, not a monomial basis in `lambda`. A monomial fit at degree 16
will be numerically garbage even in float64. Implement the Chebyshev recurrence directly
on the operator (`T_{n+1} = 2 mu T_n - T_{n-1}`, where `mu` is the affinely-mapped
Laplacian applied as a stencil) — same cost, vastly better conditioning.

This is not optional. If T1 fails at high degree with a monomial basis, the basis is the
bug, not the design.

---

## 4. Build order — each phase gated by its own test

Do not proceed past a gate that has not passed. Record every phase's result in
`RESULTS.md` including negative results, per this project's standing practice.

### Phase 0 — the gating measurement (no GPU, no chunks, no MPI)

**`investigations/prior_symbol_fit.py`**

Deliverable: one figure and one table. Fit `Q_loc` at degrees `{4, 8, 12, 16, 20, 24}`,
for `k_split` in `{0.02, 0.04, 0.08}`, and report

```
max | Q^{-1}(k) / P_target(k) - 1 |    over  k_split <= k <= k_Nyq(fine)/2
                                        and   (separately) up to k_Nyq(fine)
```

plus shell-to-shell anisotropy scatter, with and without `S4`.

This single curve determines:

- the required stencil radius, hence the halo cost of §3.1;
- the required coarse mesh size, hence the allreduce cost;
- whether BAO forces a fallback to a medium (`~1000^3`) *distributed* FFT instead of a
  replicated `160^3`.

Needs only `P_target` from the existing cosmology module plus one FFT of the stencil.
**Stop and report before building anything else.** If sub-0.1% fidelity needs degree > 24
or `k_split < 0.01`, the cost model changes materially and the design should be revisited
rather than implemented.

Get `P_target(k)` from DISCO-DJ's own transfer-function/cosmology path, not from a fitting
formula — the prior must match the same `P(k)` the rest of the pipeline uses, or T7 will
fail for an uninteresting reason.

### Phase 1 — single-mesh periodic operator

**`investigations/prior_operator.py`** — `Q_loc_apply`, `s4_apply`, coefficient loading,
Chebyshev-on-operator evaluation.
**`investigations/prior_cascade.py`** — `restrict_cascade`, `prolongate_cascade`
(exact adjoint), half-band filter design.
**`investigations/prior_coarse.py`** — coarse block, `backend="fft" | "lowrank"`.
**`investigations/prior_precision.py`** — assembles `Q_apply(delta)`, `log_prior(delta)`,
`grad_log_prior(delta)`.

Gates: **T1, T2, T3, T4, T5**.

### Phase 2 — draws and statistics

**`investigations/prior_draw.py`** — Chebyshev/Lanczos `Q^{-1/2} z`, index-keyed noise.
**`investigations/prior_noise.py`** — counter-based white noise (§4.1).

Gates: **T6, T7, T8**.

### Phase 3 — chunk decomposition, single process

**`investigations/prior_chunked.py`** — chunk extraction, halo exchange abstracted behind
a `HaloExchange` interface with a single-process (array-slicing) backend first.

Gates: **T9, T10, T12**.

### Phase 4 — multi-GPU / MPI

Only after Phase 3 passes. Swap the `HaloExchange` backend for the real one. Note
`CLAUDE.md`'s revised multi-GPU wording (multiple GPUs for *independent* work is
permitted; a single computation spanning GPUs is a change of architecture claim and needs
explicit sign-off — **this work is the latter**, so confirm before Phase 4).

Gates: **T11, T13**.

### 4.1 Index-keyed white noise — required, and the API is the risk

Key the noise on the **global** flat cell index so that (a) neighbours generate
bit-identical values in overlaps, (b) any chunk is regenerable on demand, so ICs are never
stored or shipped, and (c) nothing needs checkpointing.

```
w[i,j,k] = normal( threefry(seed, ravel_global(i,j,k)) )
```

JAX's public `jax.random` API does not expose a counter-based per-index draw directly. Two
acceptable implementations, in order of preference:

1. Use the raw Threefry primitive if a stable path exists in the pinned JAX (0.5.3).
   **Read the installed source to find it — do not guess the import path**, and pin it
   with a comment naming the JAX version, because it is not a stability-guaranteed API.
2. Implement Threefry-2x32 directly (~20 lines of ARX: rotate-xor-add rounds) and
   Box-Muller or inverse-CDF for the normal transform. Slower to write, immune to JAX
   internals churn. Verify against option 1 or against a reference implementation.

**Fallback if both fail:** precompute and cache per-chunk white noise (`512^3 * 4 B =
537 MB`/chunk). Functional but it forfeits (b), which is a substantial part of the value
— flag it clearly as a degraded mode rather than silently accepting it.

T5 is the test that matters here and it is unusually strict (exactly `0.0`), because
bit-exactness across decompositions is a correctness property, not an accuracy property.

---

## 5. Test suite

Every test writes a JSON result to `$HYPPM_OUT` (existing gate convention). Run gates
**standalone**, not batch-run in one pytest process — `CLAUDE.md`'s existing workflow note
about GPU memory exhaustion in batched suites applies.

**Report k-resolved results, never a single scalar.** This project has been burned
repeatedly by real-space scalar metrics (`rel_core_density_diff` 0.94 vs `rel_pos_diff`
9.4e-3, thirty-first session). Where a scalar is quoted, quote the k-resolved table beside
it.

### T1 — symbol fidelity (the primary accuracy gate)

Compute `Q(k)` analytically from the fitted coefficients plus the **measured** `M(k)`
(§2.5), and compare `Q^{-1}` to `P_target`.

- **Pass:** `max | Q^{-1}/P_target - 1 | < 1e-3` for `k_split <= k <= k_Nyq(fine)/2`.
- **Report (not gated):** the same up to `k_Nyq(fine)`; expect degradation, quote it.
- **Report:** shell-to-shell anisotropy scatter at `k/k_Nyq = 0.25, 0.5, 0.75`.
- **Report:** the residual's *spectral shape* — a rippled residual at
  `Delta_k ~ 0.06` means the degree is too low for BAO (§2.3), which is a different
  problem from a smooth residual.

### T2 — symmetry of `Q`

Random `x`, `y`: `|<x, Q y> - <Q x, y>| / (||Qx|| ||y||) < 1e-14`.

Run this on the **full** `Q` including the coarse block. This is the test that catches a
broken `R`/`R^T` pair, which is the single most likely bug in the whole design. If T2
fails and T4 passes, suspect the coarse-block normalization or a stage-ordering error in
the reverse cascade.

### T3 — positive definiteness (dense assembly, mirrors Gate A)

At `16^3` and `24^3`, assemble `Q` densely by applying it to unit vectors. Check:

- `||Q - Q^T||_inf < 1e-14` (independent confirmation of T2);
- `min(eig(Q)) > 0`;
- **report** `cond(Q)` — it feeds the Chebyshev iteration count in §3.2 and any future
  preconditioning work;
- `Q^{-1}` diagonalized in the Fourier basis reproduces `P_target` to the fit error.

Use the existing Gate A dense-assembly helper in `hyppm/operators.py` rather than writing
a new one.

### T4 — restriction/prolongation adjointness

Random fine `x`, random coarse `y`:
`|<R x, y>_coarse - <x, R^T y>_fine| / (||Rx|| ||y||) < 1e-14`, per stage **and** for the
full 5-stage cascade.

Also: impulse-response symbol check of `R^T R` per §2.5, asserting no `F^3`-type
normalization error.

### T5 — index-keyed noise bit-exactness

Generate white noise for the same physical sub-region under two **different** chunk
decompositions (e.g. 2x2x2 and 4x4x4 over the same test box, plus one offset
decomposition). Overlapping cells must agree to **exactly `0.0`**, not to a tolerance.

Also assert: mean, variance, and the absence of correlation between adjacent cells
(`|corr| < 5/sqrt(N)`).

### T6 — realization statistics

100 independent draws at `128^3` (a periodic test box, so `P_target` is unambiguous):

- shell-averaged `<P_measured(k)> / P_target(k) - 1` consistent with zero within the
  `sqrt(2/N_modes)` sample error — report a chi-square over shells, not an eyeball check;
- one-point PDF Gaussian: report skewness and excess kurtosis against their
  `sqrt(6/N)` / `sqrt(24/N)` expected scatter;
- **no directional bias**: compare `P(k)` along axis-aligned vs diagonal shells (this is
  where an unresolved `S4`/anisotropy problem will surface).

### T7 — mode-by-mode against DISCO-DJ's own IC generator

The strongest available check, and cheap. Feed the **same** index-keyed white-noise field
to DISCO-DJ's coloring path and to `prior_draw`. If `Q^{-1} = P_target` exactly, the two
fields agree mode for mode, and the residual **is** the fit error from T1.

- **Pass:** `1 - r(k) < 1e-6` and `|P_ratio - 1|` bounded by T1's own measured fit error
  at each k. Agreement *better* than the fit error indicates the test is not actually
  independent — check that.
- **First:** read DISCO-DJ's source to find the entry point that accepts an *external*
  white-noise field. Do not guess it and do not reimplement its coloring. If no such entry
  point exists, say so and fall back to comparing shell-averaged `P(k)` over many
  realizations (weaker, but honest).

### T8 — gradient correctness

- Finite-difference vs analytic `grad(-0.5 * delta^T Q delta)` at 20 random cells:
  relative error `< 1e-9` (central differences, float64).
- `jax.jvp`/`jax.vjp` consistency: `<v, J u> == <J^T v, u>` to `1e-14`.
- Confirm the gradient needs no tape (§1.2) by asserting the reverse-mode result equals a
  direct `Q`-application.

### T9 — two-chunk seam (the analogue of the two-chunk causality test)

Split a periodic test box into 2 chunks. Apply `Q` chunk-wise with halo exchange, compare
against the monolithic single-mesh result.

- **Pass:** interior (beyond the halo) `max|Q delta_chunked - Q delta_mono| / RMS(Q delta_mono) < 1e-13`.
- Report the residual **profile vs distance from the seam**. This project's own history
  says the profile is the diagnostic, not the scalar: a flat non-decaying residual means a
  coordinate/index error (thirty-first session, round 2), a residual *growing* toward the
  interior means a constant-offset/mean-convention error (round 3), and a residual decaying
  from the seam is the expected boundary signature.
- Repeat with an 8-chunk (2x2x2) decomposition and confirm the same floor.

### T10 — halo-width convergence

Sweep halo width from `p-4` to `p+4` at fixed degree. The error must **plateau** at
`halo >= p`, and be visibly worse below it. If it plateaus early, the effective degree is
lower than intended (a fit-conditioning problem, §3.4); if it never plateaus, the coarse
block is leaking (§2.5).

### T11 — communication audit

Instrument and report **measured** bytes moved per prior-gradient evaluation, against the
predictions in §2.7 and §3.1 (~34 MB cascade + 16.4 MB allreduce + ~82 MB halo). Report
both `cascade_comm` modes and both coarse-block backends. A measurement more than ~1.5x
the prediction means something is materializing a full-resolution intermediate — find it
before optimizing anything.

Use `jax.jit(f).lower().compile().memory_analysis()` plus HLO inspection, and be aware of
the twenty-sixth session's lesson: a blocking phase-by-phase timing breakdown is good for
*finding* what to optimize but its absolute numbers overestimate achievable savings.

### T12 — local-update equivalence

Perturb one chunk's `delta`. Compare the locally-recomputed `delta log_prior` and gradient
against a full recomputation:

- **Pass:** relative agreement `< 1e-12` on the changed region and exactly `0.0` on
  unaffected chunks' fine data (assert the untouched chunks were never read).
- **Report** the measured cost ratio (local vs full). This number is the deliverable of
  the whole exercise — it is the claim from §0 made concrete.

### T13 — end-to-end inference sanity

A small FLI problem (e.g. `64^3` ICs, the existing forward model, a simple Gaussian
likelihood on the final density) sampled twice: once with the local `Q`, once with the
FFT-diagonal prior.

- Posterior means agree within MC error;
- posterior `P(k)` of the recovered ICs agree within MC error;
- report wall time and gradient-evaluation count for both.

This is the test that would catch the §6.1 consistency trap if it slipped through
everything else.

---

## 6. Failure modes, ranked by how likely they are to cause a wrong *scientific* result

### 6.1 The consistency trap (most dangerous, least visible)

**The prior must be *defined* as `Q`.** If ICs are drawn with DISCO-DJ's FFT generator but
gradients are evaluated with the local `Q`, the sampler draws from one distribution and
scores under another. The mismatch appears as a **scale-dependent bias in the posterior**
that looks like a physics result and will survive every test in §5 except T13.

Rules:

- `Q` is the single source of truth for the prior. `prior_draw` must be derived from `Q`
  (option A in §3.2) or verified against it.
- `Q^{-1}` vs `P_target` (T1) **is** the prior's error budget. Quote it in any paper as
  the prior's systematic, exactly as the `u*cot(u)` gap is quoted for the force.
- Never mix a Fourier-diagonal prior gradient with a local `Q` draw, or vice versa, even
  temporarily in a debug path. Guard it with an assertion, not a comment.

### 6.2 Fit conditioning masquerading as a design failure

A monomial basis at degree > 8 will fail T1 for numerical reasons (§3.4). Use Chebyshev in
the affinely-mapped Laplacian. Before concluding "the design needs higher degree than is
affordable," re-run the fit in the Chebyshev basis and check the coefficient magnitudes are
`O(1)`.

### 6.3 Restriction aliasing

More forgiving than the force case (the IC field's `P(k)` falls steeply), but not free:
`k^3 P ~ const` at high k means comparable power per log interval. Symptom: T1 passes but
T6 shows a directional bias, or T10 never plateaus. Fix: more cascade stages or longer
half-band filters — not a wider single kernel.

### 6.4 BAO under-fitting

Symptom: T1's residual is *rippled* at `Delta_k ~ 0.06` rather than smooth. Fix: raise the
degree (§2.3). Do not attempt to fix it with `S4` — the anisotropy invariant addresses a
different, angular problem.

### 6.5 Coarse-block normalization

Symptom: T2 fails while T4 passes, or T1's residual is large and smooth specifically below
`k_split`. Cause: assumed `M(k) = 1` (§2.5). Fix: the impulse-response measurement.

### 6.6 The `k -> 0` tail

`P -> 0` as `k -> 0`, so `1/P -> infinity`. No finite operator handles the true `k=0`
limit; the coarse block handles it down to `k_F(L_T)`, and there is nothing below that in a
finite volume. Assert explicitly that `Delta_hat` is finite at every coarse mode including
the lowest, and set the `k=0` mode by convention (zero mean), documented.

---

## 7. What to write up

Add a `RESULTS.md` section per phase, in this repo's established style: what was run, on
what hardware, what the outcome was, what was *ruled out*, and any bug found along the way
with its mechanism. Specifically:

- Phase 0's degree-vs-fidelity curve, with the chosen `(degree, k_split)` and why.
- The measured `M(k)` and any normalization surprise.
- The T1 residual table — this is the prior's permanent error budget and will be quoted
  downstream.
- The T11 communication audit against the §3.1 predictions.
- The T12 cost ratio — the headline number.
- Whether `S4` helped (expected: yes, unlike the force case) and the measured effect.
- Honest negative results. If a phase gate fails and is not fixed, record it as an open
  failure with the leading hypothesis and what was ruled out, not as a silent omission.

Update `CLAUDE.md` with: the coarse-FFT exception and its justification (§1.1), the fact
that the prior gradient needs no reversibility machinery (§1.2), the consistency-trap rule
(§6.1), and the chosen `(degree, k_split, cascade)` parameters as the new convention.

---

## 8. One-paragraph summary for the commit message

Replaces the Fourier-diagonal Gaussian prior on the initial conditions with
`Q = Q_loc(lambda_disc) + R^T Delta_hat R`: a Chebyshev polynomial in the discrete
Laplacian (short stencil, `p`-cell halo) plus a small replicated coarse-mesh block
carrying the modes no finite stencil can represent. A prior-gradient evaluation costs one
nearest-neighbour halo exchange plus one ~16 MB allreduce instead of a distributed
full-resolution FFT, and a single-chunk update touches only that chunk plus a halo —
restoring the local-proposal economics that the architecture's sparse Jacobian is supposed
to deliver. `Q` is symmetric, so the prior gradient is self-adjoint and needs no tape.
The prior's error budget is the measured `Q^{-1}` vs `P_target` residual, quoted
explicitly.


---

<!-- ORIGINAL FILE: LOCAL_PRIOR_PHASE0_CLOSURE.md -->
# ORIGINAL FILE: `LOCAL_PRIOR_PHASE0_CLOSURE.md`

# Three-Tier Local Precision Operator — Phase 0 Closure Spec

**Companion to `LOCAL_PRIOR_IMPLEMENTATION.md`.** Supersedes parts of its §2 (see §2 below for
exactly which). Read that document's §0-§1 first for why this work exists and how it interacts with
the non-negotiables; nothing there has changed.

**Scope:** close Phase 0 for the three-tier operator with one joint fit, confirm or falsify the
predictions accumulated over eight rounds of investigation, and price the halo honestly. Then hand
off to Phase 1.

---

## 0. Standing record — what is established, retracted, and open

Carry this table forward verbatim. Several numbers in earlier `RESULTS.md` sections are withdrawn
and must not be quoted.

### Established (survives its own error bar)

| Result | Value | Confirmations |
|---|---|---|
| Anisotropy mechanism: `lambda_disc` spread at fixed `abs(k)` sets an `e1`-only floor | `1.13-1.20%` at `k<=0.3`, degree 120-160 | 4 independent: analytic spread, directional binning (`+6.25e-2` axis vs `-7.47e-2` diagonal), the `0.3-0.6` band floor match (predicted `5.4%`, measured `5.59%`), and the single-level plateau |
| `e2`/`e3` break that floor | `5.59% -> 1.90%` (2.9x) in `0.3<k<=0.6` | 1 clean measurement |
| Degree law `n ~ sqrt(1/eps)*log(1/tol)/2` | single-level needs `p~120-160` | 2 independent derivations (arc-share, branch-point exponent), 1 measurement (plateau onset at 120) |
| Coarsening trade-off: the radial win and the angular loss are the same lever | qualitative, mechanism confirmed | direct measurement (`1.11%` at `dx` vs `24.4%` at `4dx`, same physical band, same degree) |
| One-component cap: axis ray has `e1<=1`, hence `mu>=1/3`; face/body diagonals reach `e1` up to 3 | exact | hand-verified at `abs(k)=0.3`: `e1 = 0.8491 / 1.0864 / 1.1761` |
| Branch point at `s=1`: `1/P` is smooth in `k`, the operator is polynomial in `sin^2(k dx/2)`, and the map has a sqrt branch at Nyquist | algebraic (`~1/n`) convergence there, for any local operator | derivation + the fine level's degree plateau |
| Cubic symmetry: the octahedral group has no `l=2` invariant | mesh-axis residual contributes at `l>=4` | group theory; **caveat**: holds at linear order in the residual only |

### Retracted (do not quote)

| Number | Why |
|---|---|
| `1.93e-3`, `0.19-0.36%` | fitted on a `mu_local`-rescaled sliver; `T_40(-71) ~ 6.5e85` off-band. Valid only as an in-band measurement with out-of-band behaviour undefined |
| `5.49%` (`Q_label=80`) | `cond*eps ~ 0.6` exceeded the reported residual |
| `45%`, `63%` (linear-`B` / mpmath) | absolute-residual objective; `sqrt(1/P)` spans ~300x, so the objective was dominated by high `k` |
| `~22x` and `~7x` halo savings | both pre-measurement estimates, superseded by §7 |

### Valid but measuring the wrong object

`4.767e-3` (three-level combined, hard partition). A hard partition is not an operator — a
polynomial in the invariants at coarse `dx` does not vanish outside its nominal band. The number is
a correct measurement of a construction that will not be deployed.

### Open

Whether a three-tier operator, fit jointly and constrained everywhere it will be evaluated, meets a
graduated error budget. That is what this spec measures.

---

## 1. What is retired — do not rebuild these

Each was tried, each failed for an understood reason. Rebuilding any of them is a regression.

| Retired | Reason |
|---|---|
| `Q = B^T B` / `B^2` parametrization | introduced only to buy positivity and halve dynamic range. Positivity is now LP rows (§4.3); dynamic range is handled by row scaling (§4.2). The square was the source of the `log(B^2)` singularity, the continuation warm-start scheme, and semi-definiteness (`B(k0)=0 => Q(k0)=0 =>` infinite prior variance) |
| Three-stage block-triangular fitting | existed because an L2/multiplicity objective starved the 6-modes-per-shell axis ray. Minimax weights every constraint equally, so the starvation is gone. Freezing stage 1 also forced evaluation at `mu=0.216` where axis data cannot reach — sign-flipping divergence. **Keep the block-triangular structure as a verification check (§6, P4), never as a fitting procedure** |
| Hard band partition + raised-cosine windows + completeness constraint | bands were a heuristic for which level works where; the real requirement is on the sum. Completeness becomes a *derived, verified* property (§6, P11), not an imposed one |
| `mu_local` sub-range rescaling | correct diagnostic, invalid operator |
| Grid-mode sampling | makes coefficients depend on box size (20/41/83 distinct axis points at `RES=256/512/1024`; 414 at production). The symbol relation depends only on `k*dx` |
| IRLS with multiplicity weights; Markov-Lukacs SOS; `scipy.optimize.least_squares` on a nonlinear objective; Stieltjes 3-term recurrence at high degree | superseded by a single LP in an SVD-orthonormalized basis. All four produced their own distinct failure mode |

---

## 2. Corrections to `LOCAL_PRIOR_IMPLEMENTATION.md`

Three of that document's specifications were wrong. They matter here.

### 2.1 §2.5's impulse-response measurement is invalid for this operator

The original text said: apply `R^T Delta_hat R` to a unit impulse and FFT to get the exact symbol.
**That is only valid for a translation-invariant operator, and this one is not.**

Write `R = S H` (`H` a separable symmetric low-pass FIR, translation-invariant on the fine mesh;
`S` decimation by `F`). Then a level's contribution is `L_l = R_l^T Q_l R_l`, whose fine-space matrix
elements are

```
<k' | L_l | k>  =  H(k') * Q_l(k_c) * H(k)   for  k' = k + G,  G a coarse reciprocal lattice vector
```

so `L_l` is invariant under shifts by the *coarse* spacing, not by one fine cell. It has a
well-defined diagonal part and genuine off-diagonal (alias) terms. An impulse-response FFT smears
the aliasing into a fake symbol.

**Correct measurement — pure tones, two quantities per level:**

- **Diagonal transfer** `M_l(k)`: apply `L_l` (with `Q_l = 1`) to `exp(i k.x)`, project onto the same
  mode. Well-defined, and this is the quantity the fit needs.
- **Alias leakage** `A_l(k) = max_G |<k+G|L_l|k>| / |<k|L_l|k>|`, over the `F^3 - 1` nonzero coarse
  reciprocal lattice vectors. Equals `max_G |H(k+G)| / |H(k)|`, i.e. the filter's stopband.

The fine level (`F=1`) has no restriction: `M_fine = 1` exactly, `A_fine = 0`. Only medium and coarse
carry this.

### 2.2 The stopband requirement was understated

§2.6 said "budget 30-40 dB". Alias leakage enters the prior at the same relative order as the
stopband, so **the tightest tolerance sets the requirement: `1e-3` needs >=60 dB, not 30-40 dB.**
Check this before fitting (§6, P1b); if the current half-band cascade does not deliver it, add stages
or lengthen the filters. This is cheap and entirely local.

### 2.3 There are two error budgets, not one, and they add

- **Diagonal:** the fit residual `max |Q_diag^-1 / P_target - 1|`. What every round has measured.
- **Off-diagonal:** alias leakage. Never measured. It does something the diagonal budget cannot
  express: it **breaks statistical homogeneity** at the coarse-cell scale, so the implied field
  variance depends on position modulo `dx_coarse`. For a cosmological prior that is a mesh imprint,
  not just an accuracy loss. Bound it (P1b) and measure it directly on draws (P14).

---

## 3. The new standing rule

Fourth appearance of one failure mode:

| round | symptom |
|---|---|
| 3 | `mu_local` fit on the `k<=0.3` sliver, evaluated over the full BZ -> `T_40(-71) ~ 1e86` |
| 5 | weights concentrated on 2.9% of the range -> weighted Gram sliver |
| 6 | 400 equal-width bins, only ~18 inside the fit band |
| 8 | stage 1 fit on `mu in [1/3,1]`, evaluated at `mu=0.216` -> sign-flipping divergence with degree |

> **A fitted operator must be constrained over the entire domain on which it will be evaluated —
> accurately where required, merely bounded everywhere else.**

Add this to `CLAUDE.md` beside the two existing safeguards. The existing safeguard 2 (assert basis
arguments stay inside the stability interval) is a special case. Implement it as an assertion: for
every fit, verify that every sample point the operator will ever see is either an accuracy row or a
bounding row in the LP.

---

## 4. The fit

### 4.1 The operator

Three tiers, per the configuration already measured (§7 discusses the alternative):

| level | `F` | `dx` | own `k_Nyq` | mesh per chunk |
|---|---|---|---|---|
| fine | 1 | 1.953 | 1.609 | `512^3` |
| medium | 2 | 3.906 | 0.804 | `256^3` |
| coarse | 4 | 7.813 | 0.402 | `128^3` |

Below `k_split = 0.04`: unchanged, the small replicated coarse block of
`LOCAL_PRIOR_IMPLEMENTATION.md` §1.1/§3.1. Out of scope here.

```
Q_diag(k)  =  sum_l  M_l(k) * Q_l( s(k, dx_l) )

Q_l(s)     =  sum_{a+2b+3c <= d_l}  c^(l)_{abc} * e1^a * e2^b * e3^c
e1 = s1+s2+s3,   e2 = s1s2+s1s3+s2s3,   e3 = s1s2s3,   s_i = sin^2(k_i dx_l / 2)
```

**Linear in every level's coefficients simultaneously.** That is the whole reason this is one LP and
not three fits plus a stitching scheme.

Two properties worth internalizing:

- **Halo is set by total `s`-degree `d_l`, independent of how coefficients are distributed among the
  invariants.** At `d=14`, monomials with `a+2b+3c<=14` number **147** versus **15** for `e1`-only.
  Ten times the fitting power, identical communication. Never run `e1`-only except as the §6/P5
  control.
- The isotropic target is representable: `k^2 dx^2/4 = e1 + (e1^2-2e2)/3 + 8(e1^3-3e1e2+3e3)/45 +
  ...` via Newton's identities on `arcsin^2(sqrt(s))`. The `e1`-only restriction is what makes it
  unreachable, not locality.

### 4.2 Sampling — continuum, product form

**Do not sample grid modes. Do not sample a tensor grid in `s` with rejection.** Sample the
`(abs(k), n_hat)` product so radial and angular resolution are controlled independently — they are
the two mechanisms in play:

- **Radial:** ~60 Chebyshev nodes in `s_ref = sin^2(k dx_fine / 2)` across `[k_split, k_Nyq(fine)]`.
  Chebyshev nodes are the optimal abscissas; this is what kills Runge.
- **Angular:** ~100-point quadrature on the octant wedge `n1>=n2>=n3>=0` (cubic symmetry means the
  wedge is the full domain). **Include the axis (1,0,0), face-diagonal (1,1,0)/sqrt2, and
  body-diagonal (1,1,1)/sqrt3 rays as designated quadrature points** — these are the loci where the
  invariants degenerate and where every previously-found worst point sat.

For each `(abs(k), n_hat)`: `k_i = abs(k) * n_i`, then `s_i^(l) = sin^2(k_i dx_l / 2)` per level.
~6000 rows for ~450 coefficients. Compare 20.4M grid points in the round-7 generic stage.

Row scaling: divide each row and its RHS by `target(k) = 1/P_target(k)`, making the objective
relative. This is what the absolute-residual attempt (`45%`) got wrong.

**Train/validate split:** fit on the node set, validate on an independent, denser node set. Keep this
standard for every fit — it is the guard against the exact-interpolation trap that produced the
mpmath confusion, and the one procedural thing the round-8 run got right (`1.398e-4` train vs
`2.094e-4` validate).

### 4.3 The LP

Minimize `t` subject to, for every sample point `k`:

```
accuracy rows (two-sided):    | Q_diag(k)/target(k) - 1 |  <=  t * tol(k)/tol_min
positivity rows:                Q_diag(k)                  >=  eps_pos * target(k)
bounding rows (everywhere):     Q_diag(k)/target(k)         <=  C_max
```

with graduated `tol(k)`: `1e-3` for `k<=0.3`, `1e-2` for `0.3<k<=0.6`, `1e-1` above. `eps_pos ~ 1e-3`,
`C_max ~ 10`. Positivity is now exact and *definite*, not semi-definite.

The bounding rows are §3's standing rule made operational: every point the operator will be evaluated
at appears in the LP, even where accuracy is not required.

Practicalities:

- Solve in an SVD-orthonormalized, column-equilibrated basis so the columns stay conditioned.
  Report `cond` and effective rank beside every residual (the project's own rule).
- `scipy.optimize.linprog` with HiGHS. ~450 variables, ~20k rows. Seconds.
- If the minimax vertex returns large cancelling coefficients, add box bounds on `c` or an L1
  penalty — still an LP.
- **Fitter self-test:** assert the achieved `t` is non-increasing in degree. A nested basis cannot do
  worse with more freedom; if it does, the solve is broken. This assertion fires automatically on the
  degree-200 regression and would have caught three earlier rounds.

### 4.4 Do not band-limit; do not chase the branch point

Keep `P_eff = P_target` as the specification. The graduated tolerance already accommodates the `s=1`
branch point — the fine level's job above `k_Nyq/2` is to be smooth, positive, and known, not
accurate. Justify the loose high-`k` tolerance with the posterior-sensitivity test (§6, P13), not by
declaring a different prior.

The reasoning, stated so it can be checked: the prior's high-`k` fidelity only needs to beat the
forward model's own, and the forward model is already wrong by tens of percent there from `u*cot(u)`
plus CIC aliasing.

---

## 5. Diagnostics to report with every single fit result

Non-negotiable. Every one of these is cheap and each has already caught at least one bug.

1. `max |Q_diag^-1/P_target - 1|` **per band** (`k<=0.3`, `0.3-0.6`, `>0.6`), train and validate.
2. `min` and `max` of `Q_diag(k)` over the **full** Brillouin zone, not the fit band.
3. `cond` and effective numerical rank of the (scaled, equilibrated) design matrix.
4. Achieved LP `t`, solver status, and whether the self-test (non-increasing in degree) passed.
5. The **worst point's full classification**: `k`, `n_hat`, `(e1,e2,e3)`, `s` per level, and which
   locus it sits on (axis / face / generic / band edge / `s=1`).
6. Per-level `max |M_l Q_l| / |Q_diag|` — see P11, catastrophic cancellation check.
7. `log(residual)` versus degree, as a plot. A straight line means geometric convergence and its
   slope measures the effective Bernstein `rho` **empirically**. This replaces predicted magnitudes
   with a measurement, which is the right response to four consecutive failed magnitude forecasts.

---

## 6. Tests: the predictions to confirm or falsify

Each test states its pass criterion **and what a failure means**, so a negative result is
informative rather than just a stop.

### P1 — `M_l(k)` normalization (blocking; do this first)

Measure the diagonal transfer per level by pure tones (§2.1). It is required LP input, and it is the
most likely place for a silent `F^3` normalization error — the thirteenth session already hit exactly
this class of bug (raw FFT coefficients at two resolutions differing by exactly `(192/48)^3 = 64`).

- **Pass:** `M_l(k) -> 1` as `k -> 0` to within `1e-6`; `M_fine = 1` identically; `M_l` decreases
  monotonically toward each level's own Nyquist.
- **Fail:** a constant offset that is a power of `F` is a normalization convention error in `S`/`S^T`.
  Fix before anything else — every downstream number depends on it.

### P1b — alias leakage / stopband (blocking)

Measure `A_l(k) = max_G |<k+G|L_l|k>| / |<k|L_l|k>|` per level.

- **Pass:** `A_l(k) < 1e-3` for `k <= 0.3`, `< 1e-2` for `0.3 < k <= 0.6`. (Equivalently >=60 dB
  stopband in the tight band.)
- **Fail:** add cascade stages or lengthen the half-band filters. Do **not** proceed to the fit with
  leakage above the diagonal tolerance — the two budgets add (§2.3), so a `1e-3` diagonal fit with
  `1e-2` leakage is a `1e-2` operator, and the fit effort is wasted.

### P2 — LP feasibility and conditioning

- **Pass:** solver status 0 (optimal); `cond` of the scaled design matrix `< 1e6`; effective rank
  equals nominal parameter count; `min Q_diag > 0` over the full BZ; no coefficient exceeding
  `~1e3 * typical`.
- **Fail (status 4 / degenerate):** almost certainly a target that is not boundedly achievable at
  some sample point — check the bounding rows and the worst point's classification before assuming
  infeasibility. That is exactly how the round-8 stage-2 failure presented.

### P3 — the headline number

Joint LP, all three levels, `(e1,e2,e3)` basis, degrees swept.

- **Pass:** meets the graduated budget — `<=1e-3` for `k<=0.3`, `<=1e-2` for `0.3-0.6`, `<=1e-1`
  above — on the **validate** sample, at degrees whose halo cost beats the single-level reference
  (§7).
- **Partial (within a few x):** take the off-ramp gate (P13) and go to Phase 1. Report the factor.
- **Fail (order of magnitude off):** report the worst point's classification and the
  log-residual-vs-degree slope. Those two together say whether it is degree-starved, at a
  representability floor, or hitting a locus the basis cannot reach.

Baselines to beat, both on the record: single-level `e1`-only `1.13-1.20%` at `k<=0.3` (degree
120-160), and the hard-partition three-level `4.767e-3` combined.

### P4 — block-triangular consistency (verification, not fitting)

Restrict the joint solution to the axis ray and compare its residual against a standalone pure-`e1`
minimax fit at the same radial degree.

- **Pass:** comparable (within ~2x). The Newton-identity structure guarantees the axis ray sees only
  pure-`e1` terms, so the joint fit's axis behaviour should be reproducible by an `e1`-only fit.
- **Fail:** the joint LP is trading axis accuracy for bulk accuracy in a way minimax should not
  permit. Check the row scaling and that the designated ray points are actually in the sample.

### P5 — anisotropy floor control (fifth confirmation)

Run the identical joint LP restricted to `e1`-only per level.

- **Pass:** plateaus at `~1.1-1.4%` at `k<=0.3`, i.e. reproduces the established floor.
- **Fail:** if `e1`-only now does *better* than `1.1%`, the floor was never a floor and the whole
  anisotropy story needs revisiting. If it does much worse, the LP setup differs from the SVD recipe
  in some way that needs finding before P3 is trusted.

This is the control that makes P3 interpretable. Run it.

### P6 — convergence-rate measurement

Sweep total degree per level; plot `log(residual)` vs degree per band.

- **Report:** the slope, hence the effective `rho`. Geometric convergence is a straight line;
  algebraic (`~1/n`) convergence curves. Expect algebraic behaviour in the `>0.6` band (branch point)
  and geometric below.
- **Use:** this is how the degree requirement gets *measured* instead of estimated. Both prior
  estimates (arc-share, branch-point exponent) agreed on `p~120-200` for single-level and one
  measurement confirmed it; there is no comparable estimate for the three-tier joint fit, so measure
  it rather than predict it.

### P7 — box-size independence (correctness, not accuracy)

Fit once with continuum sampling. Then evaluate the resulting symbol residual on explicit grids at
`RES = 256, 512, 1024` at the **same** `dx`.

- **Pass:** the residual is identical across the three (to sampling resolution), and the coefficients
  do not change at all — they were never fit to a grid.
- **Fail:** something in the pipeline is still touching grid modes. This test exists because
  grid-mode fitting made coefficients `L`-dependent, which is wrong on its face.

### P8 — halo repricing (see §7)

Report measured degrees, resulting halo, and bytes per chunk against the single-level reference.

### P9 — train/validate gap

- **Pass:** validate residual `<= 1.5x` train residual.
- **Fail:** under-sampled — increase node counts. A large gap with a small train residual is the
  exact-interpolation trap.

### P10 — full-grid safeguards

Both permanent safeguards, on every result: full-grid `min`/`max Q_diag`, and the §3 assertion that
every evaluation point is covered by an accuracy or bounding row.

### P11 — catastrophic cancellation across levels

The joint LP may find a solution where levels have large, cancelling contributions. Mathematically
fine, numerically dangerous in the deployed operator.

- **Pass:** `max_k max_l |M_l Q_l| / |Q_diag| < ~3`.
- **Fail:** add an L1 or L-infinity penalty on per-level contribution magnitude to the LP (still an
  LP) and re-solve. Do not deploy a fit that fails this even if P3 passes.

This also **derives** completeness rather than imposing it: if `sum_l M_l Q_l` reproduces the target
with `O(1)` per-level contributions, the band split is doing what windows were supposed to enforce.

### P12 — deployed-operator equivalence (the test that catches implementation bugs)

Build the actual real-space stencil operators from the fitted coefficients. Apply to a random field.
Compare the measured symbol against the fitted symbol.

- **Pass:** agreement to `1e-12` relative on the diagonal.
- **Fail:** a sign, index, axis-ordering, or restriction/prolongation error. This is the class of bug
  that produced the axis-reversal and CIC-reconstruction failures in earlier sessions, and no amount
  of symbol-space fitting can detect it.

Also assert here: `Q` symmetric to `1e-14` (random-vector inner-product test) on the **full** operator
including all three levels, and restriction/prolongation adjoint per stage and end-to-end.

### P13 — the off-ramp gate, quantified

If P3 lands within a few times the budget, replace the L-infinity gate with a defensible alternative
rather than continuing to chase a measure-zero locus (the axis ray is ~6 modes per shell, `~1e-3` of
the mode budget).

- **Mode-weighted percentile** (99th) and **RMS** of `eps(k) = Q_diag^-1/P_target - 1`.
- **`l=2` projection per shell:** must be zero to machine precision. This is a *code correctness*
  check — the octahedral group has no `l=2` invariant, so a nonzero value means the residual
  computation is wrong.
- **`l=4` (Kubic harmonic `K_4`) amplitude per shell:** the physical number. Compare against the
  survey's hexadecapole error budget.
- **Caveat to state, not bury:** the no-`l=2` result holds at linear order in the residual. Nonlinear
  mode coupling through the forward model can generate a quadrupole at second order in `eps`. If
  `eps` is at the percent level in the tight band this is `~1e-4` and irrelevant; if the off-ramp is
  taken with `eps` at several percent, estimate it.
- **Posterior-sensitivity test** (the justification for the loose high-`k` tolerance): at `64^3`,
  inject a smooth `2%` `P_eff` error above `k=0.3` into the FFT-diagonal prior and measure the bias
  on recovered IC power at `k<0.1`. Below MC error means the tolerance is earned and quotable as the
  prior's systematic, exactly as `u*cot(u)` is quoted for the force.

### P14 — statistical homogeneity (new; the off-diagonal budget)

Alias leakage makes `Q` non-translation-invariant at fine-cell resolution, so the implied field
statistics can depend on position modulo `dx_coarse`. For a cosmological prior that is a mesh imprint.

- Draw ~100 realizations at a small resolution. Bin cells by their position **within a coarse cell**
  (`F^3` classes). Compare per-class variance.
- **Pass:** class-to-class variance spread consistent with sampling noise (`sqrt(2/N)`).
- **Fail:** P1b's stopband is insufficient in practice regardless of what the symbol-space bound
  said. Add cascade stages.

This test has never been run in any form and it measures an error the diagonal budget structurally
cannot express.

---

## 7. Halo repricing

The round-6 `582 MB` / `755 MB` numbers were taken with `d_radial` pushed to 80-120 chasing floors
that degree cannot fix; the round-7 `110 MB` estimate assumed fixes whose effect is unmeasured. Both
are provisional. Reprice from the measurement.

Formula, per level: halo `= d_l` cells at that level's own resolution; chunk face `A_l = 512/F_l`
cells; bytes `= 6 * A_l^2 * d_l * 4` (float32) exchanged per gradient evaluation.

| level | `A_l` | bytes per unit degree |
|---|---|---|
| fine | 512 | 6.29 MB |
| medium | 256 | 1.57 MB |
| coarse | 128 | 0.39 MB |

**Reference to beat:** single-level `e1`-only at degree 120 = `755 MB`/chunk, which itself never met
`1e-3`.

Report the total against that, plus the cascade restriction cost (~34 MB in 5 rounds, per
`LOCAL_PRIOR_IMPLEMENTATION.md` §2.7 — recompute for 4 stages if `F=4` is the deepest level) and the
`16.4 MB` allreduce for the sub-`k_split` block.

**Note the asymmetry the table makes obvious:** degree is ~16x cheaper at the coarse level than the
fine one. So the LP should be *allowed* to spend degree where it is cheap — consider per-level degree
caps reflecting the byte cost rather than a uniform degree, and report the cost-optimal allocation
found. That is a small change to the sweep and it is the actual optimization the three-tier
architecture exists to enable.

**Alternative tier configuration, if `F in {1,2,4}` does not reach the budget:** `F in {1,4,16}`
gives each level a wider `lambda` range per unit degree (`eps = 1/16` per factor-4 step vs `1/4` per
factor-2 step), which the `sqrt(1/eps)` law says cuts degree per level further. It also worsens each
level's anisotropy exposure (the coarsening trade-off — the radial win and the angular loss are the
same lever), which the `(e1,e2,e3)` basis is there to absorb. Try it as a second configuration if the
first falls short; do not assume either way.

---

## 8. Decision rule

Run P1, P1b first — they are blocking and cheap. Then P2, P3, P5, P9, P10, P11 as one sweep. Then
P4, P6, P7, P8.

- **P3 passes the graduated budget, P11 and P14 clean:** Phase 0 closes. Fit the production
  coefficients, freeze them, promote the fitter and its diagnostics into `tests/`, and start Phase 1
  (§4 of `LOCAL_PRIOR_IMPLEMENTATION.md`).
- **P3 within a few x:** take P13's gate, record the factor and the `l=4` amplitude, and start
  Phase 1 anyway. The fine level already works, all mechanisms are identified and quantified, and
  `T7` plus the dynamical tests are now more informative per hour than further symbol-fit refinement.
- **P3 an order of magnitude off, with P5 confirming the `e1` floor and P6 showing algebraic
  convergence in the tight band:** that is a genuine representability result for local operators of
  this form. Report it as such — it is a publishable negative and it redirects the design toward the
  `F in {1,4,16}` configuration or a fourth tier, not toward more fitting.
- **Any of P1, P1b, P7, P12 fails:** stop and fix. Those are correctness, not accuracy, and every
  accuracy number downstream of a broken one is meaningless.

---

## 9. What to write up

Per phase, in this repo's established style. Specifically:

- The measured `M_l(k)` and `A_l(k)` curves, with any normalization surprise.
- The P3 table, per band, train and validate, with `cond`/rank beside every number.
- The log-residual-vs-degree plot and the extracted effective `rho` per band.
- The P5 control result — whether the `e1` floor reproduced.
- The halo repricing against `755 MB`, including the cost-optimal per-level degree allocation.
- P11 and P14 results, since both measure things no previous round measured at all.
- Whichever gate was ultimately used (graduated L-infinity or P13's percentile + `l=4`), with the
  justification, so the prior's error budget is quotable downstream.

Update `CLAUDE.md` with: §3's standing rule; the corrected stopband requirement (>=60 dB, not 30-40);
the two-budget framing (diagonal fit residual **and** alias leakage); the retirement list in §1 so
nothing here gets rebuilt; and the four established results in §0 with their confirmation counts.

**On the eight rounds that produced this spec:** most of the retractions traced to specification
errors in the brief, not to execution errors in the implementation. The durable outputs are the four
established mechanisms in §0 and the conditioning discipline that caught five separate fitter bugs.
Both belong in `CLAUDE.md` regardless of where the residual finally lands, because they generalize
well beyond this operator.


---

<!-- ORIGINAL FILE: NEXT_STEPS_2LPT_AND_SAMPLER.md -->
# ORIGINAL FILE: `NEXT_STEPS_2LPT_AND_SAMPLER.md`

# Next Steps: Local 2LPT, and the Sampler Premise Experiment

**Companion to `LOCAL_PRIOR_IMPLEMENTATION.md` and `LOCAL_PRIOR_PHASE0_CLOSURE.md`.**
Phase 0 is closed via the P13 off-ramp. This document specifies the two things to build next, in
order, plus three cheap follow-ups that were deferred with a reason.

**Read this first:** Task A (local 2LPT) has **no dependency on the prior work at all**. Task B
tests the premise the entire local-prior programme rests on, and needs only the existing FFT prior.
Neither task is blocked by the tight band's `38.6x`, and both are more informative per hour than a
tenth round of symbol fitting.

---

## 0. Two settled results the closure round did not compute

### 0.1 The halo repricing — do this arithmetic before anything else, it changes the framing

Degree is now settled at 8 per level, so §7 of the closure spec can be evaluated. Bytes per chunk
per prior-gradient evaluation, `6 * A_l^2 * d_l * 4 B` at float32:

| component | bytes/chunk | support (Mpc/h) |
|---|---|---|
| polynomial, fine (`A=512, d=8`) | 50.3 MB | 15.6 |
| polynomial, medium (`A=256, d=8`) | 12.6 MB | 31.3 |
| polynomial, coarse (`A=128, d=8`) | 3.1 MB | 62.5 |
| **polynomial total** | **66.0 MB** | **62.5** |
| restriction, medium (`hw=12` on fine) | 75.5 MB | 23.4 |
| restriction, coarse (`hw=56` on fine, single-stage) | 352.3 MB | 109.4 |
| **total, single-stage restriction** | **493.8 MB** | **109.4** |

Two consequences worth stating plainly, because they reframe the architecture's justification:

**1. The whole prior fits inside the existing dynamical buffer.** Support is 109 Mpc/h against the
~150 Mpc/h particle-vacuum buffer the tiling path already carries. So the prior adds **zero** to the
posterior Jacobian's support union and **zero** to local-update volume. The single-level alternative
at degree 150 would need 293 Mpc/h — nearly double the buffer, inflating local-update volume by
`(1086/800)^3 = 2.5x` and undercutting the exact economics the prior exists to protect.

**That is the real justification for tiering** — not the `2.4x` effective-parameter measurement,
which is honest but is the weaker argument. Record it that way.

**2. The restriction filter, not the polynomial, is the halo cost.** 352 MB of 494 MB is the coarse
level's single-stage `hw=56` filter. This makes the deferred cascade check (§4.2) the highest-value
cost item, not a footnote.

### 0.2 The `2.4x` finding, read correctly

Joint effective rank 115/201 at `tau=1e-6` versus 48 for the fine block alone. That is a genuine,
useful measurement and it means three tiers buy 2.4x the effective parameters, not 3x — the
small-`k` degeneracy (`s_i^(l) ~ k_i^2 dx_l^2/4`, bracket independent of `l`) eats the difference.

But parameter efficiency was never the reason for tiering. Support budget (§0.1) and per-unit-degree
byte cost (16x cheaper at coarse than fine) are. State the `2.4x` as a caveat on one argument, not
on the architecture.

---

## 1. Task A — Local 2LPT

### 1.1 Why this is the highest-value item in the programme

The tiling path currently computes `phi_2lpt_full` on the full super-box: a global scatter plus an
FFT-Poisson solve. It is the **last global operation in the forward model**. Everything else — the
dynamics, the gradients, the adjoints — is already nearest-neighbour.

**Be accurate about what this buys.** It is not a speedup at current scale: the ghost potential is
already cached, so its per-step cost is amortized. It is an **enabler at target scale**:

- a `5120^3` FFT is the thing you cannot do on a chunk-decomposed machine without an all-to-all;
- chunks become independently initializable — the full super-box field is never materialized;
- memory: a `5120^3` float32 field is 537 GB, which never needs to exist.

### 1.2 The construction

2LPT has three ingredients, and only two of them are nonlocal:

```
(1)  laplacian(phi1) = delta_ini                                   <- Poisson solve
(2)  S2 = sum_{i<j} [ phi1_,ii * phi1_,jj  -  (phi1_,ij)^2 ]       <- POINTWISE, 2-cell halo
(3)  laplacian(phi2) = S2                                          <- Poisson solve
```

Ingredient (2) is already completely local — a pointwise product of second derivatives. The FFT in a
standard 2LPT code is not there because 2LPT is nonlocal; it is there because inverting the Laplacian
on a periodic box is easiest that way.

**Critical: do not derive the sign, normalization, or growth-factor conventions from a textbook.**
Read DISCO-DJ's own 2LPT implementation and match its convention exactly — including where the
`-3/7` factor sits, whether `phi1` is sourced by `delta` at `z=0` or at `z_init`, and the `D_1`/`D_2`
definitions. The validation gate is agreement with DISCO-DJ's own output, so a convention mismatch
costs a session and produces a confusing near-miss rather than a clean failure.

### 1.3 The one real subtlety: Poisson is not hyperbolic, and 1/r is not exponential

This must be handled correctly or the whole task fails quietly.

`run_no_split`'s locality comes from **finite propagation speed over one BullFrog step** — the domain
of dependence is bounded by `cs * delta_eta`. A *static* Poisson solve has no such bound: the Green's
function decays as `1/r`. **Local relaxation alone cannot produce `phi1` to the required accuracy in
a chunk.** Do not assume the dynamics' locality argument transfers; it does not.

The correct construction is a band split, mirroring `kernelsplit`:

```
delta_ini  =  delta_coarse  +  delta_resid          (delta_coarse = low-pass, k < k_split)

phi1  =  phi1_coarse  +  phi1_resid
         |                |
         | exact, on the  | local relaxation, sourced by delta_resid
         | small          | (high-pass, so its Green's-function response is
         | replicated     | effectively screened -- the standard Ewald/PM
         | coarse mesh    | split argument, and it IS bounded-support)
```

Same for `phi2` from `S2`. The high-pass filter is what makes the local channel legitimate; without
it, you are relaxing a `1/r` kernel with a finite budget and the error will not decay from the
boundary.

**Reuse `test_b2_kernelsplit_completeness.py`'s complementary-kernel machinery** (validated to 1e-16)
for the split, applied to the Poisson Green's function rather than the force kernel. This is the same
identity, so completeness is a gate you already have.

**Good news about `S2`:** it depends on *second* derivatives of `phi1`, whose response to a distant
density fluctuation falls as `1/r^3`. So `S2` is dominated by local density and is far more forgiving
than `phi1` itself. Only the displacement `grad(phi1)` (response `1/r^2`) needs real long-range care,
and that is precisely what the coarse channel supplies.

### 1.4 Discretization: match the operators, don't just pick them

Use per-axis second differences `D_ii` that **sum exactly to the Laplacian already in use**. Then

```
sum_i D_ii phi  -  apply_laplacian(phi)  ==  0    to machine precision
```

which is a free, exact gate (G1 below). If your `D_ii` do not satisfy this, `S2`'s trace is
inconsistent with the source and every downstream number is contaminated.

For the mixed terms, use the product of two centred first differences (symbol
`-sin(k_i h) sin(k_j h)/h^2` against continuum `-k_i k_j`, i.e. a bounded `sinc` rolloff with no
divergence). Do **not** reach for a higher-order or DRP-style gradient here as a first move — that is
exactly the mistake the eighteenth session made on the force, where improving one member of an
operator pair without matching the other made the composite worse.

**If G2 shows the `S2` discretization error dominating**, the fix is the same Mehrstellen-style local
correction that gave a 45% reduction on the force: correct each second derivative by a truncated
polynomial in the discrete Laplacian, fit to the exact 3D composite ratio. `composite_ratio_fit.py`
already has this machinery. Follow-up, not a first move.

### 1.5 Gates

Standalone runs, JSON to `$HYPPM_OUT`, k-resolved reporting throughout.

**G1 — trace identity.** `sum_i D_ii phi - apply_laplacian(phi)` to `<1e-14` relative, on random
fields. Blocking; catches operator mismatch immediately.

**G2 — single-chunk periodic 2LPT vs DISCO-DJ spectral.** Same ICs, same white noise, same
conventions. Report `1-r(k)` and `P_ratio(k)` per band for **both** `phi2` and the full displacement
field.
- Pass: `1-r < 1e-4` for `k < 0.1`; report to `k_Nyq`.
- If `P_ratio` shows a smooth deficit growing as `k^2`, that is the `S2` discretization signature
  (§1.4's follow-up applies). If `1-r` is large, it is a convention or index bug, not accuracy.

**G3 — split completeness.** `phi1_coarse + phi1_resid` versus a monolithic FFT `phi1`, interior
agreement `<1e-12`. Sweep `k_split` and confirm insensitivity — if the answer depends on `k_split`,
the split is not complete.

**G4 — two-chunk seam.** Interior (beyond the halo) `max|local - monolithic| / RMS < 1e-12`. Report
the residual **profile versus distance from the seam**, not just the scalar: flat means an index
error, growing inward means a mean/constant-offset convention error, decaying from the seam is the
expected signature. This project's own history says the profile is the diagnostic.

**G5 — displacement, not just density.** Compare `Psi = -D1 grad(phi1) + D2 grad(phi2)` directly.
The density is what gets deposited; the displacement is what the forward model actually consumes, and
a `grad` error can hide in a density comparison.

**G6 — end-to-end dynamical.** Full 6-step forward model from local-2LPT ICs versus FFT-2LPT ICs,
same seed. Report `1-r` and `P_ratio` on the final field per band. **This is the number that
matters**; G2 is a component check.

**G7 — cost and memory.** Measure bytes moved, peak memory, and wall time for local versus FFT 2LPT
at `res_super = 256` and `512`. Report the extrapolation to `5120^3` explicitly, since the case for
this task is a target-scale argument.

### 1.6 Scope note

Build this in `investigations/local_2lpt.py` + `local_2lpt_gates.py`. Do not touch `hyppm/`. Promote
only after G1-G6 pass and the user signs off, on the same path `test_b2`/`test_e3`/`test_e4` took.

---

## 2. Task B — The sampler premise experiment

### 2.1 Why this comes before any more prior work

The local prior's entire value is the local-proposal case. Its cost model assumes local block updates
are a viable sampler. **That assumption has never been tested, and there is a well-known reason to
doubt it:** local block updates mix long-wavelength modes badly, with integrated autocorrelation time
scaling as `(L_T/L_c)^2`. Cosmology cares most about exactly those modes. This is the classical
motivation for multigrid Monte Carlo.

Also worth being blunt about the alternative case: for **full-field HMC**, a global FFT pair is
roughly 1% of a gradient (~3 TB of network against ~10 PB of memory traffic for forward+adjoint on
`5120^3`). So if full-field HMC is the sampler, the local prior buys essentially nothing and the last
nine rounds were insurance.

This experiment decides which world you are in, at `64^3`, in one session, using the **existing FFT
prior throughout**. No local operator required.

### 2.2 Setup

- ICs `64^3`, existing forward model, `N_p = 6`.
- Likelihood: Gaussian on the final density with a realistic noise level (and a second run at a
  much lower noise level, since the mixing problem gets worse as the data constrain more modes).
- Prior: FFT-diagonal, exact. Same prior in every arm — this experiment is about the *sampler*, not
  the operator.

Three arms:

| arm | sampler | what it tests |
|---|---|---|
| **R** | full-field HMC | reference: cost per effective sample, correct posterior |
| **L** | block updates on `4^3 = 64` local blocks (block-HMC or block-Gibbs) | the premise the local prior rests on |
| **M** | multigrid MC: alternate global coarse-level updates with local fine-level updates | the fallback, and the better story |

### 2.3 What to measure

- **Integrated autocorrelation time `tau_int` per `k`-bin** for the IC field. This is the whole point;
  a single scalar `tau_int` will hide the effect, which is confined to low `k`.
- **Cost per effective sample** per `k`-bin: `tau_int * (cost per iteration)`. Arm L's per-iteration
  cost is genuinely lower, so the comparison must be in these units, not iterations.
- **Posterior agreement**: arms L and M must reproduce arm R's posterior mean and `P(k)` within MC
  error. If they do not, there is a bug or a detailed-balance violation — check before interpreting
  any mixing result.
- **The scaling**: repeat arm L with `2^3` and `4^3` blocks and fit the exponent of
  `tau_int(k -> k_F)` versus `L_T/L_c`. Prediction is 2; measuring it is what makes the result
  transferable to 10 Gpc.

### 2.4 Decision rule

- **Arm L's low-`k` `tau_int` is acceptable** (say within ~3x of arm R per effective sample): the
  local prior is justified as specified. Proceed with Phase 1 as written.
- **Arm L fails, arm M works:** the tiered prior's real role is as the **multigrid MC hierarchy**,
  not as a block-Gibbs enabler. This is a *better* story — the tiering you have built is exactly the
  structure such a sampler needs — but it changes the requirements: the coarse levels must be
  **samplable**, not merely applicable. That means you need `Q_l^{-1/2}` per level, which is a
  different (and in some ways easier, since the meshes are small) problem. Reframe before building.
- **Both L and M fail:** full-field HMC is the sampler, the FFT prior is ~1% of a gradient, and the
  local prior should be shelved. That is a legitimate and valuable outcome — it would redirect effort
  to the forward model, where the `u*cot(u)` systematic (tens of percent above `k ~ 0.18`) is a
  larger error than anything argued about in nine rounds of prior fitting.

### 2.5 A parametrization that both tasks point toward

Worth testing inside arm M: sample **`(delta_coarse, delta_fine_highpass)` jointly** rather than
`delta_fine` alone.

- It removes `R` from the hot path entirely, which per §0.1 is 428 of 494 MB — the dominant halo cost.
- It is the natural parametrization for multigrid MC.
- It composes with Task A's band split, which already produces exactly this decomposition.

So the cost optimization and the sampler fallback point at the same design. If arm M is the answer,
this is very likely the parametrization.

---

## 3. Ordering

Task A and Task B are independent and can run in either order or in parallel. If choosing one: **Task
B first**, because it can invalidate Phase 1 before it is built, and it is cheaper. If Phase 1 is
going ahead regardless, Task A is the more valuable artifact.

---

## 4. Deferred items, each cheap and each with a reason

### 4.1 Rational form instead of polynomial (one afternoon, potentially supersedes nine rounds)

`LOCAL_PRIOR_IMPLEMENTATION.md` §0 rejected the rational/Helmholtz form because it needs a screened
solve per gradient. **That call was probably wrong.**

Polynomial approximation of `x^alpha` on `[eps, 1]` needs degree `~sqrt(1/eps)` — the law derived
twice and measured once, and why `p ~ 150`. **Rational** approximation of the same function needs
degree `~log(1/eps) * log(1/tol)` (Zolotarev). At `eps = 5.1e-4`, `tol = 1e-3`, that is roughly
**7 poles**, plus maybe 10-20 further degrees of freedom for BAO. Call it 20-30 against 150.

Every pathology of the last nine rounds — four incarnations of the sliver geometry, the conditioning
walls, the Runge divergence, the cross-level near-null space — is a consequence of high polynomial
degree. At degree ~10 in a rational form, none of them arise.

The cost is a screened solve per pole, `(lambda - sigma_j)^{-1}`. But your relaxation solver does
exactly this, screened solves are *easier* than Poisson (the screening length `1/sqrt(sigma_j)`
bounds the domain of dependence, so most poles converge in a handful of passes), the poles are
independent hence trivially parallel, and the support per pole is explicitly tunable — which is what
§0.1's support budget demands.

**Spike:** AAA or Zolotarev fit of `1/P_target` as a rational function of `lambda`. Report degree
needed for `1e-3`, the pole distribution, and the implied screening lengths. Two caveats to carry: it
does **not** fix anisotropy (a rational function of `lambda_disc` alone still hits the ~1.3% floor —
you still need `(e1,e2,e3)`), and the per-gradient cost model changes from multiplies to solves, so
it must be measured rather than assumed.

### 4.2 Cascade versus single-stage restriction (highest-value cost item)

`half_width = 56` (113 taps) was measured with `windowed_sinc_kernel(factor=4, ...)` — a single-stage
direct factor-4 filter. Per §0.1 this is 352 of 494 MB.

Two cascaded factor-2 stages, communicating **per stage** at each stage's own resolution:

| | bytes/chunk | support |
|---|---|---|
| single-stage `hw=56` | 352.3 MB | 109.4 Mpc/h |
| cascade, stage 1 (= reuse medium's restriction) | 0 (already paid) | 23.4 |
| cascade, stage 2 (`hw=12` on `256^3`) | 18.9 MB | 46.9 |
| **cascade total (predicted)** | **~19 MB incremental** | **~70 Mpc/h** |

Prediction to test, not a claim: whether two cascaded `hw~12-16` stages reach the coarse level's
`1e-3` leakage requirement. Session 13's "a milder coarsening step helps more than proportionally"
says probably yes. If it does, total prior halo drops from 494 MB to ~160 MB and support from 109 to
70 Mpc/h.

### 4.3 Tier factors `{1,3,9}` versus `{1,2,4}`

Filter taps are driven by the transition band between the tight band's edge (`0.3`) and its first
alias (`2*k_Nyq(level) - 0.3`). At `F=4`, `k_Nyq = 0.402`, so the transition is `0.3 -> 0.504` —
narrow, because the band edge crowds the level's Nyquist. At `F=3`, `k_Nyq = 0.536` and the transition
becomes `0.3 -> 0.772`, roughly **2.3x fewer taps** by the Kaiser estimate.

Tier factors were chosen for self-consistency (band edge below Nyquist). The *margin* turns out to
dominate filter cost. One line in the sweep.

---

## 5. Reporting

Per task, in the established style. Specifically:

- **§0.1's repricing table**, as the settled cost of the degree-8 fit, with the support-budget
  conclusion stated explicitly. This supersedes the round-6 `582/755 MB` and round-7 `110 MB`
  numbers, both of which remain withdrawn.
- **Task A:** G1-G7 results; the `k_split` insensitivity sweep; the seam residual *profile*; the
  target-scale extrapolation from G7. If the `S2` discretization error dominates, say so and quote
  its `k`-dependence rather than folding it into a scalar.
- **Task B:** `tau_int(k)` curves for all three arms, cost per effective sample per `k`-bin, the
  fitted `(L_T/L_c)` exponent, and the posterior-agreement check. **State which of §2.4's three
  worlds the measurement puts you in** — that is the deliverable, not the curves.
- **Any deferred item attempted:** the rational-form degree and pole distribution is the single
  number most likely to change the design.

Update `CLAUDE.md` with: the support-budget framing from §0.1 (the prior fits inside the dynamical
buffer, which is *why* tiering is justified); the corrected reading of the `2.4x` finding; the
Poisson-is-not-hyperbolic caveat from §1.3, which is a general trap and not specific to 2LPT; and
whichever of §2.4's worlds Task B establishes.
