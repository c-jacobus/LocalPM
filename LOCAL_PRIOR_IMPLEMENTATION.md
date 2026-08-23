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
