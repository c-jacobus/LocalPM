# HYP-PM Trial 1 — Hyperbolic Residual Solver on DISCO-DJ

**Target:** single-GPU trial on Stanford Sherlock. ΛCDM only.
**Question:** does a strictly local, explicitly time-stepped hyperbolic solver reproduce the FFT Poisson force accurately enough, at a competitive cost, when the long-range force is supplied analytically?

---

## 0. Scope

### In scope
- Static, regular, periodic Cartesian mesh.
- Split force: analytic 2LPT long-range + hyperbolic residual.
- BullFrog particle integration (unmodified weights).
- CIC deposition.
- Single GPU, ΛCDM, `float64` for gates, `float32` for timing.

### Explicitly out of scope
Do **not** implement any of these in Trial 1. They are downstream and will destroy the schedule if they leak in.

- Moving / deformed mesh, metric construction, mesh limiters.
- Dynamic dark energy, interacting dark energy, any second field.
- Lightcone output, causal chunking, memory retirement.
- Multi-GPU, halo exchange, temporal blocking.
- NUFFT deposition (`method="nufftpm"`) — structurally incompatible, see §1.
- Full reverse-mode adjoint. Gate D tests reversibility numerically; it does not build the adjoint.

---

## 1. Design decisions and why

**Static mesh, not moving mesh.** On a uniform mesh the discrete Laplacian is the standard 7-point stencil, which is symmetric negative-semidefinite with a one-dimensional null space spanned by the constant mode (Horowitz 2026, §2.1). The single largest risk in the original hyperbolic design — an indefinite anisotropic operator, for which explicit leapfrog has *no* stable timestep — is eliminated by construction. The moving mesh also buys nothing at the target resolution: its measured advantage lives at k = 3–8 h/Mpc, far above anything a Gpc-scale run resolves.

**Split force is mandatory, not optional.** BullFrog's weight derivation assumes an exact instantaneous elliptic relation, `∇·A|_x_mis = −δ(x_mis)` (Rampf, List & Hahn 2025, Eq. 4.9). A retarded solver instead gives `∇·A = −δ + c_s⁻² ∂²_η φ`. In Fourier space that multiplies `A_k` by `(1 − ω²/c_s²k²)⁻¹`, which is **k-dependent** and therefore cannot be absorbed into the scalar weight β. Worse, the linear (∝D) and second-order (∝D²) terms receive different corrections, so `α + β = 1` — ZA consistency — breaks, not just the 2LPT match.

The fix is in their Eq. 3.13: the perturbative force is
```
A^2LPT = −D ∇_q φ_ini + (E − D²) ∇_q⁻¹ μ₂ + h.o.t.
```
Both spatial kernels are **time-independent**. Store them per particle, evaluate analytically at any D with two scalar multiplies. The hyperbolic solver then supplies only the h.o.t., which BullFrog explicitly does not match.

**CIC, not NUFFT.** NUFFT is a global spectral operation (spread → uniform FFT → deconvolve). It is more FFT work, not less, and has no local formulation. Use `method="pm"`.

---

## 2. Environment (Sherlock)

Verify rather than assume — module names and partitions change.

```bash
# storage: code in $GROUP_HOME, outputs in $SCRATCH (purged, so don't leave gates there)
cd $GROUP_HOME && mkdir -p hyppm && cd hyppm

sinfo -s                      # confirm partition names available to you
ml spider cuda                # confirm CUDA versions
ml spider nodejs              # for Claude Code; else install node via nvm to $GROUP_HOME
```

**Interactive dev session** (do not build on the login node):
```bash
sh_dev -g 1 -t 4:00:00        # or: salloc -p <partition> --gres=gpu:1 -t 4:00:00 -c 8 --mem=64G
```

**Python env.** Use the JAX pip CUDA wheels rather than a system CUDA module — they bundle their own CUDA libs and avoid Lmod/driver version mismatch, which is the single most common failure on Sherlock.

```bash
ml load python/3.12            # verify version with ml spider python
python -m venv $GROUP_HOME/hyppm/venv
source $GROUP_HOME/hyppm/venv/bin/activate
pip install --upgrade pip
pip install --upgrade "jax[cuda12]"
python -c "import jax; print(jax.devices())"     # must show a CudaDevice
```

**Environment variables** for the SLURM script and interactive sessions:
```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false      # easier memory debugging
export JAX_ENABLE_X64=1                         # gates A–D require float64
export HYPPM_OUT=$SCRATCH/hyppm_runs
```

**Claude Code.** Confirm outbound network from the compute node before relying on it:
```bash
curl -sSf -o /dev/null -w '%{http_code}\n' https://api.anthropic.com
```
If compute nodes are firewalled, run Claude Code in a login-node session and submit batch jobs from it rather than running it inside the allocation.

---

## 3. What to take from DISCO-DJ

```bash
git clone https://github.com/cosmo-sims/DISCO-DJ.git
pip install -e ./DISCO-DJ
```

Use these components unmodified:

| Component | Purpose |
|---|---|
| BullFrog integrator | Particle KDK/DKD and the (α, β) weights. Weights are **global scalars per step** — no modification needed. |
| CIC deposition + force interpolation | Custom autodiff routines for gridding and force assignment. |
| nLPT recursion relations | Source of `∇_q φ_ini` and `∇_q⁻¹ μ₂`. |
| FFT Poisson solve | **Reference implementation.** Gates C and E compare against it. |
| Einstein–Boltzmann interface (DISCO-EB) | Initial power spectrum. |

**Extracting the two kernels.** DISCO-DJ produces `Ψ⁽¹⁾` and `Ψ⁽²⁾`. Since `Ψ⁽¹⁾ = −D ∇_q φ_ini` and `Ψ⁽²⁾ = E ∇_q⁻¹ μ₂`, recover the kernels by dividing out the growth factors at any convenient D:
```
grad_phi_ini    = −Psi1 / D
grad_inv_mu2    =  Psi2 / E
```
Compute once at t_i, store per particle. Cost: 6 float32 per particle = 400 MB at 256³. Fits comfortably on one A100.

---

## 4. Modules to write

```
hyppm/
├── DESIGN.md            # this file
├── CLAUDE.md            # see §7
├── hyppm/
│   ├── operators.py     # graph Laplacian, spectrum checks
│   ├── hyperbolic.py    # (φ, ∂_η φ) state + damped leapfrog
│   ├── forcesplit.py    # A = A^2LPT(q,D) + A^hyp
│   ├── driver.py        # BullFrog loop with subcycled field solve
│   └── diagnostics.py   # P(k), r(k), T(k), growth extraction
├── tests/
│   ├── test_a_spectrum.py
│   ├── test_b_ksplit.py
│   ├── test_c_bullfrog.py
│   ├── test_d_reversibility.py
│   └── test_e_crosscorr.py
└── slurm/
    └── gate.sbatch
```

### `operators.py`
Build `L` matrix-free as a 7-point stencil with periodic wrap. Also expose a dense assembly path restricted to N ≤ 16³ purely so Gate A can compute the spectrum explicitly. Provide `lambda_max(dx)` returning the analytic `12/dx²`.

### `hyperbolic.py`
State: `(phi, phi_dot)` or equivalently `(phi_m, phi_mminus1)`. One function:
```python
def step(phi, phi_prev, delta_res, dx, deta, cs, tau) -> (phi_next, phi)
```
Pure, no side effects, `jit`-able, `scan`-able. Must be bit-reversible: provide `step_inverse` and test it in Gate D.

### `forcesplit.py`
Given particle positions and D, return total acceleration. Residual source by explicit subtraction (COLA-standard, unambiguous, costs one extra deposit per step):
```
δ_actual  = CIC(x_particles)
δ_2LPT    = CIC(q + Ψ^2LPT(q, D))
δ_res     = δ_actual − δ_2LPT
```

### `driver.py`
Outer loop over BullFrog steps, inner loop over `m` field substeps. Uses `lax.scan` on the inner loop. **`m` varies through the run** — see §5.

---

## 5. Numerical specification

Work in comoving units, conformal time η in h⁻¹Mpc, c = 1. Use DISCO-DJ's normalisation `∇²φ = δ`, `A = −∇φ`.

**Field equation (damped / telegraph form):**
```
∂²_η φ + τ ∂_η φ = c_s² (∇²φ − δ_res)
```
Steady state recovers `∇²φ = δ_res`.

**Discrete update:**
```
φ^{m+1} = [ 2φ^m − (1 − τΔη/2) φ^{m−1} + c_s² Δη² (L φ^m − δ_res^m) ] / (1 + τΔη/2)
```

**CFL.** For the 3D 7-point stencil `λ_max(L) = 12/Δx²`; stability requires `c_s²Δη²λ_max ≤ 4`, i.e.
```
Δη ≤ Δx / (√3 · c_s)
```
Use a safety factor of 0.9.

**Damping.** Default `τ = 2 c_s k_split` (critical damping of the slowest residual mode). Expose `τ = 0` as an ablation — Gate B should show visible ringing without it.

**Zero mode.** Project the mean out of `δ_res` every field step. Otherwise `∂²_η ⟨φ⟩ = −c_s²⟨δ_res⟩` integrates up as η².

**Initialisation.** `φ⁰` needs one accurate quasi-static solve or the run launches a full-amplitude transient. Use a single FFT solve at t_i only (Horowitz does the same for warm-start MG). Set `φ^{−1} = φ⁰`.

**Clock mismatch.** BullFrog steps uniformly in D; the CFL is uniform in η. With D ∝ a and η ∝ a^½, the subcycle ratio runs roughly 70 → 15 over the run for N_p = 6. Compute `m_n` per BullFrog step and round to an integer; assert `m_n ≥ 4` and fail loudly otherwise.

**Fiducial configuration for gates B–E:**

| Parameter | Value | Rationale |
|---|---|---|
| N | 256³ | fits one A100, runs in minutes |
| L_box | 1000 h⁻¹Mpc | spans k = 0.006 → 0.8, brackets predicted k_split |
| z_init | 49 | standard |
| c_s | c/30 | design point; scan c/10, c/30, c/100 in Gate B |
| N_p (BullFrog) | 6, 10, 20 | 6 is DISCO-DJ's quoted operating point |
| N_φ | ~130 | from CFL at Δx = 3.9 h⁻¹Mpc |

---

## 6. Test ladder

Run in order. Each gate has a kill condition. Do not proceed past a failed gate.

### Gate A — operator spectrum · ~2 hours
Assemble `L` densely at 8³ and 16³. Assert `‖L − Lᵀ‖_∞ < 1e-12` and `max λ(L) ≤ 1e-12`. Verify `λ_min ≈ −12/Δx²`.

**Expected: passes trivially.** This gate exists to catch an indexing or wrap bug, not because the mathematics is in doubt. If it fails, the stencil is wrong.

### Gate B — retardation error and k_split · ~1 day · **THE DECIDING GATE**
Run *unsplit* hyperbolic (no analytic long-range) from linear-amplitude ICs. Measure the transfer function `T(k) = √(P_hyp/P_lin)` at a = 1 against the exact linear growth.

- **Predicted:** fractional growth error ≈ `(ℋ/(c_s k))²`. For c_s = c/30 this gives ~1 at k = 0.01, ~10⁻² at k = 0.1, ~10⁻³ at k = 0.3.
- **Define:** `k_split` = the k at which the error crosses 1%.
- **PASS:** measured error follows the predicted functional form within 20% over a decade in k, *and* `k_split ≤ 0.15 h/Mpc` at c_s = c/30, *and* `k_split ∝ 1/c_s` across the c_s scan.
- **KILL:** `k_split > 0.5 h/Mpc`. That would mean the analytic long-range term must cover essentially the whole resolved range and the residual channel is empty — the hyperbolic solver would have nothing to do.

This one number determines the entire downstream architecture. Everything in the program rests on the assumption that a cheap analytic/coarse long-range term plus a local residual solver covers the full range.

### Gate C — split-force BullFrog consistency · ~2 days
At z = 16 (single-stream, LPT still converging), compare the displacement field from split-force BullFrog against DISCO-DJ's 3LPT and 4LPT, replicating the structure of Rampf et al. Figure 4.

- **PASS:** residual sits at 3LPT order and is within 2× of unsplit BullFrog's residual at matched steps.
- **KILL:** the residual acquires a visible **2LPT-order component**. That is the signature of broken ZA consistency (it is exactly how FastPM's residual differs from BullFrog's in their Figure 4), and it would mean the split has damaged the weight matching.

### Gate D — reversibility · ~1 day
Forward N_p steps, then reverse using `step_inverse` and the inverted BullFrog kick
`v_n = (v_{n+1} − β D⁻¹_{n+1/2} A(x_{n+1/2})) / α`.
Measure `‖x_recovered − x_0‖ / ‖x_0‖`.

- **Predicted amplification:** `∏|α_n|⁻¹`. From the EdS weights α = −5/7, 0.29, 0.53, 0.64, 0.70, 0.76 → … → 1, the product scales as ~N_p^{3/2}, giving ~15–30 for six steps.
- **PASS:** < 1e-10 in float64, and the measured amplification within 3× of `∏|α_n|⁻¹`.

### Gate E — field-level accuracy · ~2 days
Full run to z = 0 at 256³. Compare against unsplit FFT BullFrog at matched N_p.

- **PASS:** `1 − r(k) < 1e-3` for k < k_split; `1 − r(k) < 1e-2` at k_Nyq/2; transfer function `P/P_FFT` within 1% for k < k_split.
- Report r(k), not just P(k). P(k) agreement is cheap and says nothing about phase accuracy, which is what field-level inference depends on.

### Benchmark — cost model calibration · ~half day
Not a gate, but the numbers that decide whether any of this is worth building. On one A100 at 256³ and 512³, measure milliseconds per:
1. one 7-point SpMV pass
2. CIC deposit + force interpolate for N_p = N_cells
3. one FFT Poisson solve (4 transforms) via DISCO-DJ

Report the ratios `C_CIC/C_SpMV` and `C_FFT/C_SpMV`. My working cost model assumes 10 and 60 respectively; both are guesses. If `C_CIC/C_SpMV` comes out **larger** than 10, the subcycling argument gets stronger and break-even moves to coarser resolution.

---

## 7. `CLAUDE.md` contents

Put this in the repo root so Claude Code has standing context:

```markdown
# HYP-PM

Hyperbolic residual gravity solver built on DISCO-DJ. See DESIGN.md for full spec.

## Non-negotiables
- Static regular mesh only. Never add mesh deformation, metrics, or limiters.
- Force is always split: analytic 2LPT long-range + hyperbolic residual.
  Never feed BullFrog an unsplit retarded force (breaks ZA consistency).
- CIC deposition only. Never use NUFFT — it is a global spectral op.
- No dark energy, no second field, no lightcone, no multi-GPU in Trial 1.
- Field solver must stay bit-reversible: every `step` needs a `step_inverse`.

## Conventions
- Comoving units, conformal time η in h⁻¹Mpc, c = 1, DISCO-DJ normalisation ∇²φ = δ.
- float64 for gates (JAX_ENABLE_X64=1), float32 only for timing benchmarks.
- Field solver functions are pure and jit/scan-able. No global state.
- Outputs go to $HYPPM_OUT. Gate results are committed as JSON, not left on $SCRATCH.

## Workflow
- Never run compute on the login node. Use sh_dev or sbatch slurm/gate.sbatch.
- Each gate is a standalone pytest that writes a JSON result file.
- Do not start a gate until the previous one has a committed PASS.
```

---

## 8. Schedule and kill criteria

| Week | Work |
|---|---|
| 1 | Environment, DISCO-DJ install, kernel extraction, Gate A |
| 2 | Gate B (the deciding measurement) + c_s scan |
| 3 | Gate C |
| 4 | Gates D, E, benchmark |

**Stop the program if:** Gate B gives `k_split > 0.5 h/Mpc`, or Gate C shows a 2LPT-order residual.

**Reduce scope to a solver-comparison note if:** Gate E passes but the benchmark shows `C_FFT/C_SpMV < 20`. That would mean the FFT is cheap enough on this hardware that the local solver cannot win on cost, and the case has to rest entirely on architecture (non-periodic domains, causal chunking) rather than speed.

**Proceed to Trial 2 if:** all gates pass. Trial 2 is multi-GPU with temporal blocking, and its first measurement is per-halo-exchange latency versus halo width — which is the number that decides whether the causal-chunking architecture is viable at scale.
