# Fused-jit per-step attempt at RES_SUB_CORE=512 -- result

## What was built

`investigations/lightcone_run_chunk_512_fused.py`, self-contained (does not import from or modify
the concurrently-edited `lightcone_run_chunk_512_fp32.py` / `lightcone_extract_512.py`). Fuses the
ENTIRE per-BullFrog-step body -- `scatter()` for `delta_actual`, the full-super-box 2LPT ghost-phi
computation (`scatter` + `fft_poisson_solve`), the warmstart+substep `jax.lax.scan`, the
gather-kick-drift (3x `gather()`), and the particle-inflow BC -- into ONE `jax.jit`-compiled
function (`fused_step_fp32`), with `res_local`/`n_part_local`/`boxsize_local`/`chunk_size_local`/
`n_part_full`/`res_super`/`boxsize_super`/`chunk_size_full`/`m_n_val`/`extra`/`apply_inflow` as
`static_argnames` (everything else -- arrays and scalar floats -- passed as regular traced args, so
only `m_n_val`/`extra` changing per step triggers recompilation, not the arrays). A second variant,
`fused_step_fp32_donated`, is identical but adds `donate_argnums=(0,1,2,3)` on `(x, pi, phi,
phi_prev)`, safe because the caller (`run_chunk_512_fused`) never reads the pre-call values of
those four arrays again after reassigning them to the step's outputs.

An `unfused_step_reference` function (duplicating, not importing, the same math as
`lightcone_run_chunk_512_fp32.py`'s own per-step body -- 3 separately-jitted sub-pieces + an eager
scatter + an eager scan, matching that file's structure exactly) exists purely for correctness
verification.

## Correctness verification -- PASSED

`verify_fused_step_correctness()` (run via `python3 lightcone_run_chunk_512_fused.py verify`) builds
tiny synthetic inputs (res_local=16, res_super=32, random positions/momenta/fields) and compares
`fused_step_fp32` against `unfused_step_reference` on IDENTICAL inputs, for both
`apply_inflow=True` and `apply_inflow=False`.

Result: worst relative error **9.3e-8** (`apply_inflow=True`) and **7.0e-8** (`apply_inflow=False`)
across `(x1, pi1, phi, phi_prev)` -- float32 machine-precision agreement, no logic discrepancy.
`x1` matched to `0.0` exactly in both cases; `phi`/`phi_prev`/`pi1` differed only at the ~1e-7-1e-8
relative level expected from floating-point operation reordering under a different XLA fusion
graph. **The fusion refactor is numerically a pure no-op**, as intended.

## Memory result at buffer_mpc=100, shell_width=1 (inflow BC on) -- FAILED, and WORSE than baseline

Plain `fused_step_fp32` (no donation): **`RESOURCE_EXHAUSTED: Failed to allocate request for
7.15GiB`** at the very first fused step call (after a 66.7s IC load/extract; `n_part_local=
231,475,544`, `n_part_full=331,373,888` -- matching the already-documented buffer=100 sizing
exactly). This is the SAME failure point in kind as the already-documented unfused baseline
(5.17GiB short at this same buffer width) but the shortfall GREW to 7.15GiB rather than shrinking.

XLA's own log makes the mechanism explicit:
```
E gpu_hlo_schedule.cc:815  The byte size of input/output arguments (35308504824) exceeds the
  base limit (33923845324). This indicates an error in the calculation!
W hlo_rematerialization.cc:3204  Can't reduce memory use below 6.90GiB (7407217440 bytes) by
  rematerialization; only reduced to 17.90GiB (19221581294 bytes), down from 17.90GiB
  (19221581298 bytes) originally
```
Fusing the whole step into one graph means XLA must schedule ALL of the step's liveness
simultaneously and materialize the WHOLE fused-step's input+output argument list (~32.9GiB) as a
single call boundary, rather than letting each of the 3-4 originally-separate top-level calls
free its own inputs/outputs at its own (earlier) eager Python boundary. The hoped-for mechanism
(CSE sharing the `comoving_to_grid_space` position-conversion temporary across all 4 scatter/gather
calls) may or may not be happening internally, but even if it is, it is outweighed by this
opposite, larger effect: one big fused step has MORE simultaneously-live state than 4 small eager
steps, not less. Rematerialization (XLA's own automatic recompute-instead-of-store optimization)
already tried and got most of the way (down to a 17.90GiB residual from an unstated larger number)
but couldn't close the remaining ~7.15GiB gap.

## `donate_argnums=(0,1,2,3)` fallback -- FAILED outright, different error (not an OOM)

`fused_step_fp32_donated` (donating `x`, `pi`, `phi`, `phi_prev` so XLA can reuse their input
buffers for the corresponding outputs instead of allocating fresh ones) was launched at the same
buffer_mpc=100 config. IC load/extract completed normally (62.7s, same particle counts as above),
but the first step call raised, before ever reaching the memory-allocation question:

```
jax.errors.JaxRuntimeError: INVALID_ARGUMENT: Attempt to donate the same buffer twice in
Execute() (flattened argument 3, replica 0, partition 0, first use: 2).
```

Root cause: at step 0, `phi_prev = phi` (literal Python aliasing -- `run_chunk_512_fused` sets
`phi_prev = phi` right after computing `phi` via `fft_poisson_solve`, both names pointing at the
SAME underlying device buffer, matching `lightcone_run_chunk_512_fp32.py`'s own identical
convention). Donating BOTH the `phi` and `phi_prev` positional slots hits JAX's own "can't donate
one physical buffer through two different argument slots" guard. This is a real, distinct failure
mode of the `donate_argnums` approach, not a memory result -- it never got to test whether donation
would have helped, because the calling convention itself is invalid at step 0 specifically (later
steps, where `phi` and `phi_prev` have diverged into distinct buffers, would not hit this). Fixing
it (e.g. donating only `x`/`pi`, or forcibly copying `phi_prev` at step 0 so it's a distinct buffer)
was NOT attempted -- per the coordinator's explicit instruction to stop and report now rather than
launch further runs. **The donate_argnums fallback is therefore untested on its own merits; its
one real run failed for an orthogonal aliasing reason, not informative about whether buffer
donation would have closed the memory gap.**

## Verdict

**Negative result, not a partial win.** Fusing the entire per-step body into one `jax.jit` is
numerically a correct, verified no-op (9.3e-8 relative agreement) but makes the ALREADY-KNOWN
memory shortfall at buffer_mpc=100+inflow-BC WORSE (7.15GiB short vs. the unfused baseline's
5.17GiB short), for a diagnosed, XLA-log-confirmed reason: fusing forces one large simultaneous
liveness/argument-materialization window instead of several smaller, earlier-freed ones -- the
opposite of what the CSE-sharing hypothesis predicted, and evidently the dominant effect here. The
`donate_argnums` fallback failed immediately for an unrelated aliasing reason (`phi`/`phi_prev`
donated through two argument slots at step 0) and never actually tested the memory question.
Buffer_mpc=150 (the true production default) was NOT attempted, since the cheaper buffer=100
config already failed by a wider margin than the unfused baseline -- no reason to expect 150 to
do better.
This does not close the RES_SUB_CORE=512-with-production-BCs capacity gap; the already-documented
buffer=50/no-inflow-BC configuration remains the only one that fits on a single 40GB A100 at this
resolution.

## Files

- `investigations/lightcone_run_chunk_512_fused.py` -- the fused implementation + verification
  harness (`verify_fused_step_correctness`) + the unfused reference used to check it +
  `run_chunk_512_fused` driver.
- `investigations/NOTES_fused_jit_attempt.md` -- this file.
