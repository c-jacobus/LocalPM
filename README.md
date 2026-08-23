# HYP-PM

A local, explicitly time-stepped hyperbolic (damped-wave) field solver for gravity in
cosmological N-body simulation, built on top of DISCO-DJ's BullFrog
integrator, CIC deposition, and LPT machinery — explored as an alternative to the global FFT
Poisson solve every standard PM code uses, specifically because a *local* solver can do two
things a global one structurally cannot: **evolve spatial chunks independently** (nearest-
neighbor communication instead of an all-to-all FFT transpose) and **run on open, non-periodic
sub-volumes** (the tiling primitive a large lightcone needs).

**Start here for the science:** [`SUMMARY.md`](SUMMARY.md) — a condensed, human-written narrative
of the project's motivation, constraints, and findings through the first lightcone demonstration.
This README picks up where it stops and adds the practical "how do I run this" information.
[`RESULTS.md`](RESULTS.md) is the complete, chronological, unedited session-by-session log behind
both documents — every number in `SUMMARY.md` traces back to a dated section there. It is long
(the project has been running for weeks) and written as a working lab notebook, including several
genuine dead ends and at least one retracted claim later found to be a bug — that transparency is
deliberate; see "On the retractions" below.

## Repo layout

| Path | What it is |
|---|---|
| `hyppm/` | **The validated core.** ~2,000 lines, no hardcoded paths, imports only `jax`, `numpy`, and `discodj`. This is the code being tested — everything else exists to validate or exercise it. |
| `tests/` | pytest gates for the two non-negotiables (bit-reversibility, momentum conservation) plus the accuracy claims in `SUMMARY.md`/`RESULTS.md`. Committed JSON results for a couple of long-running gates live at the repo root (`gate_e4_no_split.json`, `gate_e5_buffer_width.json`). |
| `investigations/` | **The lab notebook.** ~500 scripts, one per experiment, kept (not deleted) even when superseded, per this project's own convention of never discarding validated historical work. Many hardcode NERSC/Sherlock paths (`/global/...`, `/pscratch/...`) and real AbacusSummit data paths — see "Running the code yourself" below. |
| `results/` | Committed: figures (`.png`) and summary statistics (`.json`) that back specific claims. **Not** committed: the raw field-level array dumps (`.npz`/`.npy`, often 100MB-650MB) those figures were built from — each is regenerable from the corresponding script in `investigations/`. |
| `DESIGN.md` | The founding spec ("Trial 1"). |
| `CLAUDE.md` | The project's own standing instructions and non-negotiables, kept up to date as the project evolved — written for an AI coding agent working on the codebase, but also the most current single source of truth for architecture decisions. Very long for the same reason as `RESULTS.md`. |
| `archive/` | Retired code kept for reference (the original order-based force split) and early setup/debug logs, out of the way but not deleted. |

`run_gpc_volume*.py` and `plot_gpc_slice*.py` at the repo root have `_v2`/`_v3`/`_v4` siblings —
this project's own versioning convention throughout: a new version is added when the old one is
superseded, the old one is kept (not edited in place or deleted) as a dated reference point.
`CLAUDE.md`/`RESULTS.md` name specific versions when a specific validated result depended on one.

## Branches

- **`main`** — the branch this README describes: the validated `run_no_split` architecture, the
  open-boundary/buffer/2LPT-ghost chunking machinery, and the lightcone demonstration.
- **`lpt-smoothed-mesh`** — an active, explicitly-scoped exception to this project's own
  "static regular mesh only" rule: exploring a smoothed-LPT Lagrangian mesh with a
  guaranteed-positive-Jacobian deformation. Not yet at a go/no-go decision — see
  `SMOOTHED_LPT_MESH.md` and `LPT_MESH_RESULTS.md` on that branch.
- **`local-prior-gaussian`** — a separate line of work replacing the Fourier-diagonal IC prior
  with a local-plus-coarse-block operator for chunk-decomposed field-level inference. See
  `LOCAL_PRIOR_IMPLEMENTATION.md` / `LOCAL_PRIOR_PHASE0_CLOSURE.md` on that branch.

If you're evaluating the core physics/architecture claims, `main` is what to read and run. The
other two are live research threads, not yet merged, and are honestly incomplete.

## What's happened since `SUMMARY.md` (written after the first lightcone demo)

A condensed pointer into `RESULTS.md` for the work after section 8, most of it directly relevant
to evaluating where this project stands right now:

- **`hyppm.chunked.run_chunk`**: the production entry point consolidating the open-boundary/
  buffer/2LPT-ghost/particle-inflow mechanism into one function used identically for forward runs
  *and* gradients (`jax.grad(run_chunk)` differentiates the same code a forward call executes) —
  the shared infrastructure this project's field-level-inference goal depends on.
- **Validated against real external data, not just internal self-consistency**: a 2 Gpc/h volume
  assembled from 64 tiled chunks built from real AbacusSummit initial conditions matches Abacus's
  own ground truth to `r(k)=1.0018` in the science band (`k<0.1`); a resolution sweep (128→256→512
  cells) against real Abacus field/halo catalogs shows `r(k)>0.9` out to `k≈0.7` and `P_ratio`
  reaching `0.966` at `k<0.1`.
  and its own known small-scale power deficit (an expected, well-known quasi-N-body-vs-full-N-body
  effect, not a bug) directly quantified against real full-N-body data.
- **A field-level HMC (Hamiltonian Monte Carlo) inference investigation**, most recently: built and
  validated a Fisher-diagonal mass-matrix preconditioner (catching and fixing a real measurement
  degeneracy along the way), confirmed it works when a chain starts near the truth, then **halted
  a cold-start (random initialization) attempt on a clean negative result** — the chain does not
  move at any scale over ~100 iterations, for an identified, mechanistic reason (the same
  preconditioner that stabilizes local exploration structurally caps large-scale travel speed from
  far away). Recorded candidate next mechanisms (data-informed initialization, coarse-to-fine
  annealing) that haven't been tried yet.
- **A low-k spectral-deficit investigation** that reached a methodological finding: a previously-
  reported few-percent accuracy deficit in the tiled architecture turned out to be substantially a
  property of the *comparison reference* used (an isolated periodic sub-box structurally missing
  the true large-scale environment), not a live defect in the production code — no further tuning
  was found to be needed once measured against a complete reference.

Both of the last two are written up in full, including the negative results, in `RESULTS.md`'s
newest sections.

## Environment setup

This project has been developed and validated on NERSC/Sherlock GPU nodes. `DISCO-DJ` is a
private/collaboration clone, **not on PyPI** — it must be built from source (a native
pybind11/scikit-build-core extension against GSL and a C++ compiler) before `hyppm` will import.

1. Load the modules this project has validated (adjust for your own cluster):
   `python/3.12.1`, `cmake`, `gsl`, `openblas`, `gcc` — see `slurm/activate.sh` for the exact,
   tested sequence, including a documented `PYTHONPATH`/stale-module gotcha this project hit once.
2. Build/install your own DISCO-DJ clone into the environment.
3. `pip install -e .` (installs `hyppm` itself plus `jax[cuda12]==0.5.3` and `numpy`).
4. **Re-run `pip install "jax[cuda12]==0.5.3" --extra-index-url https://pypi.nvidia.com/` as the
   LAST step** — installing `discodj` can silently upgrade `jax` via its own unpinned dependency.
   Verify `jax.devices()` shows a `CudaDevice`.
5. `pip install -e ".[investigations]"` if you also want to run scripts under `investigations/`
   (adds `matplotlib`, `astropy`, `asdf`, `pytest`).

`export JAX_ENABLE_X64=1` before running anything — this project's gates and core code assume
float64 throughout (float32 is used only for isolated timing/memory benchmarks, explicitly noted
where it appears).

## Running the code yourself

**The gates** (validate `hyppm/` itself, no external data needed):
```
pytest tests/
```
22 tests as of this writing, covering operator spectra, the range-based split's completeness,
BullFrog consistency, field-solver reversibility, and momentum conservation across every force
architecture this project has built. `tests/GATE_CONTEXT.md` explains what each gate is actually
checking and why.

**The headline `run_no_split` result** (no external data needed, single GPU):
```
python run_gpc_volume_v4.py   # or v3 -- see CLAUDE.md for which specific run backs which number
```

**Anything under `investigations/`**: many of these scripts read real AbacusSummit data from a
NERSC Community File System path (`/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/...`, which
is genuinely world-readable there) or write scratch caches to `/pscratch/...`/`/global/u1/...` —
paths specific to this project's own development cluster. Treat these as a lab notebook to read
and adapt, not a portable CLI suite; the docstring at the top of each file states what it was for
and what it found. `hyppm/` and `tests/` have no such dependency.

## On the retractions

`RESULTS.md` and `CLAUDE.md` both contain sections where a previously-reported result is later
found to be wrong and explicitly retracted — a whitening-normalization bug that had been
misread as evidence of chaotic gradient behavior in a sampler, most notably. These are left in,
not edited away, on purpose: catching your own bugs and saying so plainly, with the fix and the
re-measured result right next to the retraction, is what the process looks like when it's working.
A results log with no corrections in it would be a less trustworthy one, not a cleaner one.

## Known limitations, honestly

- **Cold-start field-level HMC does not work yet** (see above) — a clear negative result with a
  mechanistic explanation, not yet a solved problem.
- **The `lpt-smoothed-mesh` and `local-prior-gaussian` branches are both mid-investigation**, not
  merged, not a settled go/no-go.
- **A genuine, not-yet-closed multigrid negative result**: two independently-verified smoothers
  (weighted Jacobi and a Full Approximation Scheme) both failed to beat plain local relaxation at
  matched cost for the coarse-mesh acceleration idea (see `RESULTS.md`).
- **The forward model's small-scale power deficit relative to real full N-body data** is
  understood in direction and rough scale (a standard quasi-N-body effect from using few large
  time steps) but not fully decomposed into its component causes.
- Several architecture variants (the order-based force split, the telescoped long-range channel,
  the mixed-resolution mesh) are explicitly **superseded**, kept in `hyppm/attic/` or
  `investigations/` for reference, not recommended for new work — `CLAUDE.md`'s "Superseded"
  section explains why each one didn't make the cut.
