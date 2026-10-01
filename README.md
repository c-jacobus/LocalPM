# HYP-PM

A local, explicitly time-stepped hyperbolic (damped-wave) field solver for gravity in cosmological N-body
simulation, built on DISCO-DJ's BullFrog integrator, CIC deposition and LPT machinery. A *local* solver can do two
things a global FFT Poisson solve cannot: **evolve spatial chunks independently** (nearest-neighbour communication)
and **run on open, non-periodic sub-volumes**. Together these make it a forward model for **field-level inference
on a lightcone**, which is what the project is for.

## Where things stand

- **Production path:** lightcone-native MAP and HMC on a slab-sharded, multi-node mosaic.
  - Pipeline: FFT-free chunked ICs, then split-gravity dynamics, then lightcone crossing, then a collapse tracer
    with curved-sky RSD.
  - Flagship result: a DESI DR1-like 2 x 2 x 0.25 Gpc/h slab, identical on 1 and 2 nodes.
  - Start with [`LIGHTCONE_MAP_RUNBOOK.md`](LIGHTCONE_MAP_RUNBOOK.md).
- **Default forward configuration:**
  - box and resolution: 1 Gpc/h box, 512^3 particles, `res_pm=512`, `N_P=8`;
  - kernels: Pallas fused gather, T(k) nuisance as a local stencil;
  - cost and accuracy: about 30 s per forward evaluation, `max(1-r) = 1.85e-3` at `k <= 0.3` against Quijote
    N-body.
- **HMC defaults:**
  - start from the Wiener constrained realisation;
  - multiscale warm-up with a Gaussian kernel;
  - probe-measured level-Fisher mass.
- **Validated against external N-body:** AbacusSummit and Quijote, using each simulation's own IC phases.

[`CLAUDE.md`](CLAUDE.md) holds the project rules, defaults and repository layout. [`documentation/INDEX.md`](documentation/INDEX.md)
maps every topic to its plan, its results record and its status (live, closed or superseded).
[`documentation/SUMMARY.md`](documentation/SUMMARY.md) is the narrative. `documentation/RESULTS.md` is the full
chronological lab notebook to 2026-09-20; it keeps its retractions in place on purpose.

## Layout

| Path | What it is |
|---|---|
| `hyppm/` | The validated core plus the production pipeline (`lightcone/`, `tracer/`, `inference/`, promoted from `investigations/` on 2026-10-01): `driver` (`run_no_split`), `hyperbolic`, `operators`, `chunked` (`run_chunk`, the open-boundary chunk runner used for forward and gradient), `bullfrog` (step loops), `calibration`, `kernelsplit`, `mg`, `paint*`, `gravity/split/`, `ic/` (FFT-free ICs). `attic/` and the order-split force in `forcesplit.py` are superseded and kept for reference. |
| `tests/` | 19 pytest files (75 tests) covering reversibility, momentum conservation, `run_no_split`, buffers, paint, BPTT/step loops, `run_chunk` jit, amplitude calibration and multigrid. Gates B/C/E (order split) are known pre-existing failures. `tests/gates/` holds the FFT-free IC gate scripts (G0-G11; ledger `results/ic_gates.json`). |
| `investigations/` | Entry-point and experiment scripts (about 280; run them from that directory). Old names of promoted modules remain as alias shims; new code imports from `hyppm`. Many use NERSC paths (`/pscratch/...`, AbacusSummit on CFS). |
| `slurm/` | Live Perlmutter launchers (`lc_*`, `chunk_hmc_mosaic_overnight.sbatch`). |
| `documentation/` | All other docs, plus `archive/` for closed lines. |
| `archive/` | Retired code: 736 investigation scripts and their launchers, old root scripts, Sherlock-era slurm, the original order-split sources and early logs. `MANIFEST_2026-10-01.tsv` lists every file moved in the 2026-10-01 consolidation. |
| `results/` | Flat JSON records, gate results and slurm logs. Bulk arrays and movies live on `/pscratch`. |

## Running

The environment is Perlmutter. Every live sbatch script uses
`export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH` with `JAX_ENABLE_X64=1`.
DISCO-DJ is not on PyPI and must be built from source into that environment. `pip install -e .` installs `hyppm`.

```
pytest tests/                                   # gates (on a GPU node, never alongside a production job)
python tests/gates/g6.py ...                    # FFT-free IC gates (see documentation/FFT_FREE_IC_RESULTS.md)
slurm/lc_chain.sh 1 <TAG> <N_CHUNKS>            # chained 4-hour lightcone MAP chunks (see the runbook)
```

## Known limitations

- **Split-gravity tests:** `hyppm/gravity/` has no pytest gate yet.
- **Pipeline modules keep research-era names:** the production modules now live in `hyppm/lightcone|tracer|inference`, but
  kept names such as `heft_p3_1_map_improve`, and several still contain dead experiment modes alongside the live
  path.
- **FFT-free IC cost:** still above the plan's target (`documentation/FFT_FREE_IC_RESULTS.md`).
- **Small-scale power deficit:** the forward model is short of real full N-body at small scales. This is
  understood as the standard few-step quasi-N-body effect, and is calibrated by the T(k) nuisance.
- **Branches:** all current work is on `lpt-smoothed-mesh`. `local-prior-gaussian` is contained in it, and `main`
  is far behind.
