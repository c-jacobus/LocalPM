"""Regenerates the Abacus P(k) comparison and field-level density slice using the REAL-PHASE tiled
sub-chunks (`run_abacus_tiled_chunk_realphase.py`'s output) instead of the independent-seed
synthetic IC -- per direct user instruction, following the `lowk_cosmic_variance_control.py`
finding and the new CLAUDE.md standing rule on matched-phase ICs for external-ground-truth
comparisons. Reuses `abacus_tiled_assemble_compare.py`/`abacus_tiled_density_slices.py`
UNMODIFIED, monkey-patching only their `CACHE_DIR` to the real-phase cache (the same verified-safe
pattern used throughout this investigation).
"""
from pathlib import Path

import abacus_tiled_assemble_compare as compare_mod
import abacus_tiled_density_slices as slice_mod
import abacus_tiled_extract_realphase as realphase

compare_mod.CACHE_DIR = realphase.CACHE_DIR
slice_mod.CACHE_DIR = realphase.CACHE_DIR
# Separate output dir -- abacus_tiled_density_slices.py's own mosaic/family PNG filenames don't
# depend on `suffix`, so without this the real-phase run would silently clobber the already-
# committed synthetic-phase figures from earlier this session (results/moving_mesh/abacus_tiled_
# density_mosaic.png etc). Keep both: the synthetic-phase ones stay as the "why real phases
# matter" before-picture, these are the new after-picture.
REALPHASE_RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/moving_mesh_realphase")
REALPHASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
slice_mod.RESULTS_DIR = REALPHASE_RESULTS_DIR

if __name__ == "__main__":
    print("=== P(k) vs real Abacus, REAL-PHASE tiled assembly ===", flush=True)
    compare_mod.main(suffix="", fig_name="abacus_tiled_realphase_pk_comparison.png")

    print("\n=== field-level density slice, REAL-PHASE tiled assembly ===", flush=True)
    slice_mod.main(suffix="")
