#!/bin/bash
#SBATCH -A cusp -C cpu -q shared -c 16 --mem=120G -t 03:00:00 -J hyppm-lc-bgsany-post
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-bgsany-post-%j.out
# CPU post-processing of a BGS_ANY 2 x 2 x 1 lightcone MAP run (DESI_BGSANY_2x2x1_MAP.md sec 9): convergence figure, the
# four-panel figure (IC / matter / predicted / observed delta_g), the DESI-vs-model side by side, the six-panel movie (truth
# panels greyed, native galaxies, footprint outlined), and a text summary of every log segment of the tag in results/.
#   sbatch --dependency=afterany:<last chunk> --export=ALL,TAG=lcmap_bgsany_2x2x1_heft_od slurm/lc_bgsany_post.sbatch
set -uo pipefail
# DATA_LABEL (2026-10-20): the data panel's name in every figure (default the real sample; a mock twin passes its own)
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= JAX_ENABLE_X64=1
TAG=${TAG:-lcmap_bgsany_2x2x1_heft_od}
MASK=/pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy
RUNS=/pscratch/sd/c/cjacobus/hyppm_runs; RES=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) post-processing $TAG on $(hostname) ==="
SUM=$RES/${TAG}_summary.txt
{ echo "# $TAG -- summary written $(date) by slurm/lc_bgsany_post.sbatch"
  echo "state: $(cat $RUNS/lightcone_map_sharded_$TAG/state/it_r0.json 2>/dev/null)"
  for L in $RES/lc-bgsany-heftod-interactive-*.out $RES/lc-bgsany-*.out; do
    grep -q "chunk of $TAG " $L 2>/dev/null || continue
    echo; echo "## $L"
    grep -E "=== .*(chunk of|exit|RESTART|STOPPED)|\[calib\]|\[data\] absolute|\[tracer\] .*(FIXED|holding)|\[fisher\] k|\[mass\] k|\[anneal\] (start|stopping)|^it |real r|data r|Traceback|Error|RESOURCE" $L | cut -c1-330
  done; } > $SUM
echo "summary -> $SUM"
python plot_lc_convergence.py $TAG 2>&1 | grep -v findfont
DVM_LABEL="${DATA_LABEL:-DESI DR1 BGS_ANY}" python plot_desi_vs_model.py $TAG $MASK -1 0 2>&1 | grep -v findfont
FP_LABEL="${DATA_LABEL:-DESI DR1 BGS_ANY}" python plot_bgsany_four_panel.py $TAG $MASK 2>&1 | grep -v "findfont\|RuntimeWarning\|  t = " | tee -a $SUM
# IC Gaussianity / consistency suite (sec 11); TRUTH_SEED set for a mock (its block-keyed truth draw, 0 = LA_SEED default)
python ic_gaussianity_tests.py $TAG /pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_nbar.npy ${TRUTH_SEED:+--truth $TRUTH_SEED} 2>&1 | grep -v "findfont\|Traceback\|cuInit\|RuntimeError" | tee -a $SUM
SIX_NOTRUTH=1 SIX_CONTOUR=$MASK SIX_OUT_DIR=/pscratch/sd/c/cjacobus/hyppm_movies \
  SIX_SET="IC_NORM = \"none\";ROW_LABELS = [\"${DATA_LABEL:-DESI DR1 BGS_ANY}\", \"FIT\"];GAL_TARGET = \"data\";GAL_SMOOTH_MPC = 0" \
  python anneal_six_panel_render.py $RUNS/ms_msl_movie_$TAG movie 2>&1 | grep -v findfont | tail -5
ls -la /pscratch/sd/c/cjacobus/hyppm_movies/*$TAG* 2>/dev/null | cut -c30-
echo "=== $(date) post-processing done ==="
