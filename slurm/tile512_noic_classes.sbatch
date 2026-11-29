#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J tile512-cls
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/tile512-noic-classes-%j.out
# Ours at UNIFORM 512 per Gpc/h on the light cone, forward AND gradient (user, 2026-11-25: "measure ours at 512-uniform"): the production
# C = 512 open tile (B 16, 1x / 8 steps, DM only), IC stage excluded (BENCH_NOIC=1), JAX's BFC pool -- the record the code comparison uses
# (2.41 / 7.30 s at the box centre) -- with the observer on the tile axis at LH_OBSZ (tile units from the tile's lower face: 0.5 = centre,
# -k = k Gpc/h below it), so the tile's NEAREST distance to the observer is the class's (the chunk-wise stop is set by it).
# CLASSES = "name:obsz:ghost ..." (<= 4, one per GPU; ghost = CH_GHOST cells, 16 = the production open tile at 512 per Gpc/h). -> results/bench_lc_chunk512_full_noic_bfc_<name>.json
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
O=/pscratch/sd/c/cjacobus/hyppm_runs/tile512_classes; mkdir -p $O
i=0
for c in $CLASSES; do
  IFS=: read n z gh <<< "$c"
  ( CUDA_VISIBLE_DEVICES=$i BENCH_C=512 BENCH_B=16 BENCH_NOIC=1 LH_ALLOC=bfc LH_TRACER=none LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_DEVCACHE=full CH_GHOST=${gh:-16} BENCH_FWD_ONLY=${FWDONLY:-0} LH_LP_COARSE=${LPC:-0} \
      LH_OBSZ=$z BENCH_TAG=_noic_bfc_${FWDONLY:+fo_}${LPC:+lpc${LPC}_}$n python bench_lc_chunk512_full.py > $O/$n.log 2>&1; echo "class $n (obsz $z) exit $?" ) &
  i=$((i + 1))
done
wait
for c in $CLASSES; do IFS=: read n z gh <<< "$c"; echo "== $n"; grep -E "IC stage alone|t_forward_warm|Error|RESOURCE|Traceback" $O/$n.log | cut -c1-400 | tail -4; done
