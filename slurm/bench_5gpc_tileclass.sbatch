#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:25:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J ours-tileclass
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-5gpc-tileclass-%j.out
# 2026-11-14 (user: "actually run timings on the 5 Gpc cube for ours and DISCO-DJ"): per-tile forward + gradient of the 5^3 Gpc/h cube's tile
# DISTANCE CLASSES, production single tile (C 512 + B 16 + 8 ghost, full model, 1 tile per GPU, lc_stop_gate.py), observer on the tile axis at
# OBSZ (tile units) so the tile's NEAREST distance to the observer equals the class's (the chunk-wise stop is set by the nearest particle).
# CLASSES = "name:obsz ..." (up to 4, one per GPU). The multi-node 5 x 5 x 1 layer runs (bench_5gpc_mosaic.sbatch, GRAD=0) give the forward
# with the cross-tile collectives; their gradient cannot run there (25 tiles on one GPU per rank: device accumulators OOM).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
O=/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic; mkdir -p $O/logs
i=0
for c in $CLASSES; do
  n=${c%%:*}; z=${c##*:}
  ( CUDA_VISIBLE_DEVICES=$i BENCH_C=512 BENCH_B=16 LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_TRACER=heft CH_GHOST=8 LH_LR=lptbc LH_OBSZ=$z GATE_OUT=$O \
      TAG=cube5_class_$n python lc_stop_gate.py run > $O/logs/class_$n.log 2>&1; echo "class $n (obsz $z) exit $?" ) &
  i=$((i + 1))
done
wait
for c in $CLASSES; do n=${c%%:*}; echo "== $n"; grep -E "\[gate|Error|RESOURCE|Traceback" $O/logs/class_$n.log | cut -c1-200 | tail -5; done
