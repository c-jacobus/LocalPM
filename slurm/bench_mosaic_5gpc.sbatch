#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J mosaic-5gpc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-mosaic-5gpc-%j.out
# 2026-11-13 (user: "time how long it takes to do a 5 Gpc cube using each method, using sufficient stitching mosaics"): warm per-TILE timings
# at each code's 5 Gpc/h mosaic tile, one code per GPU on one node: pmwd and JaxPM periodic tiles of 512^3 (core 384 + 64 buffer, the
# stitching validated in bench_mosaic_codes.py run ... with MOSAIC_LS=1), ours the production C = 512 + 24 open tile (full model and
# N-body only). Tile content does not change the time.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
O=/pscratch/sd/c/cjacobus/hyppm_runs/bench_mosaic_codes/logs; mkdir -p $O
J=${SLURM_JOB_ID:-x}
( CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_ALLOCATOR=platform python bench_mosaic_codes.py time pmwd 512 16 3 1 > $O/t_pmwd512_$J.log 2>&1; echo "pmwd done" ) &
( CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_ALLOCATOR=platform PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_mosaic_codes.py time jaxpm 512 16 3 1 > $O/t_jaxpm512_$J.log 2>&1
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_ALLOCATOR=platform PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_mosaic_codes.py time jaxpm 512 64 3 0 > $O/t_jaxpm512n64_$J.log 2>&1; echo "jaxpm done" ) &
( CUDA_VISIBLE_DEVICES=2 BENCH_C=512 BENCH_B=24 LH_NCH=1 LH_NDEV=1 LH_TRACER=heft CH_GHOST=8 LH_LR=lptbc TAG=c512_5gpc_full python lc_stop_gate.py run > $O/t_ours_full_$J.log 2>&1; echo "ours full done" ) &
( CUDA_VISIBLE_DEVICES=3 BENCH_C=512 BENCH_B=24 LH_NCH=1 LH_NDEV=1 LH_TRACER=heft CH_GHOST=8 LH_LR=lptbc LH_DEVCACHE=lite BENCH_TAG=_c512_5gpc python bench_lc_nbody_only.py > $O/t_ours_nbody_$J.log 2>&1; echo "ours nbody done" ) &
wait
for f in t_pmwd512 t_jaxpm512 t_jaxpm512n64 t_ours_full t_ours_nbody; do echo "== $f"; grep -E "\[time|\[gate|nbody|t_nbody|Error|Traceback|RESOURCE" $O/${f}_$J.log | cut -c1-220 | tail -6; done
