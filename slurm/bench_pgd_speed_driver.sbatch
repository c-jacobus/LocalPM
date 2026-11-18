#!/bin/bash
#SBATCH --job-name=pgd-speed
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 01:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/pgd-speed-driver-%j.out
# 2026-11-03: (A, GPU 0) PGD on/off speed matrix of the full lightcone forward + gradient (bench_lc_chunk512_full.py) per layout and tracer;
# (B, GPU 1) the MAP driver with the profiled PGD alpha: the LA_CHECK gate of dU/dalpha, then 8 MAP iterations with PGD off / on-held /
# on-profiled on a 2 x 2 x 1 of C = 128 + 24 mock (open tile, lptbc, HEFT).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
O=/pscratch/sd/c/cjacobus/hyppm_runs/pgd_speed; mkdir -p $O
streamA () {
  export CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=1 CH_GHOST=8 LH_NDEV=1
  run () { tag=$1; shift; env "$@" BENCH_TAG=_pgdmx_$tag python bench_lc_chunk512_full.py > $O/mx_$tag.log 2>&1; echo "A $tag exit $? $(grep '^rep 2' $O/mx_$tag.log)"; }
  run heft_c512_off   LH_PGD=off LH_TRACER=heft LH_NCH=1 BENCH_C=512 BENCH_B=24
  run heft_c512_on    LH_PGD=on  LH_TRACER=heft LH_NCH=1 BENCH_C=512 BENCH_B=24
  run heft_c256x2_off LH_PGD=off LH_TRACER=heft LH_NCH=2 BENCH_C=256 BENCH_B=24
  run heft_c256x2_on  LH_PGD=on  LH_TRACER=heft LH_NCH=2 BENCH_C=256 BENCH_B=24
  run heft_c128x2_off LH_PGD=off LH_TRACER=heft LH_NCH=2 BENCH_C=128 BENCH_B=24
  run heft_c128x2_on  LH_PGD=on  LH_TRACER=heft LH_NCH=2 BENCH_C=128 BENCH_B=24
  run s3_c256x2_off   LH_PGD=off LH_TRACER=ladder LH_DEVCACHE=lite LH_NCH=2 BENCH_C=256 BENCH_B=24 BENCH_COMBINE=1
  run s3_c256x2_on    LH_PGD=on  LH_TRACER=ladder LH_DEVCACHE=lite LH_NCH=2 BENCH_C=256 BENCH_B=24 BENCH_COMBINE=1
  run s3_c512_off     LH_PGD=off LH_TRACER=ladder LH_DEVCACHE=lite LH_NCH=1 BENCH_C=512 BENCH_B=24 BENCH_COMBINE=1
  run s3_c512_on      LH_PGD=on  LH_TRACER=ladder LH_DEVCACHE=lite LH_NCH=1 BENCH_C=512 BENCH_B=24 BENCH_COMBINE=1
}
streamB () {
  export CUDA_VISIBLE_DEVICES=1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform LH_ALLOC=platform
  export CH_KERNEL=gauss LH_NP=12 LH_IC=fftfree LH_TRACER=heft LH_RECOMPUTE=1 LH_NDEV=1 LH_DEVCACHE=lite LH_IC_PARK=0 LH_LR=lptbc CH_GHOST=8
  export LH_NCH=2 LH_NZ=1 LA_MODE=map LA_SMOKE=1 LA_AUTORESUME=0 LA_MASS_REFRESH= LA_STRIDE=1 LA_ITERS=8
  env LH_PGD=on LA_CHECK=1 python lightcone_map_sharded.py 128 24 pgd_smoke_check > $O/check.log 2>&1; echo "B check exit $?"
  for f in off on_held on_prof; do
    case $f in off) E="LH_PGD=off";; on_held) E="LH_PGD=on LA_PGD_PROFILE=0";; on_prof) E="LH_PGD=on LA_PGD_PROFILE=1";; esac
    env $E python lightcone_map_sharded.py 128 24 pgd_smoke_map_$f > $O/map_$f.log 2>&1; echo "B map $f exit $?"
  done
}
streamA & streamB & wait
echo "=== check"; grep -E "\[pm\] PGD|\[check\]|\[check-pgd\]|Traceback|Error" $O/check.log | tail -10
for f in off on_held on_prof; do echo "=== map $f"; grep -E "\[pgd\]|^it [0-9]|Traceback|Error" $O/map_$f.log | cut -c1-230 | tail -10; done
