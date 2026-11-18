#!/bin/bash
# 2026-10-15: the multi-chunk lightcone run SEQUENTIALLY (one A100, LH_NDEV=1) with the new defaults (2LPT at a = 0.1,
# 12 steps, CIC, full device mode, slab / GPU output assembly). Log: $SCRATCH/hyppm_runs/seq_lightcone/run.log
#  A  correctness: 2 x 2 x 2 mosaics of C = 256 vs the SAME 1 Gpc/h as one periodic C = 512 chunk (no boundaries;
#     speed_gate/c512full_ref.npz, saved with these defaults): global LR B = 32, lptbc B = 32, lptbc B = 24
#  B  gradient exactness of the multi-chunk lptbc model (natural-amplitude FD along smooth directions)
#  C  scaling: 8 chunks (1 Gpc^3) vs 32 chunks (4 Gpc^3) in sequence -- time, peak GPU, peak host RSS
#  D  end-to-end MAP smoke through lightcone_map_sharded (mock, 4 iterations, no mass refresh): health checks
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft
O=/pscratch/sd/c/cjacobus/hyppm_runs/seq_lightcone; mkdir -p $O; G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
mem() { (mx=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -gt "$mx" ] && mx=$u; echo $mx > $2; sleep 0.5; done) & }
run() { local tag=$1; shift; echo "=== $tag $(date +%T)"
  /usr/bin/time -v -o $O/$tag.time env "$@" > $O/$tag.log 2>&1 &
  local p=$!; mem $p $O/$tag.mem; wait $p; echo "    exit $?, peak GPU MiB $(cat $O/$tag.mem), peak host RSS GB $(awk '/Maximum resident/ {printf "%.1f", $6/1048576}' $O/$tag.time)"
  grep "^rep [12]\|^g:\|^m:\|^ge:\|^forward\|^dir\|^LR\|IC abs\|Error\|RESOURCE\|Trace" $O/$tag.log | cut -c1-220; }
if [ "${SEQ_PHASES:-ABCD}" = CD32 ]; then
run seqC_32 LH_NCH=4 LH_NZ=2 BENCH_C=256 BENCH_B=24 LH_LR=lptbc BENCH_TAG=_seq32 python bench_lc_chunk512_full.py
rm -rf /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_seqD_map
run seqD_map LH_NCH=2 LH_NZ=2 LH_LR=lptbc LA_ITERS=4 LA_SMOKE=1 LA_MASS_REFRESH= LA_AUTORESUME=0 python lightcone_map_sharded.py 256 24 seqD_map
grep "\[pm\]\|\[calib\]\|long range\|kurt\|A outside\|^it \|Error\|Trace" $O/seqD_map.log | cut -c1-220 | tail -20
echo "=== done $(date +%T)"; exit 0; fi
for cfg in "seqA_glob32:global:32" "seqA_lpt32:lptbc:32" "seqA_lpt24:lptbc:24"; do
  IFS=: read tag lr b <<< "$cfg"; cp $G/c512full_ref.npz $G/${tag}_ref.npz
  run $tag LH_NCH=2 LH_NZ=2 GATE_C=256 GATE_B=$b LH_LR=$lr python gate_lc_speed_equivalence.py compare $tag
done
run seqB_fd LH_NCH=2 LH_NZ=2 GATE_C=256 LH_LR=lptbc python gate_lc_grad_fd_smooth.py
run seqC_8 LH_NCH=2 LH_NZ=2 BENCH_C=256 BENCH_B=24 LH_LR=lptbc BENCH_TAG=_seq8 python bench_lc_chunk512_full.py
run seqC_32 LH_NCH=4 LH_NZ=2 BENCH_C=256 BENCH_B=24 LH_LR=lptbc BENCH_TAG=_seq32 python bench_lc_chunk512_full.py
rm -rf /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_seqD_map
run seqD_map LH_NCH=2 LH_NZ=2 LH_LR=lptbc LA_ITERS=4 LA_SMOKE=1 LA_MASS_REFRESH= LA_AUTORESUME=0 python lightcone_map_sharded.py 256 24 seqD_map
grep "\[pm\]\|\[calib\]\|long range\|kurt\|A outside\|^it \|Error\|Trace" $O/seqD_map.log | cut -c1-220 | tail -20
echo "=== done $(date +%T)"
