#!/bin/bash
# usage: run_set2.sh LABEL ROOT INV GATES(0/1) -- MAP (3 its, no refresh) and HMC (2 traj, L=3) on a 4x4 plane of C=128, memory sampled
LABEL=$1; ROOT=$2; INV=$3; GATES=$4
G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform CH_KERNEL=gauss LH_NP=16 LH_NZ=1 LH_NDEV=1 LH_IC=fftfree LA_AUTORESUME=0
[ -n "$ROOT" ] && export PYTHONPATH=$ROOT
cd $INV
S3="LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LH_FSAT0=0.30 LH_TRACER_C0_MAT=0.1"
sample() { PID=$1; OUT=$2; while kill -0 $PID 2>/dev/null; do echo "$(date +%s) $(ps -o rss= -p $PID) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 1; done > $OUT; }
run() { NAME=$1; shift; env "$@" > $G/${LABEL}_$NAME.log 2>&1 & P=$!; sample $P $G/${LABEL}_$NAME.samples; wait $P; echo "$NAME exit $? $(date +%T)" >> $G/${LABEL}_status; }
rm -rf /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_${LABEL}_map /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_${LABEL}_hmc
run map LH_NCH=4 $S3 LA_ITERS=3 LA_MASS_REFRESH= python lightcone_map_sharded.py 128 32 ${LABEL}_map
run hmc LH_NCH=4 $S3 LA_MODE=hmc LA_HMC_N=2 LA_HMC_L=3 python lightcone_map_sharded.py 128 32 ${LABEL}_hmc
if [ "$GATES" = "1" ]; then
  run gate_s3 LH_NCH=2 $S3 python gate_lc_speed_equivalence.py compare mem_s3
  run gate_heft LH_NCH=2 LH_TRACER=heft LH_HEFT_FS=0.3 LH_HEFT_SIG=3.0 python gate_lc_speed_equivalence.py compare mem_heft
fi
echo ALLDONE >> $G/${LABEL}_status
