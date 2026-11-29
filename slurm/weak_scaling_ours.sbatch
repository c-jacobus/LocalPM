#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -t 00:45:00
#SBATCH --gpus-per-node=4
#SBATCH -J ws-ours
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/weak-scaling-ours-%j.out
# Our mosaic weak scaling, one C = 512 tile (1 Gpc^3, 512^3 particles) per GPU, IC generation excluded (bench_5gpc_mosaic.py BENCH_NOIC=1:
# the IC stage outside the timer, forward(ic=), grad_through(ic_adjoint=False)); NGPU = 1 | 8 | 64 -> tiles 1^3 | 2^3 | 4^3; block frame, MPI
# transport, local painting, long-range source on the coarse frame (the fastest measured multi-node arm, DIFFPM_DESIGN.md 14.1); DM only, every
# tile runs all 8 steps (LH_LC_STOP=0 = a z = 0 snapshot's cost); BFC. 2026-11-26, code-comp/codes_scaling_volume.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
S=$(python -c "print(round($NGPU ** (1/3)))")
export LH_TRACER=none LH_LR=lptbc LH_NCH=$S LH_NZ=$S LH_OBSZ=0.5 LH_NDEV=1 LH_GPU_PER_PROC=1 LH_DIST=1 LH_TRANSPORT=mpi LH_PAINT_LOCAL=1 LH_LR_FRAME=1
export LH_FRAME=block LH_RECOMPUTE=0 BENCH_NOIC=1 BENCH_GRAD=1 BENCH_NPASS=3 LH_LC_STOP=0 CH_GHOST=16 LH_ALLOC=bfc LH_PROF=1
cd /global/u1/c/cjacobus/LocalPM/investigations
L=/pscratch/sd/c/cjacobus/hyppm_runs/weak_scaling
echo "=== $(date +%T) ours: $NGPU GPUs, $S^3 tiles of C = 512, on $SLURM_NNODES nodes"
srun -n $NGPU --ntasks-per-node=$(( NGPU < 4 ? NGPU : 4 )) -c 32 --gpus-per-task=1 python bench_5gpc_mosaic.py ws_ours_P$NGPU > $L/ours_P$NGPU.log 2>&1
grep -E "^\[5gpc r[0-9]+\] pass|Error|Traceback|assert|RESOURCE" $L/ours_P$NGPU.log | tail -20
grep -E "^\[5gpc r[0-9]+\] pass 2:" $L/ours_P$NGPU.log | awk '{f=$6; g=$9; if (f>mf) mf=f; if (g>mg) mg=g} END {print "   max over ranks pass 2: forward", mf, "gradient", mg}'
echo "=== $(date +%T) exit"
grep -q "pass 2: forward" $L/ours_P$NGPU.log || exit 1
