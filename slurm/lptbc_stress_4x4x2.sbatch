#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -J lptbc-4x4x2
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/lptbc-stress-4x4x2-%j.out
# 2026-10-22: stress test of LH_LR=lptbc in the BGS_ANY production layout (slurm/lc_map_bgsany_2x2x1_1node.sbatch: 4 x 4 x 2
# chunks of C = 256 + 24, lite device mode, HEFT channels held at c0, mean-subtracted basis): fields + gradient vs the global
# solve, the FD gradient gate, and the production MAP driver itself (mock twin, 4 iterations) under both long ranges --
# per-iteration wall, setup, health checks, host / GPU memory. Logs: /pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress/
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=12 LH_NCH=4 LH_NZ=2 LH_RECOMPUTE=1 LH_IC=fftfree LH_DEVCACHE=lite
export LH_TRACER=heft LH_HEFT_MODE=channels LH_HEFT_C0=1,0.3,0,0,0 LH_HEFT_FS=0.25 LH_HEFT_SIG=4.0
export LH_HEFT_ORTHO=/global/u1/c/cjacobus/LocalPM/results/heft_meansub_constants_abacus.json
export LA_TRACER_NONNEG=0 LA_TRACER_PRIOR_SD=0.5,0.5,1,1,5 LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=1,0.3,0,0,0
cd /global/u1/c/cjacobus/LocalPM/investigations
O=/pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress; mkdir -p $O
mem() { (mx=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$u" -gt "$mx" ] && mx=$u; echo $mx > $2; sleep 1; done) & }
run() { local tag=$1; shift; echo "=== $tag $(date +%T)"; local t0=$SECONDS; /usr/bin/time -v "$@" > $O/$tag.log 2>&1 & local pid=$!; mem $pid $O/$tag.mem; wait $pid; local rc=$?
        echo "    exit $rc wall $((SECONDS-t0)) s peak GPU $(cat $O/$tag.mem 2>/dev/null) MiB host RSS $(grep 'Maximum resident' $O/$tag.log | awk '{print int($NF/1024)}') MiB"
        grep -E "^(g|m|ge):|forward .*->|best_rel|\[build\] long range|WARNING|\[pm\]|rep [12]:|h 0.1|^it [0-9]|\[anneal\] start|kurt|A outside|setup" $O/$tag.log | tail -16; }
echo "=== $(date) lptbc stress, 4 x 4 x 2 of C = 256 + 24, on $(hostname) ($(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1))"
export GATE_C=256 GATE_B=24
run a_ref_global  env LH_LR=global python gate_lc_speed_equivalence.py save    c256_442_global
run a_lptbc       env LH_LR=lptbc  python gate_lc_speed_equivalence.py compare c256_442_global c256_442_lptbc
run a_fd_lptbc    env LH_LR=lptbc  python gate_lc_grad_fd_smooth.py
# ---- the production MAP driver through its own launcher (mock twin), 4 iterations, no mass refresh
export REAL=0 LA_ITERS=4 LA_SMOKE=1 LA_MASS_REFRESH= LA_AUTORESUME=0 LAUNCH=
run m_map_global  env LH_LR=global TAG=lptbc_stress_map442_global bash /global/u1/c/cjacobus/LocalPM/slurm/lc_map_bgsany_2x2x1_1node.sbatch
run m_map_lptbc   env LH_LR=lptbc  TAG=lptbc_stress_map442_lptbc  bash /global/u1/c/cjacobus/LocalPM/slurm/lc_map_bgsany_2x2x1_1node.sbatch
echo "=== $(date) done"
