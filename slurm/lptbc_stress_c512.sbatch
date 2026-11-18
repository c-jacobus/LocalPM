#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -J lptbc-c512
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/lptbc-stress-c512-%j.out
# 2026-10-22: stress test of the chunk-local LPT-BC long range (LH_LR=lptbc) at the 1 Gpc/h chunk (C = 512), HEFT, CIC,
# 2LPT at a = 0.1 / 12 steps, FFT-free ICs, lite device mode (lptbc at C = 512 peaks 65 GB; full mode would not fit 2 chunks
# per GPU). A: 2 x 2 x 2 chunks (2000 Mpc/h every axis: no coarse window wraps) -- fields + gradient vs the global solve at
# B = 32, the buffer alone (global B = 24) and both (lptbc B = 24); FD gradient gate. B: the production 2 x 2 x 1 plane,
# where the lptbc window (163 coarse cells = 1273 Mpc/h) exceeds the 1000 Mpc/h thickness and wraps in z. C: HMC smoke,
# same start and fixed step, global vs lptbc: dH and acceptance. Logs: /pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress/
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=12 LH_IC=fftfree LH_TRACER=heft LH_RECOMPUTE=1 LH_DEVCACHE=lite
cd /global/u1/c/cjacobus/LocalPM/investigations
O=/pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress; mkdir -p $O
mem() { (mx=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$u" -gt "$mx" ] && mx=$u; echo $mx > $2; sleep 1; done) & }
run() { local tag=$1; shift; echo "=== $tag $(date +%T)"; local t0=$SECONDS; /usr/bin/time -v "$@" > $O/$tag.log 2>&1 & local pid=$!; mem $pid $O/$tag.mem; wait $pid; local rc=$?
        echo "    exit $rc wall $((SECONDS-t0)) s peak GPU $(cat $O/$tag.mem 2>/dev/null) MiB host RSS $(grep 'Maximum resident' $O/$tag.log | awk '{print int($NF/1024)}') MiB"
        grep -E "^(g|m|ge):|forward .*->|best_rel|\[build\] long range|WARNING|\[pm\]|rep [12]:|h 0.1" $O/$tag.log | tail -14; }
echo "=== $(date) lptbc stress, C = 512, on $(hostname) ($(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1))"
# ---- A: 2 x 2 x 2 chunks of C = 512, 8 chunks, 2 per GPU
export LH_NCH=2 LH_NZ=2 GATE_C=512
run a_ref_global_b32   env GATE_B=32 LH_LR=global python gate_lc_speed_equivalence.py save    c512_222_global
run a_lptbc_b32        env GATE_B=32 LH_LR=lptbc  python gate_lc_speed_equivalence.py compare c512_222_global c512_222_lptbc_b32
run a_lptbc_b24        env GATE_B=24 LH_LR=lptbc  python gate_lc_speed_equivalence.py compare c512_222_global c512_222_lptbc_b24
run a_global_b24       env GATE_B=24 LH_LR=global python gate_lc_speed_equivalence.py compare c512_222_global c512_222_global_b24
run a_fd_lptbc         env GATE_B=32 LH_LR=lptbc  python gate_lc_grad_fd_smooth.py
# ---- B: the production 2 x 2 x 1 plane (1024 x 1024 x 512): the lptbc window wraps in z
export LH_NZ=1
run b_ref_global_221   env GATE_B=32 LH_LR=global python gate_lc_speed_equivalence.py save    c512_221_global
run b_lptbc_221        env GATE_B=32 LH_LR=lptbc  python gate_lc_speed_equivalence.py compare c512_221_global c512_221_lptbc_b32
# ---- C: HMC smoke on 2 x 2 x 2 (mock, probe level Fishers, fixed step 0.01, 3 trajectories x 8 leapfrogs)
export LH_NZ=2 LA_MODE=hmc LA_HMC_N=3 LA_HMC_L=8 LA_HMC_ADAPT=0 LA_HMC_EPS0=0.01 LA_SMOKE=1 LA_AUTORESUME=0 LA_MASS_REFRESH= LA_STRIDE=1
run c_hmc_global       env LH_LR=global python lightcone_map_sharded.py 512 32 lptbc_stress_hmc_c512_global
run c_hmc_lptbc        env LH_LR=lptbc  python lightcone_map_sharded.py 512 32 lptbc_stress_hmc_c512_lptbc
echo "--- HMC trajectories (global, then lptbc):"; grep -h "traj \|\[hmc\] start\|kurt" $O/c_hmc_global.log $O/c_hmc_lptbc.log | tail -20
echo "=== $(date) done"
