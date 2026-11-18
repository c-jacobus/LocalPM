#!/bin/bash
#SBATCH --job-name=hyppm-omega-persmoke
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-periodic-smoke-%j.out
# SAMPLING_RESULTS.md 9.11: smoke for the periodic-box chains. GPU0: 192^3 (375 Mpc/h), GPU1: 160^3 (312.5 Mpc/h), each the
# full chain path (Wiener CR + CG shear at 100 iterations, then 3 trajectories) with peak GPU memory tracked. Writes the
# largest passing RES (< 37 GB peak, no error) to $R/omega_periodic_res.txt; exits 0 only if one passed (the series
# depends on it with afterok and reads that file).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
rm -f $R/omega_periodic_res.txt
one() {  # GPU RES
  local B; B=$(python3 -c "print($2*250/128)")
  rm -rf $R/omega_hmc_psmoke$2
  local G="OM_RES=$2 OM_BOX=$B OM_NC=$2 OM_BUF=16 OM_PARAM=whitened OM_TRACER=heft OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none \
OM_FISHER=$R/omega_fisher_per$2_g2.npy OM_LO=0.1 OM_HI=0.7 OM_TAG=psmoke$2 OM_CHAIN=0"
  ( env CUDA_VISIBLE_DEVICES=$1 $G OM_SV_START=wfcr_pcg OM_SV_OM=0.2708 OM_SV_C=cg OM_SV_N0=0 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=100 OM_SV_MTH=300 \
        python omega_hmc_open.py shearval > $L/omega-psmoke$2-sv-$SLURM_JOB_ID.out 2>&1 && \
    env CUDA_VISIBLE_DEVICES=$1 $G OM_SHEAR_STATE=$R/omega_hmc_psmoke$2/chain0/shear_state.npz OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 \
        OM_HOLD_MIN=30 OM_SV_MTH=300 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=20 OM_INTERWEAVE=0 OM_FRAME_EVERY=100000 \
        OM_SNAP_EVERY=10 OM_ITERS=3 python omega_hmc_open.py run > $L/omega-psmoke$2-run-$SLURM_JOB_ID.out 2>&1 ) &
  local P=$! peak=0 m
  while kill -0 $P 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1); [ "$m" -gt "$peak" ] && peak=$m; sleep 3; done
  wait $P; local rc=$?
  local n; n=$(grep -c '^\[run\] it' $L/omega-psmoke$2-run-$SLURM_JOB_ID.out 2>/dev/null || echo 0)
  echo "RES $2: rc $rc, trajectories $n, peak GPU memory $peak MiB"
  [ $rc -eq 0 ] && [ "$n" -ge 3 ] && [ $peak -lt 37000 ] && echo $2 >> $R/omega_periodic_res.pass
}
rm -f $R/omega_periodic_res.pass
one 0 192 & one 1 160 &
wait
if [ -s $R/omega_periodic_res.pass ]; then sort -n $R/omega_periodic_res.pass | tail -1 > $R/omega_periodic_res.txt; echo "chosen RES $(cat $R/omega_periodic_res.txt)"; exit 0; fi
echo "no size passed"; exit 1
