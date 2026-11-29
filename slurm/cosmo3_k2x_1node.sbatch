#!/bin/bash
#SBATCH --job-name=k2x
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2x-%j.out
# SAMPLING_RESULTS 9.175: the UPGRADED truth-free joint HMC under the recalibrated (K2) noise, 15.6 Mpc/h, 4 chains, one per GPU, resumable (chain afterany).
#   * the cosmology prior = the Gaussian of the same data's P(k)-only posterior (K2_PKPRIOR, default 1; recorded in the chain file)
#   * start: theta = a draw of that P(k) posterior (a different one per chain), the phases = the Laplace draw about the data MAP carried to that theta by the
#     move's own map, then XFZ trajectories with theta held (phases settle at that cosmology) before theta is released
#   * trajectories of XL leapfrog steps (jittered 0.5-1.5 x). 9.175: long ones (192 / 768) were TESTED and move theta no further per gradient; no fixed
#     map of the cosmology move reaches beyond ~0.45 y along the degenerate axis either (v0 .. v7, reach test) -- the chains are slow there, plan for it
#   * plain coordinates (no response-MAP shift: the +- MAPs are not converged, 9.174), cosmology-only moves after every trajectory (K2_TMAP)
# No MAP / mass stage: map_*.npz, cal.json, cal2.json are COPIED from XSRC (a k2_* run of the SAME data and likelihood, 9.174).
#   sbatch --export=ALL,XRUN=k2x_self1000,XSRC=k2_self1000,DSEED=1000 slurm/cosmo3_k2x_1node.sbatch
#   Abacus: add DATA=<npz>,K2_PKID=3001,K2_KERNEL=lap_lap2
# env: XRUN, XSRC, DSEED (1000), DATA, XL (24), XFZ (40: the start releases ~4e4 of energy and the phases come back to equipartition over ~30 trajectories; theta released earlier runs to the box edge), XEPS (0.02), XWARM (40 adapted trajectories), NCH (4); K2_* pass to the env file.
# LagrangianCA, not hyperion: cosmo3_muse / omega_hmc_open import DISCO-DJ.
set -uo pipefail
: "${XRUN:?XRUN}" "${XSRC:?XSRC}"; export XRUN XSRC DSEED=${DSEED:-1000} DATA=${DATA:-} XL=${XL:-24} XFZ=${XFZ:-40} XEPS=${XEPS:-0.02} XWARM=${XWARM:-40} NCH=${NCH:-4} K2_PKPRIOR=${K2_PKPRIOR:-1}
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): run $XRUN from $XSRC seed $DSEED data ${DATA:-self-mock} L $XL freeze $XFZ"; nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 7200 ))
export JEND=$(( END_TS - 480 ))
cd /global/u1/c/cjacobus/LocalPM/investigations
source cosmo3_jh128_env.sh >/dev/null 2>&1
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; export MU_RUN=$XRUN MU_J_DSEED=$DSEED MU_J_NIT=900; JD=$R/cosmo3_muse_$XRUN/jhmc; mkdir -p $JD
[ -n "$DATA" ] && export MU_J_DATA=$DATA
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_k2_env.sh
for f in cal.json cal2.json map_base.npz map_p0.npz map_m0.npz map_p1.npz map_m1.npz map_p2.npz map_m2.npz; do [ -f $JD/$f ] || cp $R/cosmo3_muse_$XSRC/jhmc/$f $JD/; done
[ -f $JD/map_base.npz ] && [ -f $JD/cal2.json ] || { echo "no MAP / masses in $XSRC"; exit 1; }
rm -f $JD/chain_c*.lock
export MU_J_PKSTART_SCALE=${XPKS:-0.5} MU_J_HY_START=1 MU_J_B=0 MU_J_INT=split MU_J_RESUME=1 MU_J_START=${XSTART:-fill} MU_J_LJIT=1 MU_J_CAL2=1 MU_J_SAMPLER=hmc MU_J_PKSTART=1 MU_J_TFREEZE=$XFZ MU_J_TMOVE_T0=$XFZ MU_J_HY_EQ_T=$XFZ
export XLA_PYTHON_CLIENT_PREALLOCATE=false MU_J_SAVE=1 MU_J_L=$XL MU_J_EPS=$XEPS MU_J_WARM=$XWARM MU_J_NT=1000000
for i in $(seq 0 $(( NCH - 1 ))); do CUDA_VISIBLE_DEVICES=$(( i % 4 )) MU_J_TAG=c$i MU_J_SEED=$(( DSEED * 10 + i )) OM_END_TIME=$JEND python cosmo3_muse.py jhmc >> $L/${XRUN}_c$i.log 2>&1 & done; wait
for i in $(seq 0 $(( NCH - 1 ))); do echo "c$i $(python -c "import json; print(len(json.load(open('$JD/chain_c$i.json'))['rec']))" 2>/dev/null || echo 0) trajectories"; done
echo "done $(date)"
