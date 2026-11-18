#!/bin/bash
# One observation's targeted round (cosmo3_sbi_round2.py, SAMPLING_RESULTS 9.120):  cosmo3_sbi_round2_run.sh TAG K SIM P0 GPU [N] [END_EPOCH]
#   TAG, K, SIM, P0: a line of `cosmo3_sbi_round2.py prep` (the proposal is $R/cosmo3_sbi_<TAG>_<K>/prop.npz); RES / SRCBANK from the environment
#   (default 128, g128_k03). Stages, each resumable: (1) N simulations at the proposal's draws, 12 steps; (2) the observation (bank simulation SIM)
#   compressed at the re-centred fiducial with the 2-step forward; (3) the N simulations compressed the same way. Checkpoints R2_CHECK (20,40,80).
TAG=$1; K=$2; SIM=$3; P0=$4; GPU=$5; N=${6:-300}; END=${7:-9999999999}; D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_${TAG}_$K
export RES=${RES:-128}; SRCBANK=${SRCBANK:-g128_k03}; CH=${R2_CHECK:-20,40,80}
common() { source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_sbi_env.sh >/dev/null 2>&1; export CUDA_VISIBLE_DEVICES=$GPU OM_END_TIME=$END SB_P0=$P0 SB_CHECK=$CH; }
( export NP=12; common; SB_RUN=${TAG}_$K SB_PROP=$D/prop.npz SB_SEED0=$(( 1000000 * (K + 1) )) SB_N=$N python cosmo3_sbi_score.py gen ) >> $D/log 2>&1
( export NP=2;  common; SB_RUN=${TAG}_${K}_obs SB_SRC=$SRCBANK SB_I0=$SIM SB_N=$(( SIM + 1 )) python cosmo3_sbi_score.py comp ) >> $D/log 2>&1
( export NP=2;  common; SB_RUN=${TAG}_$K SB_N=$N python cosmo3_sbi_score.py comp ) >> $D/log 2>&1
