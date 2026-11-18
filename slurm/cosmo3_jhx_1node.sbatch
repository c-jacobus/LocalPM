#!/bin/bash
#SBATCH --job-name=hyppm-jhx
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jhx-%j.out
# SAMPLING_RESULTS 9.134: the truth-free joint HMC of 9.132 (cosmo3_muse.py jmap / jcal / jhmc; investigations/cosmo3_jh128_env.sh) as ONE resumable job
# for any grid or data set. Every stage is skipped when its files exist, so chain short jobs:  sbatch --dependency=afterany:<prev> ... (never two at once).
#   self-mock, 256^3 / 1 Gpc/h:  RES=256 XRUN=jh256_k03 OBS=jh256 OBSCHECK=40,80,120 NCH=4 WPG=1 NITMAP=300 sbatch --export=ALL slurm/cosmo3_jhx_1node.sbatch   (values with commas: via the environment)
#   Abacus ph3001 at 128^3:      sbatch --export=ALL,RES=128,XRUN=jhaba3001_k03,DATA=$PSCRATCH/hyppm_runs/cosmo3_sbi_aba128/sim_03001.npz,NCH=8,WPG=2 slurm/...
# env: RES (cosmo3_sbi_env.sh), XRUN (run name -> $PSCRATCH/hyppm_runs/cosmo3_muse_<XRUN>/jhmc), DSEED (1000), DATA (external npz; else the self-mock),
#      OBS (SBI-format copy of the self-mock -> cosmo3_sbi_<OBS>, compressed with SB_CHECK=OBSCHECK [+ SB_RESTART=OBSRESTART]), NCH chains, WPG processes
#      per GPU, NITMAP (response-MAP iterations), NB (burn-in trajectories, 90), LS (sampling trajectory length, 24; burn-in is always 24 with HMC).
#      9.135: SAMPLER=hmc|mclmc for the sampling stage (EPSMC 0.045), MIX=1 keeps odd chains on HMC; MU_J_NMARG=1 (c_delta2 / c_s2 / c_lap marginalised under
#      the calibrated prior) and MU_J_NOISE=1 (noise amplitude + slope sampled) pass through; with them set XFREE / XBOX / XSD / XDEL (MU_FREE, MU_J_BOX, MU_J_SD,
#      MU_HFD_DELTA after the env file).
# Stages: (0) OBS  (1) response MAPs, cold  (2) masses cal.json + cal2.json  (3) chains c0..: burn-in (L 24, warm draw, dispersed y0), then sampling.
set -uo pipefail
: "${XRUN:?XRUN}"; export RES=${RES:-128} XRUN DSEED=${DSEED:-1000} DATA=${DATA:-} OBS=${OBS:-} OBSCHECK=${OBSCHECK:-0,40,80} OBSRESTART=${OBSRESTART:-} NCH=${NCH:-4} WPG=${WPG:-1} NITMAP=${NITMAP:-400} NB=${NB:-90} LS=${LS:-24}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): RES $RES run $XRUN seed $DSEED data ${DATA:-self-mock} chains $NCH"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 7200 ))
export JEND=$(( END_TS - 480 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; export MU_RUN=$XRUN MU_J_DSEED=$DSEED MU_J_NIT=$NITMAP MU_J_S0=$R/cosmo3_sbi_jh128/s0_zero_$OM_RES.npy; JD=$R/cosmo3_muse_$XRUN/jhmc; L=$R/jh128_logs; mkdir -p $JD $L
  [ -n "$DATA" ] && export MU_J_DATA=$DATA
  [ -n "${XFREE:-}" ] && export MU_FREE=$XFREE; [ -n "${XBOX:-}" ] && export MU_J_BOX="$XBOX"; [ -n "${XSD:-}" ] && export MU_J_SD=$XSD; [ -n "${XDEL:-}" ] && export MU_HFD_DELTA=$XDEL
  [ -n "${XALPHA:-}" ] && export OM_VIR_ALPHA=$XALPHA
  [ -n "${XRCELLS:-}" ] && export OM_VIR_RCELLS=$XRCELLS
  [ -n "${XD0:-}" ] && export OM_VIR_D0=$XD0
  [ -n "${XENV:-}" ] && source $XENV
  [ -n "${XP0:-}" ] && export MU_P0=$XP0      # 9.142: expansion point / held coefficients other than those of the env file, e.g. the Abacus-refit HEFT means -- KM is the k cut, cosmo3_sbi_env.sh
  NFR=$(echo $MU_FREE | tr "," "\n" | wc -l); NMAP=$(( 1 + 2 * NFR )); PAD=""; for q in $(seq 5 $NFR); do PAD="$PAD,0"; done      # extra sampled parameters start at their expansion point
  smp() { if [ "${MIX:-0}" = 1 ] && [ $(( $1 % 2 )) = 1 ]; then echo hmc; else echo ${SAMPLER:-hmc}; fi; }                          # MIX=1: odd chains stay HMC (cross-check)
  eps() { [ "$(smp $1)" = mclmc ] && echo ${EPSMC:-0.045} || echo ${EPSH:-0.06}; }                                                  # EPSH=auto: keep the step the burn-in adapted (larger grids)
  [ -f $MU_J_S0 ] || python -c "import numpy as np; np.save(\"$MU_J_S0\", np.zeros(($OM_RES,) * 3))"
  if [ -n "$OBS" ] && [ ! -f $R/cosmo3_sbi_$OBS/t_00000.npz ]; then                      # (0) the same mock for the SBI bank (alone on GPU 0, before anything else)
    ( export CUDA_VISIBLE_DEVICES=0 SB_RUN=$OBS SB_CHECK=$OBSCHECK; [ -n "$OBSRESTART" ] && export SB_RESTART=$OBSRESTART; SB_N=0 python cosmo3_jh_obs.py $DSEED; SB_N=1 SB_SAVE_S=1 python cosmo3_sbi_score.py comp ) > $L/${XRUN}_obs.log 2>&1
  fi
  for l in $JD/map_*.lock; do [ -f "$l" ] && [ ! -f "${l%.lock}.npz" ] && rm -f "$l"; done    # stale claims of a killed job
  if [ "$(ls $JD | grep -c "map_.*npz")" -lt $NMAP ]; then                                    # (1)
    for w in $(seq 0 $(( 4 * WPG - 1 ))); do CUDA_VISIBLE_DEVICES=$(( w % 4 )) OM_END_TIME=$JEND python cosmo3_muse.py jmap > $L/${XRUN}_jmap$w.log 2>&1 & sleep 3; done; wait
  fi
  wait; echo "response MAPs: $(ls $JD | grep -c "map_.*npz") of $NMAP  ($(date))"; [ "$(ls $JD | grep -c "map_.*npz")" -lt $NMAP ] && exit 0
  export MU_J_B=1 MU_J_INT=split MU_J_RESUME=1 MU_J_START=${XSTART:-warm} MU_J_LJIT=1
  if [ ! -f $JD/cal2.json ] || ! grep -q Hy_shift $JD/cal.json 2>/dev/null; then                 # (2)
    CUDA_VISIBLE_DEVICES=0 MU_J_CAL2=0 MU_J_TAG=cal python cosmo3_muse.py jcal > $L/${XRUN}_jcal.log 2>&1 &
    CUDA_VISIBLE_DEVICES=1 MU_J_CAL2=0 MU_J_CALMU=4 MU_J_TAG=calmu python cosmo3_muse.py jcal > $L/${XRUN}_jcalmu.log 2>&1 & wait
  fi
  [ -f $JD/cal2.json ] || { echo "mass calibration failed"; exit 1; }; export MU_J_CAL2=1
  Y0=("1.0,-1.2,1.2,0.8" "-1.0,1.2,-1.2,-0.8" "0.5,-0.6,0.7,-1.0" "-0.5,0.6,-0.7,1.0" "0.3,0.2,-0.3,0.5" "-0.3,-0.2,0.3,-0.5" "0.8,-1.0,1.0,0.0" "-0.8,1.0,-1.0,0.0")
  [ "${XSTART:-warm}" = map ] && Y0=("0,0,0,0" "0,0,0,0" "0,0,0,0" "0,0,0,0" "0,0,0,0" "0,0,0,0" "0,0,0,0" "0,0,0,0")
  nrec() { python -c "import json; print(len(json.load(open(\"$JD/chain_c$1.json\"))[\"rec\"]))" 2>/dev/null || echo 0; }
  n0=$(nrec $(( NCH - 1 )))
  if [ "$n0" -lt "$NB" ]; then                                                               # (3a) burn-in, 24-step trajectories
    for i in $(seq 0 $(( NCH - 1 ))); do CUDA_VISIBLE_DEVICES=$(( i % 4 )) MU_J_TAG=c$i MU_J_Y0=${Y0[$i]}$PAD MU_J_L=24 MU_J_EPS=0.06 MU_J_WARM=40 MU_J_NT=$(( NB - n0 + 9 )) MU_J_SEED=$(( DSEED * 10 + i )) OM_END_TIME=$JEND python cosmo3_muse.py jhmc >> $L/${XRUN}_c$i.log 2>&1 & done; wait
  fi
  [ "$(nrec $(( NCH - 1 )))" -lt "$NB" ] && { echo "burn-in unfinished ($(nrec 0) trajectories)"; exit 0; }
  for i in $(seq 0 $(( NCH - 1 ))); do EP=$(eps $i); PIN=""; [ "$EP" != auto ] && PIN="MU_J_EPS_PIN=$EP"; env $PIN CUDA_VISIBLE_DEVICES=$(( i % 4 )) MU_J_TAG=c$i MU_J_SAMPLER=$(smp $i) MU_J_L=$LS MU_J_WARM=0 MU_J_NT=1000000 MU_J_SEED=$(( DSEED * 10 + i )) OM_END_TIME=$JEND python cosmo3_muse.py jhmc >> $L/${XRUN}_c$i.log 2>&1 & done; wait   # (3b)
  for i in $(seq 0 $(( NCH - 1 ))); do echo "c$i $(nrec $i) trajectories"; done'
echo "done $(date)"
