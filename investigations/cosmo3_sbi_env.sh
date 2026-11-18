# Environment of the score-compression SBI runs (cosmo3_sbi_score.py), SAMPLING_RESULTS 9.115: source it, then set CUDA_VISIBLE_DEVICES.
#   RES=128 (default; 500 Mpc/h, k cut 0.3, 12 steps), RES=64 (500 Mpc/h, k cut 0.2), RES=256 (1000 Mpc/h, same 3.9 Mpc/h cells, k cut 0.3),
#   RES=384 (1500 Mpc/h), RES=512 (2000 Mpc/h); KM / NP override the cut and the BullFrog step count. The preconditioner files are the shell average of the measured
#   256^3 / 500 Mpc/h Fisher evaluated on each grid's own |k| (a whitened mode's Fisher depends on |k|, not on the volume).
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_muse_env.sh
R_=${RES:-128}; F_=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per
export OM_VIR_SMOOTH=1.5 OM_RES=$R_ OM_NC=$R_ OM_NP=${NP:-12} MU_PRE=masked
case $R_ in
  64)  export OM_BOX=500.0  OM_LIK_KMASK=${KM:-0.2} OM_FISHER=${F_}64_heft_abacus_g3_from256.npy ;;
  128) export OM_BOX=500.0  OM_LIK_KMASK=${KM:-0.3} OM_FISHER=${F_}128_b500_heft_abacus_g3_from256.npy ;;
  256b500) export OM_RES=256 OM_NC=256 OM_BOX=500.0 OM_LIK_KMASK=${KM:-0.3} OM_FISHER=${F_}256_heft_abacus_g3.npy ;;   # the Abacus-calibrated grid (1.95 Mpc/h cells)
  256) export OM_BOX=1000.0 OM_LIK_KMASK=${KM:-0.3} OM_FISHER=${F_}256_b1000_heft_abacus_g3_from256.npy ;;
  384) export OM_BOX=1500.0 OM_LIK_KMASK=${KM:-0.3} OM_FISHER=${F_}384_b1500_heft_abacus_g3_from256.npy ;;
  512) export OM_BOX=2000.0 OM_LIK_KMASK=${KM:-0.3} OM_FISHER=${F_}512_b2000_heft_abacus_g3_from256.npy ;;
  *) echo "cosmo3_sbi_env.sh: RES=$R_ not set up"; return 1 ;;
esac
unset OM_DATA_FILE OM_LIK_GPYR
