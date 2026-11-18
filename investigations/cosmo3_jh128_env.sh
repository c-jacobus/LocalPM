# Joint HMC over (theta + b1, phases) on the 128^3 / 500 Mpc/h / k <= 0.3 self-mock at the SBI fiducial (SAMPLING_RESULTS 9.132): source, set CUDA_VISIBLE_DEVICES.
# Same model, data definition and prior box as the SBI bank g128_k03 (cosmo3_sbi_env.sh): flat prior in the box, b1 Gaussian prior sd 5 about the calibrated value = flat over the box to 0.4%.
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_sbi_env.sh
export OM_BM_SD=5,5,0.1,0.1,0.5 MU_RUN=jh128_k03 MU_FREE=0,1,2,3 MU_J_DSEED=1000 MU_J_NIT=400 \
       MU_P0=0.14302696453119998,3.0366466285505247,0.6736,1.24808,0.47837,-0.10194,-2.00395 \
       MU_J_S0=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_jh128/s0_start.npy \
       MU_J_BOX="0.115,2.6,0.56,1.0;0.175,3.5,0.80,1.45"
