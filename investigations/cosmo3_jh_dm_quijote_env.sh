# SAMPLING_RESULTS 9.171: the DM-only pyramid likelihood of the Abacus runs (cosmo3_jh_dm_mf2w_L2_env.sh) on the QUIJOTE fiducial sim: 256^3 particles in
# 1 Gpc/h (the same 3.9 Mpc/h spacing), 2x force mesh, z = 0 (QJ_Z=0.5: a = 2/3), Quijote's own fixed parameters (the default cosmology: Omega_b 0.049,
# n_s 0.9624, massless neutrinos) and a CAMB table at them (camb_table_quijote.py). Source alone (it sources the base files); then set CUDA_VISIBLE_DEVICES.
export RES=256; source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh >/dev/null 2>&1
export MU_J_DSEED=1000 MU_J_NIT=900
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w_L2_env.sh
R_=/pscratch/sd/c/cjacobus/hyppm_runs
export OM_COSMO= OM_TRUE=0.3175 OM_ABA_AMP=1 OM_A_END=$([ "${QJ_Z:-0}" = 0.5 ] && echo 0.6666666666666666 || echo 1.0) C3_CAMB=$R_/cosmo3_pk_sat/camb_table_quijote.npz
export OM_RES=256 OM_NC=256 OM_BOX=1000.0 OM_FISHER=$R_/omega_fisher_per256_b1000_heft_abacus_g3_from256.npy
export MU_P0=0.14299382175,3.060963,0.6711,0,0,0,0
unset MU_J_PKPOST MU_J_DATA MU_J_S0 OM_DATA_FILE
