export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
source cosmo3_jh128_env.sh; source cosmo3_jh_dm_L2_env.sh
export MU_RUN=jdm_self_L2_rc MU_J_DSEED=1000 MU_J_NIT=300 MU_J_B=1 MU_J_INT=split MU_J_RESUME=1 MU_J_START=warm MU_J_LJIT=1 MU_J_CAL2=1
export CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MU_J_Y0=1.0,-1.2,1.2 MU_J_L=24 MU_J_EPS=0.06 MU_J_WARM=40 MU_J_SEED=7
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs
