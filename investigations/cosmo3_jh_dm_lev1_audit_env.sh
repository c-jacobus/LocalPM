# 9.178 smoothing-scale audit: the K2 env at pyramid level 1 (0 = no smoothing), with the L2 fine-level noise model at every level (self-mocks only)
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_k2_env.sh >/dev/null
export OM_LIK_GPYR=1 OM_NBAR=$(python -c "import json; print(json.load(open('/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128/noise_k2_mf2.json'))['L2']['nbar'])") OM_NOISE_K2=$(python -c "import json; print(json.load(open('/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128/noise_k2_mf2.json'))['L2']['c'])")
[ -f /pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_b500_dm_mf2_pyrL1.npy ] && export OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_b500_dm_mf2_pyrL1.npy
