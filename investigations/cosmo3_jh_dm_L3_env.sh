# 9.152: DM-only (real-space matter, no galaxies) joint HMC with the pyramid likelihood at level 3; source after cosmo3_jh128_env.sh (XENV of slurm/cosmo3_jhx_dm_2gpu.sbatch).
# OM_NBAR = 1 / (the forward's residual against Abacus ph3001 at the TRUE phases, averaged in this level's cells: results/cosmo3_dmpyr_prep.json) -- calibrated at the truth.
export MU_DM=1 MU_LIK=pyr OM_LIK_GPYR=3 OM_NBAR=0.1051 MU_FREE=0,1,2 MU_J_SD=0.0086,0.098,0.031 MU_J_BOX="0.115,2.6,0.56;0.175,3.5,0.80"
export MU_P0=0.14302696453119998,3.0366466285505247,0.6736,0,0,0,0
export OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_b500_dm_pyrL3.npy MU_J_SD=0.0017,0.02,0.006
export MU_J_S0=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_jh128/s0_small_128.npy
