# seeds 1001+ (9.159): 500 warm response iterations. 9.155 (warm response MAPs) -- 9.153: DM-only joint HMC, pyramid level 2, with the 2x SHORT-RANGE FORCE MESH (OM_MF=2: 256^3 force mesh for the 128^3 particles); source after cosmo3_jh128_env.sh (XENV).
# OM_NBAR = 1 / (the MF 2 forward's residual against Abacus ph3001 at the true phases in this level's cells, results/cosmo3_dmpyr_prep_mf2.json) -- calibrated at the truth.
export OM_MF=2 MU_DM=1 MU_LIK=pyr OM_LIK_GPYR=2 OM_NBAR=0.1435 MU_FREE=0,1,2 MU_J_SD=0.0017,0.02,0.006 MU_J_BOX="0.115,2.6,0.56;0.175,3.5,0.80"
export MU_P0=0.14302696453119998,3.0366466285505247,0.6736,0,0,0,0
export OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_b500_dm_mf2_pyrL2.npy MU_J_S0=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_jh128/s0_small_128.npy
export MU_J_WARMPM=1 MU_J_NITPM=500
# 9.161 (2026-11-18): cosmology-only Metropolis moves after every trajectory, from trajectory 150 on (phases settled); proposal shape = the P(k)-only
# posterior covariance of the same mock (cosmo3_dm_pk_baseline.py; external data: the seed-1000 mock's shape -- a proposal shape only, never in the target).
# The theta mass is re-measured at the resumed state by the sampler itself (MU_J_HY_EQ, default on).
export MU_J_TMOVE=${MU_J_TMOVE:-8} MU_J_TMOVE_T0=${MU_J_TMOVE_T0:-150}
_pkb=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm_pk_baseline_mf2/samples_${MU_J_DSEED:-1000}.npz
[ -n "${MU_J_DATA:-}" ] && _pkb=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm_pk_baseline_mf2/samples_1000.npz
[ -f "$_pkb" ] && export MU_J_PKPOST=${MU_J_PKPOST:-$_pkb}
