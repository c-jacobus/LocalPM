# 9.148: the S3 collapse tracer in the joint HMC (cosmo3_muse.py jmap / jcal / jhmc, MU_ALLOW_S3=1) on the 256^3 / 500 Mpc/h grid: source AFTER cosmo3_jh128_env.sh with RES=256b500
# (slurm/cosmo3_jhx_1node.sbatch: XENV=<this file>). theta free, the 7 channel coefficients held at the true-phase fit (results/cosmo3_truephase_256_s3.json).
export MU_ALLOW_S3=1 OM_TRACER=s3 OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_BM_MEAN1=0 OM_BM_FIX= OM_S3_REMAT=1
export OM_BM_MU=0.898,-0.003,-0.077,-0.016,1.204,2.540,0.235 OM_BM_SD=0.25,0.25,0.4,0.3,0.35,0.6,0.1
export MU_P0=0.14302696453119998,3.0366466285505247,0.6736,0.898,-0.003,-0.077,-0.016,1.204,2.540,0.235 MU_FREE=0,1,2 MU_J_SD=0.0086,0.098,0.031 MU_J_BOX="0.115,2.6,0.56;0.175,3.5,0.80"
export MU_HFD_DELTA=0.006,0.1,0.013,0.05,0.05,0.05,0.05,0.05,0.05,0.05
