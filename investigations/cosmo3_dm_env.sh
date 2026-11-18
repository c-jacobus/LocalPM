# SAMPLING_RESULTS 9.72: fixed-phase dark-matter-only inference (cosmo3_dm_fixed.py): the periodic split forward at z = 0.2 on ph3001's 500 Mpc/h box, CAMB
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export OM_FORWARD=split OM_RES=256 OM_BOX=500.0 OM_NC=256 OM_BUF=16 OM_LO=0.1 OM_HI=0.7 OM_TRUE=0.31522 OM_COSMO=abacus_c000 OM_A_END=0.8333333333333334 OM_WORDER_NB=2
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table.npz
