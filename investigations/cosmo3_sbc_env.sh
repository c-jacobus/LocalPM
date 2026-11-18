# SAMPLING_RESULTS 9.86: the REAL-DATA-LIKE pipeline for simulation-based calibration (no band terms, no truth): cosmo3.py run = joint HMC on
# (phases, theta) from a truth-free WF-CR start + coarse-to-fine anneal, potential-width HEFT, cb-normalised CAMB spectrum, 1x mesh.
R=/pscratch/sd/c/cjacobus/hyppm_runs; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh
export OM_FOG_KERNEL=virial OM_VIR_ALPHA=0.6 OM_VIR_D0=60 OM_VIR_RCELLS=4 OM_VIR_FS=1.0 OM_MF=1 C3_CAMB=$R/cosmo3_pk_sat/camb_table_cb.npz
export OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_NLEAP=10 OM_EPS_MAX=0.1 OM_EPS0=0.03 C3_MASS_FLOOR=3 C3_MASS_AT=25,50,100,150
export OM_START_OM=0.27 OM_ANNEAL=4:15,3:25 C3_HOLD=20 OM_SEED=0
