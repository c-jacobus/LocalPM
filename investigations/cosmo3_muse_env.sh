# SAMPLING_RESULTS 9.89: MUSE on the galaxy field -- the 9.88 SBC pilot's target (potential-width HEFT, level-3 pyramid, coefficients marginalised,
# cb CAMB, 1x mesh) in plain whitened phases; OM_DATA_FILE only feeds the startup comparison against the Abacus ph3001 galaxy field.
R=/pscratch/sd/c/cjacobus/hyppm_runs; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh
export OM_FOG_KERNEL=virial OM_VIR_ALPHA=0.6 OM_VIR_D0=60 OM_VIR_RCELLS=4 OM_VIR_FS=1.0 OM_MF=1 C3_CAMB=$R/cosmo3_pk_sat/camb_table_cb.npz
export OM_PARAM=whitened OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_SEED=0 OM_DATA_FILE=$R/cosmo3_dm/sbc_data_ph3001.npz
