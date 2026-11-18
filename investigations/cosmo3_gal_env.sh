# SAMPLING_RESULTS 9.81 / 9.84: galaxy fixed-phase field / P(k) likelihoods at 1x on the cb-normalised phases.
#   usage: source cosmo3_gal_env.sh heft | heftmix | s3
# 2026-11-05 (user: "adopt the potential-FoG instead of the kernel as default"): `heft` IS NOW HEFT WITH THE POTENTIAL LOS WIDTH
#   (9.76 threshold: sigma = 0.6 sqrt((D_4 - 60)_+ / 3), D_4 the forward's own potential-well depth at R = 4 cells, all particles, frozen draws)
#   and carries the tag `heftthr`, so it uses the heftthr calibration files (galnoise_heftthr_*, bandcovj_heftthr_*, galpkcov_heftthr_*).
#   `heftmix` = the old Gaussian-mixture FoG kernel (f_s 0.30, sigma 7), tag `heft` (its files keep their names). `heftthr` = alias of `heft`.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
T_=$1; [ "$T_" = heftthr ] && T_=heft
case "$T_" in
  s3)      source cosmo3_s3_env.sh; unset OM_NOISE_SHAPE; TAG_=s3 ;;
  heftmix) source abacus_heft_chain_env.sh; export OM_FS=0.30 OM_SIG=7 OM_FOG_KERNEL=exact OM_VIR_D0=0; TAG_=heft ;;
  heft)    source abacus_heft_chain_env.sh; export OM_FOG_KERNEL=virial OM_VIR_ALPHA=0.6 OM_VIR_D0=60 OM_VIR_RCELLS=4 OM_VIR_FS=1.0 OM_SEED=0; TAG_=heftthr ;;
  *) echo "cosmo3_gal_env.sh: unknown tracer '$1' (heft | heftmix | s3)"; return 1 2>/dev/null || exit 1 ;;
esac
export OM_TRACER_GAL=$TAG_ OM_MF=1 OM_LIK_KMASK=0.4 C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz DM_BANDS=0,0.1,0.2,0.3 DM_SET=_$TAG_
