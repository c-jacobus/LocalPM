# SAMPLING_RESULTS 9.45: HEFT field-level chains on the Abacus sat HOD, coefficients marginalised on the mean-1 form, physical prior centred on the train-box calibration (9.44)
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export OM_FORWARD=split OM_BIAS_MARG=1 OM_BM_MEAN1=1 OM_RES=256 OM_BOX=500.0 OM_NC=256 OM_BUF=16 OM_TRACER=heft OM_FOG_KERNEL=exact OM_PAINT_CHUNK=1048576 OM_LIK_GPYR=3
export OM_LO=0.1 OM_HI=0.7 OM_TRUE=0.31522 OM_COSMO=abacus_c000 OM_A_END=0.8333333333333334 OM_ABA_AMP=1.0177
export OM_C=0.17908,1.24808,0.47837,-0.10194,-2.00395 OM_BM_MU=0.17908,1.24808,0.47837,-0.10194,-2.00395 OM_BM_SD=5,0.2,0.1,0.1,0.5 OM_FS=0.2 OM_SIG=10.0
export OM_NBAR=4.62613e-04    # the measured residual power at k <= 0.2 (P_e 2162, 0.646 of Poisson), not the catalogue's density
