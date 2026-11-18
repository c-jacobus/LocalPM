#!/bin/bash
# SAMPLING_RESULTS 9.53: closure of the 9-parameter prior, when its sims are done
F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; until [ $(ls $F/sbc3/mk*_w?.npz 2>/dev/null | wc -l) -ge 96 ] && [ $(ls $F/sbc302/mk*_w?.npz 2>/dev/null | wc -l) -ge 48 ]; do sleep 15; done
cd /global/u1/c/cjacobus/LocalPM/investigations; export C3P_EMU=$F/emu_local_d3.npz C3P_K2=1
C3P_PRIOR_FILE=$R/prior2_frozen_k0.3.json ./cosmo_prior_sbc.sh clk2 30000 0.3 sbc3 & C3P_PRIOR_FILE=$R/prior2_frozen_k0.2.json ./cosmo_prior_sbc.sh clk2 30000 0.2 sbc302 & wait; date
