#!/bin/bash
# after the extra closure sims: the old-emulator baseline on all of them, at both k_max
F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; until [ $(ls $F/sbc/mk*_w?.npz | wc -l) -ge 96 ] && [ $(ls $F/sbc02/mk*_w?.npz | wc -l) -ge 48 ]; do sleep 15; done
cd /global/u1/c/cjacobus/LocalPM/investigations; ./cosmo_prior_sbc.sh sbc 16000 0.3 sbc & ./cosmo_prior_sbc.sh sbc 16000 0.2 sbc02 & wait
