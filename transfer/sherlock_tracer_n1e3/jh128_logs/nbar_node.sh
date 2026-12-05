#!/bin/bash
# 9.186: tracer Fisher at several densities (b 0.3 free, level 2, self-mock 1000) + Poisson-pair chains at n = 1e-3, on one interactive node. $1 = stop time (unix)
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; E=/global/u1/c/cjacobus/LocalPM/investigations; END=$1
export TR_B=0.3 TR_FREE=1
solve() { # tag nbar j gpu
  REACH_ENV=$E/cosmo3_jh_tracer_env.sh TR_NBAR=$2 MU_J_RESP_FDE=3e-5 MU_J_RESP=$3 MU_J_RESP_NIT=150 $L/reach.sh trc_fish_$1_s1000 c0 $4 truth > $L/trc_fish_$1_s1000_$3.log 2>&1; }
fin() { REACH_ENV=$E/cosmo3_jh_tracer_env.sh TR_NBAR=$2 MU_J_RESP_FDE=3e-5 MU_J_FISH=1 $L/reach.sh trc_fish_$1_s1000 c0 $3 truth > $L/trc_fish_$1_s1000_F.log 2>&1; echo "Fisher $1 done $(date)"; grep -h "fish\]" $L/trc_fish_$1_s1000_F.log | tail -3; }
prep() { F=$R/cosmo3_muse_trc_fish_$1_s1000/jhmc; mkdir -p $F; cp -n $2/cal.json $2/cal2.json $F/; }
TR_NBAR=0.001 $L/tr_cal2.sh trc_cal_n1e3 0 > $L/trc_cal_n1e3_b.log 2>&1 & p1=$!
TR_NBAR=0.005 $L/tr_cal.sh trc_cal_n5e3 1 > $L/trc_cal_n5e3.log 2>&1 & p2=$!
TR_NBAR=0.0003 $L/tr_cal.sh trc_cal_n3e4 2 > $L/trc_cal_n3e4.log 2>&1 & p3=$!
prep b03 $R/cosmo3_muse_trc_cal/jhmc
( solve b03 0.05 0 3 & solve b03 0.05 1 3 & solve b03 0.05 2 1 & solve b03 0.05 3 2 & wait; fin b03 0.05 3 ) &
wait $p1; C=$R/cosmo3_muse_trc_cal_n1e3/jhmc; [ -f $C/cal2.json ] || echo "CAL n1e3 FAILED"
for i in 0 1 2 3; do sd=$((1000+i)); TR_NBAR=0.001 TR_POISLIK=1 INV_ENV=$E/cosmo3_jh_tracer_env.sh INV_CAL=$C INV_L=8 INV_RUN=trc_PPn3 $L/inv_chain.sh $sd $i $END >> $L/trc_PPn3_s$sd.log 2>&1 & done
prep n1e3 $C; ( for j in 0 1 2 3; do solve n1e3 0.001 $j $j & done; wait; fin n1e3 0.001 0 ) &
wait $p2; prep n5e3 $R/cosmo3_muse_trc_cal_n5e3/jhmc; ( for j in 0 1 2 3; do solve n5e3 0.005 $j $j & done; wait; fin n5e3 0.005 1 ) &
wait $p3; prep n3e4 $R/cosmo3_muse_trc_cal_n3e4/jhmc; ( for j in 0 1 2 3; do solve n3e4 0.0003 $j $j & done; wait; fin n3e4 0.0003 2 ) &
wait; echo "all done $(date)"
