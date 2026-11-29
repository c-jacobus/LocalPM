#!/bin/bash
# Download the CAMELS 1P set used to calibrate our sub-grid parameters against each code's own astrophysical parameters
# (FLUID_RESULTS sec 21). The 1P runs share seed 67 (CV_0 is seed 1), so the 1P ICs are needed too. Resumable (curl -C -), in priority
# order: ICs, DM-only fiducials, hydro fiducials, the 0.25x / 4x runs of A_SN1 / A_AGN1 / A_SN2 / A_AGN2 (p3..p6), then the 0.5x / 2x runs.
# Local layout: $DATA/<Code>_1P_<run>/snapshot_090.hdf5, $DATA/<Code>DM_1P_p1_0/..., $DATA/1P_ICs/ics.*
DATA=/pscratch/sd/c/cjacobus/ext_data/camels
B=https://users.flatironinstitute.org/~camels/Sims
UA=generic-client
get() {   # url dest
  mkdir -p "$(dirname "$2")"
  for t in 1 2 3; do
    curl -s -f -L -C - -A $UA -o "$2" "$1" && { echo "ok $(basename $(dirname $2))/$(basename $2) $(du -h $2 | cut -f1)" >> $DATA/dl_1p.log; return 0; }
    sleep 10
  done
  echo "FAIL $1" >> $DATA/dl_1p.log
}
declare -A REMOTE=( [TNG]=IllustrisTNG [SIMBA]=SIMBA [Astrid]=Astrid )
# 1. ICs (identical for all three codes: seed 67, same 2LPTic)
for f in $(curl -s -A $UA "$B/IllustrisTNG/1P/1P_p1_0/ICs/" | grep -oE 'href="(ics\.[0-9]+|2LPT\.param|Pk_m_z=0\.000\.txt|inputspec_ics\.txt)"' | sed 's/href="//;s/"//'); do
  get "$B/IllustrisTNG/1P/1P_p1_0/ICs/$f" "$DATA/1P_ICs/$f"
done
# 2-3. DM-only and hydro fiducials
for c in TNG SIMBA Astrid; do
  get "$B/${REMOTE[$c]}_DM/1P/1P_p1_0/snapshot_090.hdf5" "$DATA/${c}DM_1P_p1_0/snapshot_090.hdf5"
  get "$B/${REMOTE[$c]}/1P/1P_p1_0/snapshot_090.hdf5" "$DATA/${c}_1P_p1_0/snapshot_090.hdf5"
done
# 4-5. astrophysical parameters
for vals in "n2 2" "n1 1"; do
  for c in TNG SIMBA Astrid; do
    for p in 3 4 5 6; do
      for v in $vals; do
        get "$B/${REMOTE[$c]}/1P/1P_p${p}_${v}/snapshot_090.hdf5" "$DATA/${c}_1P_p${p}_${v}/snapshot_090.hdf5"
      done
    done
  done
done
echo DONE >> $DATA/dl_1p.log
