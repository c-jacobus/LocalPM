"""Which memory layout the build picks on THIS device at the GIVEN force mesh (2026-11-04: LH_MF is explicit, default 1; the memory
layout -- resident caches + fused backward, or parked caches + 3-call backward -- adapts to the device): builds the model, prints the
[build] memory-layout line (the compiled plans and the device budget), runs nothing.   LH_MF=2 BENCH_C=512 python check_mem_layout.py"""
import os
from hyppm.lightcone import lightcone_hmc_mosaic as LH
Mdl = LH.build(int(os.environ.get("BENCH_C", 512)), int(os.environ.get("BENCH_B", 32)))
