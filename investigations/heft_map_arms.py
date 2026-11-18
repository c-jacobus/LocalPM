"""REALISTIC_HALO_MODEL.md 7.25: the env settings of the three MAP arms from the small-box calibration and the bias scan.
    python heft_map_arms.py CALIB_JSON ORTHO_JSON SCAN_ORTHO_JSON G   -> prints shell exports for arms A, B, C"""
import json
import sys
from pathlib import Path
import numpy as onp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.tracer.heft_local import raw_to_ortho

cal, orth, scan, g = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), float(sys.argv[4])
fit = cal["fits"]["HEFT_local_FoG"]
c_raw, fs, sg1 = fit["coef"], fit["f_s"], fit["sigma_at_a1"]
c_ort = raw_to_ortho(c_raw, orth, g)
rows = [r for r in scan["variants"]["plain"] if 0.1 <= r["kmax"] <= 0.4]
# SCAN_JSON is the RAW-basis scan: express its rows in the mean-subtracted basis (ORTHO_JSON) before measuring the wander
cs = onp.array([raw_to_ortho(r["c"], orth, g) for r in rows])
sd = onp.maximum(0.5 * (cs.max(0) - cs.min(0)), 0.05)     # the coefficients' own wander over k_max = 0.1-0.4
fmt = lambda v: ",".join(f"{x:.6f}" for x in v)
print(f"export ARM_FS={fs} ARM_SIG={sg1:.4f}")
print(f"export ARM_C_RAW={fmt(c_raw)}")
print(f"export ARM_C_ORT={fmt(c_ort)}")
print(f"export ARM_SD_ORT={fmt(sd)}")
