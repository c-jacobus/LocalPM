"""2026-11-02 code audit: put the CURRENT production forward (quijote_hr_matched_forward.py's fid512 record: one C = 512 + 24 chunk,
G = 8 ghost layer, convf force, CIC source, 12 BullFrog steps from 2LPT at a = 0.1, CIC) into the matched-IC benchmark table with
the production chunk's measured cost (bench_lc_chunk512_full.py, BENCH_TAG=_audit_2026-11-02: full forward model = FFT-free ICs +
2LPT + N-body + lightcone crossing + HEFT painting, and its gradient). The field was produced by the same CIC + window-deconvolution
analysis (float32 on the GPU rather than float64: ~1e-6 per mode).
    cd investigations && python bench_import_production_delta.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512/delta_model_b24_g8_convf_c512_lp2_512.npy")
QH = json.load(open(REPO / "results" / "quijote_hr_matched_fid512_b24_g8_convf_c512_lp2.json"))
BENCH = json.load(open(REPO / "results" / "bench_lc_chunk512_full_audit_2026-11-02.json"))
LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else None
sections = None
if LOG and LOG.exists():                                   # LH_PROF=1 sections of the last repetition
    m = re.search(r"\[sections\] (.*)", LOG.read_text())
    if m:
        toks = m.group(1).split()
        sections = {toks[i]: float(toks[i + 1]) for i in range(0, len(toks) - 1, 2)}
meta = dict(code="HYP-PM (ours, production)", mesh="1x (512^3), open tile C = 512 + 24, G = 8, convf (multilevel open conv, 2LPT reference) + CIC",
            nstep=QH["run"]["n_p"], a_start=QH["run"]["a_ini"], start_state="2LPT", lpt="2LPT (FFT-free chunked ICs)", integrator="BullFrog",
            mass_assignment="CIC", pm_order=QH["run"]["pm_order"], lr_source=QH["run"]["lr_source"],
            t_forward=BENCH["t_forward_warm"], t_grad=BENCH["t_gradient_warm"], t_forward_first=BENCH["t_first"][0], t_grad_first=BENCH["t_first"][1],
            t_note="FULL production forward model on one A100-80GB: FFT-free IC synthesis from white noise + 2LPT + 12-step N-body + lightcone "
                   "crossing + HEFT painting; gradient = the reversible adjoint of all of it (bench_lc_chunk512_full.py, warm)",
            gpu_peak_gib=BENCH["gpu_peak_gib"], ic_sigma8=BENCH["ic_sigma8"], ic_sigma8_expected=BENCH["ic_sigma8_expected"],
            prof_sections=sections, hardware="1 A100-80GB", field_source=str(SRC), field_record="results/quijote_hr_matched_fid512_b24_g8_convf_c512_lp2.json")
mf = REPO / "results" / "bench_meta_ours_prod_convf_c512.json"
mf.write_text(json.dumps(meta, indent=1))
subprocess.run([sys.executable, str(REPO / "investigations" / "bench_codes_matched_ic.py"), "import", "ours_prod_convf_c512", str(SRC), str(mf)], check=True)
