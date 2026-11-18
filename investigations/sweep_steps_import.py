"""Import the 20 sweep fields (slurm/sweep_steps_fields.sbatch: fid512 harness, one C = 512 + 24 chunk, a = 0.1) into the shared matched-IC
analysis (bench_codes_matched_ic.py `import`) as rows sweep_np{N}_mf{M}_pgd{P}, each with its N-body-only timing (slurm/sweep_steps_timing.sbatch,
results/bench_lc_nbody_only_sweep_*.json) as t_forward / t_grad per Gpc^3. Then run `bench_codes_matched_ic.py compare` and plot_sweep_steps.py.
    python sweep_steps_import.py   (JAX_PLATFORMS=cpu is enough)"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
F = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
TMP = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/sweep_logs")
n_ok = 0
for n in (4, 8, 12, 16, 24):
    for m in (1, 2):
        for p in ("off", "on"):
            tag = ("b24_g8" + ("_mf2" if m == 2 else "") + (f"_np{n}" if n != 12 else "") + "_a0.1_convf_c512" + ("_pyr1.2" if m == 2 else "")
                   + "_lp2" + (f"_pgdlfa0.6k{n // 2}" if p == "on" else ""))
            d = F / f"delta_model_{tag}_512.npy"
            run = F / f"run_{tag}.json"
            if not d.exists():
                print("MISSING field", tag); continue
            tj = REPO / "results" / f"bench_lc_nbody_only_sweep_np{n}_mf{m}_pgd{p}.json"
            t = json.load(open(tj)) if tj.exists() else {}
            meta = dict(code="HYP-PM (ours), sweep", mesh=f"{m}x" + (" pyramid" if m == 2 else " convf") + ", one C = 512 + 24 open chunk, G = 8, CIC",
                        nstep=n, a_start=0.1, lpt="2LPT", pgd=("in-loop force g 0.6 on steps >= %d" % (n // 2) if p == "on" else "off"),
                        t_forward=t.get("per_gpc3_forward", float("nan")), t_grad=t.get("per_gpc3_gradient"),
                        t_note="N-body only per Gpc^3 (bench_lc_nbody_only, C = 256 + 32; 1x + PGD = the fused default)" if t else "timing missing",
                        harness_run=json.load(open(run)) if run.exists() else None, field_source=str(d))
            mf = TMP / f"metain_sweep_np{n}_mf{m}_pgd{p}.json"
            mf.write_text(json.dumps(meta, indent=1, default=str))
            r = subprocess.run([sys.executable, "bench_codes_matched_ic.py", "import", f"sweep_np{n}_mf{m}_pgd{p}", str(d), str(mf)],
                               capture_output=True, text=True, cwd=Path(__file__).parent)
            ok = r.returncode == 0
            n_ok += ok
            print(("imported " if ok else "FAILED ") + f"sweep_np{n}_mf{m}_pgd{p}" + ("" if t else "  (no timing yet)") + ("" if ok else r.stderr[-300:]))
print(f"{n_ok} / 20 imported")
