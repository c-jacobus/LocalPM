"""The per-run pins added 2026-11-15 / 16 (`ic_cascade`, `physics`, `ic_levels` in pm_order.json; lightcone_hmc_mosaic.pin_run),
exercised on test stamps. Host only (JAX_PLATFORMS=cpu is set here; nothing is built). One subprocess per case, because the engine
reads its environment at import.

    python tests/diffpm/test_pin_physics.py        -> results/gate_diffpm_pin_physics.json   (also collected by pytest)"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD = dict(pm_order=2, a_ini=0.1, n_p=8, why="test", lr="lptbc", ghost=8, mf=1, force="convf")     # a stamp from before 2026-11-15
NEW = dict(ic_cascade="1", physics="diffpm", ic_levels=3)
CHILD = r"""
import json, os, sys
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import sepconv
stamp, legacy = sys.argv[1], sys.argv[2] == "1"
d = LH.pin_run(stamp, legacy)
print("PIN " + json.dumps(dict(ic_cascade=str(d["ic_cascade"]), physics=d["physics"], ic_levels=int(d["ic_levels"]),
                               module=dict(mode=PH.MODE, levels=PH.ic_levels(LH.M.DX), cascade=str(sepconv.CASCADE), tag=PH.spectrum_tag(LH.M.DX)),
                               stamped=json.load(open(stamp)) if os.path.exists(stamp) else None)))
"""
# (name, stamp content or None, legacy, extra environment, expectation: dict of pinned values, or "refused")
CASES = [
    ("new run", None, False, {}, NEW),
    ("new run, two levels asked", None, False, {"HYPPM_IC_LEVELS": "2"}, dict(NEW, ic_levels=2)),
    ("new run, legacy physics asked", None, False, {"HYPPM_PHYSICS": "legacy"}, dict(NEW, physics="legacy")),
    ("unstamped run with saved state", None, True, {}, dict(ic_cascade="0", physics="legacy", ic_levels=2)),
    ("stamp from before the three fields", OLD, False, {}, dict(ic_cascade="0", physics="legacy", ic_levels=2)),
    ("old stamp, new physics asked", OLD, False, {"HYPPM_PHYSICS": "diffpm"}, "refused"),
    ("old stamp, cascade asked", OLD, False, {"IC_CASCADE": "1"}, "refused"),
    ("old stamp, three levels asked", OLD, False, {"HYPPM_IC_LEVELS": "3"}, "refused"),
    ("diffpm stamp from before the BAO level", dict(OLD, ic_cascade="1", physics="diffpm"), False, {}, dict(ic_cascade="1", physics="diffpm", ic_levels=2)),
    ("full new stamp", dict(OLD, **NEW), False, {}, NEW),
    ("full new stamp, environment says the opposite defaults are fine", dict(OLD, **NEW), False, {"HYPPM_PHYSICS": "diffpm", "HYPPM_IC_LEVELS": "3", "IC_CASCADE": "1"}, NEW),
    ("full new stamp, two levels asked", dict(OLD, **NEW), False, {"HYPPM_IC_LEVELS": "2"}, "refused"),
    ("full new stamp, legacy physics asked", dict(OLD, **NEW), False, {"HYPPM_PHYSICS": "legacy"}, "refused"),
    ("full new stamp, original passes asked", dict(OLD, **NEW), False, {"IC_CASCADE": "0"}, "refused"),
    ("two-level stamp, nothing asked (default auto must NOT override)", dict(OLD, ic_cascade="1", physics="diffpm", ic_levels=2), False, {}, dict(NEW, ic_levels=2)),
]


def run_case(name, stamp, legacy, env, want):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "pm_order.json"
        if stamp is not None:
            f.write_text(json.dumps(stamp))
        e = {k: v for k, v in os.environ.items() if k not in ("HYPPM_PHYSICS", "HYPPM_IC_LEVELS", "IC_CASCADE", "LH_LR", "CH_GHOST", "LH_MF", "LH_FORCE", "CH_PM_ORDER")}
        e.update(JAX_PLATFORMS="cpu", LH_NCH="1", LH_NDEV="1", LH_TRACER="none", **env)
        p = subprocess.run([sys.executable, "-c", CHILD, str(f), "1" if legacy else "0"], capture_output=True, text=True, env=e, cwd=str(REPO / "investigations"))
        line = [l for l in p.stdout.splitlines() if l.startswith("PIN ")]
        rec = dict(name=name, stamp=stamp, legacy=legacy, env=env, want=want)
        if not line:
            msg = [l for l in p.stderr.splitlines() if l.strip()][-1:] or ["?"]
            rec.update(got="refused" if p.returncode != 0 and "use a new tag" in msg[0] else f"error: {msg[0][:300]}", message=msg[0][:300])
            rec["ok"] = want == "refused" and rec["got"] == "refused"
            return rec
        g = json.loads(line[-1][4:])
        rec["got"] = g
        if want == "refused":
            rec["ok"] = False
            return rec
        m, st = g["module"], g["stamped"] or {}
        rec["ok"] = bool(all(g[k] == want[k] for k in want)                                   # what pin_run returns
                         and m["mode"] == want["physics"] and m["levels"] == want["ic_levels"] and m["cascade"] == want["ic_cascade"]   # what the build will read
                         and all(st.get(k) == want[k] for k in want)                           # what the next start of this run will read
                         and (m["tag"].endswith("_bao3") == (want["ic_levels"] == 3)))
        return rec


def test_pins():
    recs = [run_case(*c) for c in CASES]
    for r in recs:
        print(f"[pin] {'ok  ' if r['ok'] else 'FAIL'} {r['name']}: {r['got'] if isinstance(r['got'], str) else {k: r['got'][k] for k in ('ic_cascade', 'physics', 'ic_levels')}}", flush=True)
    (REPO / "results" / "gate_diffpm_pin_physics.json").write_text(json.dumps(dict(passed=all(r["ok"] for r in recs), cases=recs), indent=1))
    assert all(r["ok"] for r in recs), [r["name"] for r in recs if not r["ok"]]


if __name__ == "__main__":
    test_pins()
