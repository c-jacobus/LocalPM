"""One-off mechanical refactor (2026-11-17, DIFFPM plan item 1): every `os.environ` READ in the engine modules goes through
`hyppm.settings.ENV` (explicit layer -> environment -> default; writes still reach os.environ). Text substitution, AST-checked,
atomic per file; prints what it changed. Idempotent. `python refactor_settings_layer.py [--dry]`.
"""
import ast
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILES = """hyppm/lightcone/lightcone_hmc_mosaic.py hyppm/lightcone/chunk_hmc_mosaic.py hyppm/lightcone/lightcone_mosaic.py hyppm/lightcone/dist.py
hyppm/lightcone/prof.py hyppm/lightcone/snapshot_overrides.py hyppm/lightcone/lightcone_mosaic_validate.py
hyppm/ic/fftfree_ic_chunked.py hyppm/ic/fits_build.py hyppm/ic/ledger.py hyppm/ic/sepconv.py hyppm/ic/sepconv_cascade.py hyppm/ic/baolevel.py
hyppm/ic/gauss_fit.py hyppm/ic/local_2lpt.py
hyppm/paint_gather.py hyppm/pm_pallas.py hyppm/physics.py hyppm/inference/heft_common.py
hyppm/tracer/halo_surrogate.py hyppm/tracer/hs_collapse_anneal.py hyppm/tracer/hs_multiscale_lik.py hyppm/tracer/heft_local.py
hyppm/gravity/pgd.py hyppm/gravity/split/pallas_conv.py hyppm/gravity/split/pyramid_sr.py hyppm/gravity/split/short_range_gsum.py
hyppm/gravity/split/multilevel_conv.py hyppm/gravity/split/long_range.py hyppm/gravity/split/lpt_bc.py""".split()
IMPORT = "from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)\n"
DRY = "--dry" in sys.argv
total = 0
for f in FILES:
    p = REPO / f
    if not p.exists():
        continue
    s = p.read_text()
    n0 = len(re.findall(r"environ", s))
    t = s.replace('__import__("os").environ', "ENV")
    t = re.sub(r"(?<![\w.])_os\.environ\b", "ENV", t)
    t = re.sub(r"(?<![\w.])os\.environ\b", "ENV", t)
    if t == s:
        continue
    if "from hyppm.settings import ENV" not in t:
        lines = t.split("\n")
        # insert before the first top-level import that is not a __future__ import (after the module docstring)
        tree = ast.parse(s)
        idx = None
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
                idx = node.lineno - 1
                break
        assert idx is not None, f
        lines.insert(idx, IMPORT.rstrip("\n"))
        t = "\n".join(lines)
    ast.parse(t)
    n = len(re.findall(r"\bENV\b", t)) - 1
    total += n
    print(f"{f:55s} {n:4d} settings accesses (was {n0} 'environ')", flush=True)
    if not DRY:
        tmp = str(p) + ".tmp"
        open(tmp, "w").write(t)
        os.replace(tmp, p)
print(f"total {total}{' (dry run)' if DRY else ''}")
