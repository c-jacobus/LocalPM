"""DRAFT check (2026-11-09, user: "try to speed up PGD-in loop in drafts"): the fused in-loop PGD (LH_PGD_FUSE=1 [+ LH_PGD_SKIP0, LH_PGD_ML]) against
the unfused production form on the same small lightcone build (2 x 2 x 1 of C = 128 + 24, open tile, convf, HEFT, one GPU) and the same
white noise: relative rms change of the matter and galaxy fields, (a) PGD off vs on (the effect size), (b) fused vs unfused (must be small
against (a)). The fused form uses the convf deposit (evolved + ghost shell) where the unfused one deposits the evolved particles only, so
(b) is not zero; it is judged against (a).
    FUSE_VARIANT="LH_PGD_SKIP0=1 LH_PGD_ML=1" python draft_pgd_fuse_check.py  -> results/draft_pgd_fuse_check.json"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

os.environ.setdefault("LH_NCH", "2"); os.environ.setdefault("LH_NDEV", "1"); os.environ.setdefault("LH_TRACER", "heft")
os.environ.setdefault("CH_GHOST", "8"); os.environ.setdefault("LH_PGD", "on"); os.environ.setdefault("LH_PGD_KIND", "loop")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
variant = dict(kv.split("=") for kv in os.environ.get("FUSE_VARIANT", "").split() if kv)
sm = lambda a: float(onp.sqrt((onp.asarray(a, onp.float64) ** 2).mean()))
out = {}
for name, env in (("unfused", {"LH_PGD_FUSE": "0"}), ("fused", dict({"LH_PGD_FUSE": "1"}, **variant))):
    for k_, v_ in env.items():
        os.environ[k_] = v_
    Mdl = LH.build(C, B)
    eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
    g0, m0 = (onp.asarray(a) for a in Mdl["forward"](eps, pgd_alpha=0.0))
    g1, m1 = (onp.asarray(a) for a in Mdl["forward"](eps, pgd_alpha=LH.PGD_ALPHA0))
    out[name] = dict(g0=g0, m0=m0, g1=g1, m1=m1)
    for k_ in env:
        os.environ.pop(k_, None)
    del Mdl
u, f = out["unfused"], out["fused"]
rec = dict(variant=variant, g=LH.PGD_ALPHA0,
           pgd_effect_matter=sm(u["m1"] - u["m0"]) / sm(u["m0"]), pgd_effect_galaxy=sm(u["g1"] - u["g0"]) / sm(u["g0"]),
           g0_equal_matter=sm(f["m0"] - u["m0"]) / sm(u["m0"]),
           fused_vs_unfused_matter=sm(f["m1"] - u["m1"]) / sm(u["m1"]), fused_vs_unfused_galaxy=sm(f["g1"] - u["g1"]) / sm(u["g1"]))
rec["fused_minus_unfused_over_effect_matter"] = sm(f["m1"] - u["m1"]) / sm(u["m1"] - u["m0"])
print(json.dumps(rec, indent=1))
(REPO / "results" / "draft_pgd_fuse_check.json").write_text(json.dumps(rec, indent=1))
