"""Gate of diffpm.cosmology / diffpm.bullfrog / diffpm.config (CPU, ~1 min): python tests/diffpm/gate_cosmology.py

 A  LCDM growth against the closed-form integral D ~ E(a) int_0^a da' / (a' E)^3 (independent of any table).
 B  Einstein-de Sitter: D = a, D2 = -(3/7) D^2 exactly.
 C  against the DISCO-DJ cosmology object the model has used so far (OPTIONAL: skipped if discodj is not importable): E, D1, dD1/da,
    D2, dD2/da on a grid, the BullFrog schedule (alpha, beta, nodes) for 6 / 8 / 12 / 16 / 24 steps from a = 0.1 and 0.05, the
    2LPT initial state through hyppm.driver.initial_state with either object, and a w0-wa cosmology.
 D  JSON round trips of CosmoParams and Config; the registry (a registered exotic dark energy runs through the same solver).
Writes results/gate_diffpm_cosmology.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import diffpm  # noqa: E402
from diffpm import bullfrog as BF, cosmology as CO  # noqa: E402

out = {}
Q = CO.QUIJOTE_FIDUCIAL
c = diffpm.Cosmology(Q)
a = np.geomspace(0.01, 1.0, 60)

# A: closed form (LCDM, no radiation)
Dex = np.array([c.E(x) * quad(lambda t: 1.0 / (t * c.E(t)) ** 3, 0.0, x, epsabs=0, epsrel=1e-13)[0] for x in a])
Dex /= c.E(1.0) * quad(lambda t: 1.0 / (t * c.E(t)) ** 3, 0.0, 1.0, epsabs=0, epsrel=1e-13)[0]
out["A_lcdm_closed_form_max_rel"] = float(np.max(np.abs(c.Dplus(a) / Dex - 1)))
# B: EdS
e = diffpm.Cosmology(CO.CosmoParams(h=0.7, Omega_m=1.0, Omega_b=0.05, n_s=1.0, sigma8=0.8))
out["B_eds_D_minus_a"] = float(np.max(np.abs(e.Dplus(a) / a - 1)))
out["B_eds_D2_over_minus_3_7_D2"] = float(np.max(np.abs(e.D2plus(a) / (-3.0 / 7.0 * a ** 2) - 1)))
sE = BF.schedule(e, 0.1, 1.0, 8)
out["B_eds_alpha_plus_beta_Dmid"] = float(np.max(np.abs(sE["alpha"] + sE["beta"] * (sE["all_D"][:-1] + sE["ddrift1"]) - 1)))
# D: round trips + registry
cfg = diffpm.Config(n_per_gpc=256, core=256, mesh_factor=2, tracer="heft", with_ics=False)
out["D_config_roundtrip"] = bool(diffpm.Config.from_json(cfg.to_json()) == cfg)
out["D_params_roundtrip"] = bool(CO.CosmoParams.from_dict(json.loads(Q.to_json())) == Q)
out["D_config_tiers"] = {str(n): dict(dx=diffpm.Config(n_per_gpc=n, core=128).dx, B=diffpm.Config(n_per_gpc=n, core=128).B,
                                      G=diffpm.Config(n_per_gpc=n, core=128).G) for n in (128, 256, 512)}
CO.register_dark_energy("test_const_w", lambda a_, p: np.asarray(a_, float) ** (-3.0 * (1.0 + p.get("w"))), lambda a_, p: p.get("w") + 0 * np.asarray(a_, float))
x1 = diffpm.Cosmology(CO.CosmoParams(h=0.67, Omega_m=0.3, Omega_b=0.05, n_s=0.96, sigma8=0.8, de_model="test_const_w", extra=(("w", -0.9),)))
x2 = diffpm.Cosmology(CO.CosmoParams(h=0.67, Omega_m=0.3, Omega_b=0.05, n_s=0.96, sigma8=0.8, w0=-0.9, wa=0.0))
out["D_registry_equals_cpl"] = float(np.max(np.abs(x1.Dplus(a) / x2.Dplus(a) - 1)))
# C: DISCO-DJ (optional)
try:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    from discodj import DiscoDJ
    from hyppm import driver
    rel = lambda u, v: float(np.max(np.abs(np.asarray(u, float) / np.asarray(v, float) - 1)))
    C = {}
    for name, prm in (("lcdm", Q), ("w0wa", CO.CosmoParams(h=0.6711, Omega_m=0.3175, Omega_b=0.049, n_s=0.9624, sigma8=0.834, w0=-0.9, wa=-0.3))):
        kw = dict(Omega_c=prm.Omega_c, Omega_b=prm.Omega_b, h=prm.h, n_s=prm.n_s, sigma8=prm.sigma8)
        if name == "w0wa":
            kw.update(w0=prm.w0, wa=prm.wa)
        dj = DiscoDJ(dim=3, res=4, boxsize=1000.0, cosmo=kw, precision="double").with_timetables().cosmo
        me = diffpm.Cosmology(prm)
        r = dict(E=rel(me.E(a), dj.E(a)), Dplus=rel(me.Dplus(a), dj.Dplus(a)), Dplusda=rel(me.Dplusda(a), dj.Dplusda(a)),
                 D2plus=rel(me.D2plus(a), dj.get_interpolated_property(a, "a", "D2plus")),
                 D2plusda=rel(me.D2plusda(a), dj.get_interpolated_property(a, "a", "D2plusda")))
        if name == "lcdm":
            r["discodj_Dplus_vs_closed_form"] = rel(dj.Dplus(a), Dex)
            sch = {}
            for a0 in (0.1, 0.05):
                for n in (6, 8, 12, 16, 24):
                    s0, s1 = driver.bullfrog_schedule(dj, a0, 1.0, n), BF.schedule(me, a0, 1.0, n)
                    sch[f"a{a0}_n{n}"] = dict(alpha=rel(s1["alpha"], s0["alpha"]), beta=rel(s1["beta"], s0["beta"]),
                                              all_a=rel(s1["all_a"], s0["all_a"]), all_D=rel(s1["all_D"], s0["all_D"]),
                                              ddrift=rel(s1["ddrift1"], s0["ddrift1"]))
            r["schedule"] = sch
            r["schedule_worst"] = {k: max(v[k] for v in sch.values()) for k in ("alpha", "beta", "all_a", "all_D", "ddrift")}
            rng = np.random.default_rng(0)
            q = rng.uniform(0, 100, (1000, 3)); p1 = rng.normal(size=(1000, 3)); p2 = rng.normal(size=(1000, 3))
            xa, pa = driver.initial_state(dj, q, p1, p2, 0.1)
            xb, pb = driver.initial_state(me, q, p1, p2, 0.1)
            r["initial_state_x_max_abs"] = float(np.max(np.abs(np.asarray(xa) - np.asarray(xb))))
            r["initial_state_pi_max_abs"] = float(np.max(np.abs(np.asarray(pa) - np.asarray(pb))))
        C[name] = r
    out["C_vs_discodj"] = C
except ImportError as ex:
    out["C_vs_discodj"] = f"skipped ({ex})"
out["passed"] = bool(out["A_lcdm_closed_form_max_rel"] < 1e-8 and out["B_eds_D_minus_a"] < 1e-9 and out["B_eds_D2_over_minus_3_7_D2"] < 1e-8
                     and out["D_config_roundtrip"] and out["D_params_roundtrip"] and out["D_registry_equals_cpl"] < 1e-9)
(REPO / "results" / "gate_diffpm_cosmology.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
