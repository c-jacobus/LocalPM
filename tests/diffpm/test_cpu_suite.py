"""DiffPM's portable test suite: everything here runs on a CPU in minutes, no GPU, no scratch data except the IC kernel-fit cache
(built on first use). `pytest tests/diffpm/test_cpu_suite.py -x -q`, or `python tests/diffpm/test_cpu_suite.py [name ...]`.

Each test is one subprocess (the engine is configured at import), small tile, and asserts on the script's own JSON record:

  cosmology        growth vs the closed form, BullFrog coefficients, Config / CosmoParams round trips        gate_cosmology.py
  pins             per-run pins of ic_cascade / physics / ic_levels on test stamps                           test_pin_physics.py
  no_discodj       build + forward + gradient with the discodj package made unimportable                     smoke_no_discodj.py
  settings         a Config reaches the engine through hyppm.settings, not os.environ; the record is complete (this file)
  ic_vs_fft        the production chunked IC stage vs an FFT realisation of the same table, 64^3             gate_ic_production_fft.py
  ic_adjoint       the IC stage's adjoint: dot test (linear outputs), exact central difference (psi_2)        gate_ic_adjoint.py
  grad_f64         end-to-end gradient in float64 against finite differences (DM only, 256 per Gpc/h)        gate_grad_f64_cpu.py
  grad_f64_heft    the same with HEFT + potential FoG (512 per Gpc/h)
  lp_bwd           the tape-free long-range deposit VJP vs autodiff                                          gate_lp_bwd_scan.py
  calibration      ABSOLUTE checks: sigma_8 of the linear field vs the table's band-limited value; the evolved field's sigma,
                   skewness and max against cosmology-derived floors (CLAUDE.md READ FIRST)                  (this file)
  tiles            a 2 x 2 x 2 mosaic of C = 32 tiles vs the same box as one C = 64 tile (seam error, k-resolved)  (this file)
  cosmology_config another cosmology (w0-wa) end to end through the Config: background, growth, table, IC amplitude  (this file)
  ic_vs_fft_w0wa   the IC stage vs FFT for that cosmology's table (its own kernel fits)
  multi_config     two Configs in one process vs separate processes (bit-identical)
  ladder           the collapse ladder's spacing rules (levels, 8^n normalisation; identical constants at the reference)  (this file)
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INV = REPO / "investigations"
RES = REPO / "results"
HERE = Path(__file__).resolve().parent
BASE = dict(JAX_PLATFORMS="cpu", LH_NCH="1", LH_NDEV="1", LH_LR="lptbc", LH_NP="8", CH_A_INI="0.1", LH_ALLOC="platform")
T256 = dict(CH_DX="3.90625", CH_GHOST="8")       # the tier defaults since 2026-11-17: ghost 31.25 Mpc/h, 8-cell floor
T512 = dict(CH_GHOST="16")
_CLEAR = ("HYPPM_PHYSICS", "HYPPM_IC_LEVELS", "IC_CASCADE", "LH_LR", "CH_GHOST", "LH_MF", "LH_FORCE", "CH_PM_ORDER", "CH_DX", "LH_TRACER", "LH_NP",
          "LH_NCH", "LH_NZ", "GATE_C", "GATE_B", "GATE_TAG", "SNAPSHOT", "JAX_ENABLE_X64", "LH_FOG_D0", "LH_FOG_ALPHA", "LH_LP_BWD",
          "HYPPM_COSMO_PARAMS", "HYPPM_PK_TABLE")


def run(args, env=None, cwd=INV, timeout=3000):
    e = {k: v for k, v in os.environ.items() if k not in _CLEAR}
    e.update(BASE)
    e.update(env or {})
    p = subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True, env=e, cwd=str(cwd), timeout=timeout)
    assert p.returncode == 0, (p.stdout[-1500:] + "\n" + p.stderr[-3000:])
    return p.stdout


def code(src, env=None):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    try:
        out = run([f.name], env)
    finally:
        os.unlink(f.name)
    line = [l for l in out.splitlines() if l.startswith("REC ")]
    assert line, out[-2000:]
    return json.loads(line[-1][4:])


def test_cosmology():
    run([HERE / "gate_cosmology.py"], cwd=REPO)
    r = json.load(open(RES / "gate_diffpm_cosmology.json"))
    assert r.get("passed", True), r


def test_pins():
    run([HERE / "test_pin_physics.py"], cwd=REPO)
    assert json.load(open(RES / "gate_diffpm_pin_physics.json"))["passed"]


def test_no_discodj():
    tag = "suite_n256_c32_none"
    run([HERE / "smoke_no_discodj.py", json.dumps(dict(n_per_gpc=256, core=32, tracer="none", allocator="platform")), tag], env=dict(NODJ_BLOCK="1"))
    r = json.load(open(RES / "smoke_diffpm_no_discodj.json"))[tag]
    assert r["ran_without_discodj"], r


def test_settings():
    r = code(f"""
import json, os, sys
sys.path.insert(0, {str(REPO)!r})
for k in ("CH_DX", "LH_TRACER", "LH_MF", "CH_GHOST"):
    assert k not in os.environ, k
import diffpm
from hyppm import settings
m = diffpm.Model(diffpm.Config(n_per_gpc=256, core=32, tracer="none", allocator="platform"), verbose=False)
snap = settings.snapshot()
rec = m.record()
print("REC " + json.dumps(dict(env_untouched=all(k not in os.environ for k in ("CH_DX", "LH_TRACER", "LH_MF", "CH_GHOST")),
                               dx=snap["CH_DX"], tracer=snap["LH_TRACER"], n_read=len(snap), n_explicit=sum(1 for v in snap.values() if v["source"].startswith("explicit")),
                               has_config=rec["config"]["n_per_gpc"] == 256, shape=list(m.shape))))
""")
    assert r["env_untouched"] and r["dx"]["source"].startswith("explicit") and float(r["dx"]["value"]) == 3.90625, r
    assert r["tracer"]["value"] == "none" and r["has_config"] and r["n_read"] > 50 and r["n_explicit"] >= 10, r


def test_multi_config():
    """two Configs in ONE process (each in its own instances of the engine's modules, hyppm.settings.new_scope) against the same
    Configs in separate processes: bit-identical; the first model stays usable after the second is built; each keeps its own record."""
    src = f"""
import json, os, sys
sys.path.insert(0, {str(REPO)!r})
import numpy as onp
import diffpm
a = diffpm.Config(n_per_gpc=256, core=32, tracer="none", allocator="platform")
b = diffpm.Config(n_per_gpc=512, core=32, tracer="heft", allocator="platform")
mode, out = os.environ["SUITE_MODE"], os.environ["SUITE_OUT"]
f = lambda m: [onp.asarray(v, onp.float64) for v in m.forward(m.noise(1))]
if mode == "both":
    ma = diffpm.Model(a, verbose=False); a1 = f(ma)
    mb = diffpm.Model(b, verbose=False); b1 = f(mb)
    a2 = f(ma)
    ok = (diffpm.Model(a, verbose=False)._m is ma._m and ma.record()["engine_settings"]["CH_DX"]["value"] == "3.90625"
          and mb.record()["engine_settings"]["LH_TRACER"]["value"] == "heft" and "CH_DX" not in os.environ)
    onp.savez(out, a1=a1[0], a2=a2[0], b=b1[0], bm=b1[1])
else:
    x = f(diffpm.Model(a if mode == "a" else b, verbose=False)); ok = True
    onp.savez(out, x=x[0], xm=x[1])
print("REC " + json.dumps(dict(ok=bool(ok))))
"""
    import numpy as onp
    with tempfile.TemporaryDirectory() as td:
        o = {m: os.path.join(td, m + ".npz") for m in ("both", "a", "b")}
        for m in o:
            assert code(src, env=dict(SUITE_MODE=m, SUITE_OUT=o[m]))["ok"], m
        t, a, b = (onp.load(o[m]) for m in ("both", "a", "b"))
        rel = lambda x, y: float(abs(x - y).max() / abs(y).max())
        r = dict(a_first=rel(t["a1"], a["x"]), a_after_b=rel(t["a2"], a["x"]), b_second=rel(t["b"], b["x"]), b_matter=rel(t["bm"], b["xm"]))
    (RES / "gate_diffpm_suite_multi_config.json").write_text(json.dumps(r, indent=1))
    assert max(r.values()) < 1e-6, r


W0WA = dict(h=0.70, Omega_m=0.28, Omega_b=0.046, n_s=0.97, sigma8=0.80, w0=-0.9, wa=-0.3)


def test_cosmology_config():
    """another cosmology END TO END through the Config (a w0-wa cosmology, its own CAMB table, its own IC kernel fits): the engine's
    background, growth, spectrum and IC amplitude are that cosmology's -- absolute values, compared with what the cosmology itself says."""
    r = code(f"""
import json, os, sys
sys.path.insert(0, {str(REPO)!r})
import numpy as onp
import diffpm
from diffpm.cosmology import CosmoParams
cp = CosmoParams(**{W0WA!r})
tab = os.path.join({str(REPO)!r}, "diffpm", "data", "pk_test_w0wa_camb_cb.npz")
m = diffpm.Model(diffpm.Config(n_per_gpc=256, core=64, tracer="none", allocator="platform", cosmo=cp, power_table=tab), verbose=False)
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.inference import heft_common as hc
from hyppm.ic import gauss_fit as gf
from hyppm import physics as PH
ref = diffpm.Cosmology(cp); quij = diffpm.Cosmology(diffpm.cosmology.QUIJOTE_FIDUCIAL)
eng = hc.build_cosmo()
pk = gf.load_pk()
eps = m.noise(3)
dL = onp.asarray(m._m["ics"](eps)[0], onp.float64)
out, mat = m.forward(eps)
mat = onp.asarray(mat, onp.float64); d = mat / mat.mean() - 1
h, N = LH.DX, 64
k1 = 2 * onp.pi * onp.fft.fftfreq(N, h); kz = 2 * onp.pi * onp.fft.rfftfreq(N, h)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
band = (K > 0) & (K <= 0.65 * onp.pi / h)
P = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
print("REC " + json.dumps(dict(
    engine_D=float(eng.Dplus(0.1)), ref_D=float(ref.Dplus(0.1)), quijote_D=float(quij.Dplus(0.1)),
    engine_E=float(eng.E(0.5)), ref_E=float(ref.E(0.5)), quijote_E=float(quij.E(0.5)),
    dict_h=hc.QUIJOTE_COSMO_KWARGS["h"], dict_Om=hc.QUIJOTE_COSMO_KWARGS["Omega_c"] + hc.QUIJOTE_COSMO_KWARGS["Omega_b"],
    table_h=pk.meta["params"]["h"], sigma8_table=float(pk.sigma_R(8.0)), tag=PH.spectrum_tag(LH.DX),
    lin_std=float(dL.std()), lin_std_expected=float(onp.sqrt((wH * P).sum() / (N * h) ** 3)),
    evolved_sigma=float(d.std()), evolved_max=float(d.max()), finite=bool(onp.isfinite(mat).all()))))
""")
    assert abs(r["engine_D"] / r["ref_D"] - 1) < 1e-9 and abs(r["engine_E"] / r["ref_E"] - 1) < 1e-12, r
    assert abs(r["engine_D"] / r["quijote_D"] - 1) > 1e-3 and abs(r["engine_E"] / r["quijote_E"] - 1) > 1e-3, r      # it is NOT the default cosmology
    assert r["dict_h"] == 0.70 and abs(r["dict_Om"] - 0.28) < 1e-12 and r["table_h"] == 0.70, r
    assert abs(r["sigma8_table"] - 0.80) < 2e-3 and r["tag"].startswith("tbl_pk_test_w0wa"), r
    assert 0.95 < r["lin_std"] / r["lin_std_expected"] < 1.01 and r["finite"] and r["evolved_max"] > 10, r
    (RES / "gate_diffpm_suite_cosmology_config.json").write_text(json.dumps(r, indent=1))


def test_ic_vs_fft_w0wa():
    """the production IC stage against an FFT realisation of the w0-wa table (settings from the ENVIRONMENT this time: both routes work)."""
    tab = str(REPO / "diffpm" / "data" / "pk_test_w0wa_camb_cb.npz")
    run(["gate_ic_production_fft.py"], env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full", GATE_C="64", GATE_B="8", GATE_TAG="suite_n256_c64_w0wa",
                                                HYPPM_COSMO_PARAMS=json.dumps(W0WA), HYPPM_PK_TABLE=tab))
    r = json.load(open(RES / "gate_ic_production_fft_suite_n256_c64_w0wa.json"))
    assert r["passed"] and r["spectrum"].startswith("tbl_pk_test_w0wa"), (r["worst_in_band"], r["spectrum"])


def test_ic_vs_fft():
    run(["gate_ic_production_fft.py"], env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full", GATE_C="64", GATE_B="8", GATE_TAG="suite_n256_c64"))
    r = json.load(open(RES / "gate_ic_production_fft_suite_n256_c64.json"))
    # a 250 Mpc/h box: few modes per shell at low k, so the bound is the production gate's (1e-3 / 1e-4), not tighter
    assert r["passed"], r["worst_in_band"]
    assert abs(r["std_model"] / r["std_reference"] - 1) < 0.05, (r["std_model"], r["std_reference"])


def test_ic_adjoint():
    run(["gate_ic_adjoint.py"], env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full", GATE_C="32", GATE_B="8", GATE_TAG="suite_n256_c32"))
    r = json.load(open(RES / "gate_ic_adjoint_suite_n256_c32.json"))
    assert r["passed"], r


def test_grad_f64():
    run([HERE / "gate_grad_f64_cpu.py", "suite_n256_c32_none"], env=dict(T256, LH_TRACER="none", JAX_ENABLE_X64="1", GATE_C="32", GATE_B="8"))
    r = json.load(open(RES / "gate_diffpm_grad_f64_suite_n256_c32_none.json"))
    assert r["passed"], r["best_rel"]


def test_grad_f64_heft():
    run([HERE / "gate_grad_f64_cpu.py", "suite_n512_c32_heft"], env=dict(T512, LH_TRACER="heft", JAX_ENABLE_X64="1", GATE_C="32", GATE_B="16"))
    r = json.load(open(RES / "gate_diffpm_grad_f64_suite_n512_c32_heft.json"))
    assert r["passed"], r["best_rel"]


def test_lp_bwd():
    run(["gate_lp_bwd_scan.py"], env=dict(LH_TRACER="none", LH_NP="16", GATE_C="32", GATE_B="16"))
    assert json.load(open(RES / "gate_lp_bwd_scan.json"))["passed"]


def test_calibration():
    """absolute, dimensional, and against the COSMOLOGY (the spectrum table), never the field itself."""
    r = code("""
import json
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.ic import gauss_fit as gf
import jax
C, B = 64, 8
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(3), Mdl["shape"], LH.DT)
dL = onp.asarray(Mdl["ics"](eps)[0], onp.float64)
g, m = Mdl["forward"](eps)
m = onp.asarray(m, onp.float64); d = m / m.mean() - 1
h, N = LH.DX, C
pk = gf.load_pk()
k1 = 2 * onp.pi * onp.fft.fftfreq(N, h); kz = 2 * onp.pi * onp.fft.rfftfreq(N, h)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
W = lambda x: 3 * (onp.sin(x) - x * onp.cos(x)) / onp.maximum(x, 1e-9) ** 3
Wk = onp.where(K > 0, W(K * 8.0), 0.0)
F = onp.fft.rfftn(dL)
s8_field = float(onp.sqrt((wH * abs(F) ** 2 * Wk ** 2).sum()) / N ** 3)
band = (K > 0) & (K <= 0.65 * onp.pi / h)                      # the IC operator's band
P = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
s8_grid = float(onp.sqrt((wH * P * Wk ** 2)[band].sum() / (N * h) ** 3))    # the table's sigma_8 on THIS grid's modes (band-limited)
s8_band_field = float(onp.sqrt((wH * abs(F) ** 2 * Wk ** 2)[band].sum()) / N ** 3)
sig_cell = float(onp.sqrt((wH * P).sum() / (N * h) ** 3))                   # linear sigma per cell at a = 1 from the table, ALL grid modes
print("REC " + json.dumps(dict(dx=h, s8_field=s8_field, s8_band_field=s8_band_field, s8_grid_expected=s8_grid, sigma8_table=float(pk.sigma_R(8.0)),
      lin_std=float(dL.std()), lin_std_expected=sig_cell, evolved_sigma=float(d.std()), evolved_skew=float((d ** 3).mean() / d.std() ** 3),
      evolved_max=float(d.max()), mean=float(m.mean()), skew_floor=0.2 * (34 / 7) * sig_cell, n_modes=int(band.sum()))))
""", env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full"))
    # one 250 Mpc/h realisation: sigma_8 scatters at the few-per-cent level (cosmic variance of ~10^4 modes weighted to low k)
    assert abs(r["s8_band_field"] / r["s8_grid_expected"] - 1) < 0.08, r
    # the cell-scale std against the table over ALL grid modes: the IC operator is fitted to 0.65 k_Nyq and rolls off above it, so the
    # field sits 2-3% below the all-mode value (the FFT gate measures the band itself to 1e-3); a miscalibrated field is far outside
    assert 0.95 < r["lin_std"] / r["lin_std_expected"] < 1.01, r
    assert 0.7 < r["sigma8_table"] < 0.9, r
    assert abs(r["mean"] - 1) < 1e-3 and r["evolved_skew"] > r["skew_floor"] and r["evolved_max"] > 10 and r["evolved_sigma"] > 0.5 * r["lin_std"], r
    (RES / "gate_diffpm_suite_calibration.json").write_text(json.dumps(r, indent=1))


def test_tiles():
    """the open-tile mosaic against the seamless box: 2 x 2 x 2 tiles of C = 32 vs one C = 64 tile, 256 per Gpc/h, B = 8 / G = 4."""
    src = """
import json, os, sys
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
C = int(os.environ["SUITE_C"])
Mdl = LH.build(C, 8)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
g, m = Mdl["forward"](eps)
onp.save(os.environ["SUITE_OUT"], onp.asarray(m, onp.float32))
print("REC " + json.dumps(dict(shape=list(Mdl["shape"]))))
"""
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "one.npy"), os.path.join(td, "mosaic.npy")
        r1 = code(src, env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full", SUITE_C="64", SUITE_OUT=a))
        r2 = code(src, env=dict(T256, LH_TRACER="none", LH_DEVCACHE="full", LH_NCH="2", LH_NZ="2", SUITE_C="32", SUITE_OUT=b))
        assert r1["shape"] == r2["shape"] == [64, 64, 64], (r1, r2)
        import numpy as onp
        A, Bm = onp.fft.rfftn(onp.load(a).astype(onp.float64)), onp.fft.rfftn(onp.load(b).astype(onp.float64))
    h = 3.90625
    k1 = 2 * onp.pi * onp.fft.fftfreq(64, h); kz = 2 * onp.pi * onp.fft.rfftfreq(64, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    rows = []
    for lo, hi in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8)):
        s = (K >= lo) & (K < hi)
        pa, pb, x = (abs(A[s]) ** 2).sum(), (abs(Bm[s]) ** 2).sum(), (A[s] * Bm[s].conj()).real.sum()
        rows.append(dict(k_lo=lo, k_hi=hi, dP=float(pb / pa - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb))))
    (RES / "gate_diffpm_suite_tiles.json").write_text(json.dumps(rows, indent=1))
    # small tiles (C = 32: the buffer is a quarter of the core) on a 250 Mpc/h box: looser than the production gate at C = 128 (2e-3 / 1e-4)
    assert max(abs(r["dP"]) for r in rows) < 1e-2 and max(r["one_minus_r"] for r in rows) < 2e-3, rows


def test_ladder():
    r = code("""
import json
from hyppm.tracer import hs_collapse_anneal as A, halo_surrogate as hs
out = {}
for n in (1024, 512, 256, 128):
    dx = 1000.0 / n
    lad = hs.build_ladder(dx, 160)
    c, c0 = A.collapse_config(dx, lad), A.load_collapse_config()
    lv = A.resolved_levels(dx)
    nd = {l.index: l.n_dec for l in lad.levels}
    out[str(n)] = dict(levels=list(lv), c_ratio=[c[3]["C%d" % l] / c0[3]["C%d" % l] for l in lv], n_dec=[nd[l] for l in lv],
                       tau_ratio=[c[1][l] / c0[1][l] for l in lv], sigma_cells=[A.level_sigma(l) / dx for l in lv])
print("REC " + json.dumps(out))
""", env=dict(LH_TRACER="none"))
    assert r["512"]["levels"] == list(range(4, 14)) and all(v == 1.0 for v in r["512"]["c_ratio"] + r["512"]["tau_ratio"]), r["512"]
    assert r["256"]["levels"] == [9, 10, 11, 12, 13] and all(abs(v - 0.125) < 1e-12 for v in r["256"]["c_ratio"]), r["256"]
    assert r["128"]["levels"] == [13], r["128"]
    for n in r:                                            # every resolved level is at least 1.13 cells; C scales as 8^(n_dec - n_ref)
        assert all(s >= 1.13 for s in r[n]["sigma_cells"]), (n, r[n])
        assert all(abs(t - 1) < 1e-3 for t in r[n]["tau_ratio"]), (n, r[n])


ALL = [test_cosmology, test_pins, test_ladder, test_settings, test_no_discodj, test_lp_bwd, test_ic_vs_fft, test_ic_adjoint, test_calibration,
       test_tiles, test_grad_f64, test_grad_f64_heft, test_cosmology_config, test_ic_vs_fft_w0wa, test_multi_config]

if __name__ == "__main__":
    import time
    want = sys.argv[1:]
    res = {}
    for t in ALL:
        if want and t.__name__[5:] not in want:
            continue
        t0 = time.time()
        try:
            t()
            res[t.__name__[5:]] = dict(ok=True, seconds=round(time.time() - t0, 1))
        except Exception as e:                              # report every test, do not stop at the first
            res[t.__name__[5:]] = dict(ok=False, seconds=round(time.time() - t0, 1), error=str(e)[-1200:])
        print(f"[suite] {t.__name__[5:]:14s} {'ok  ' if res[t.__name__[5:]]['ok'] else 'FAIL'} {res[t.__name__[5:]]['seconds']:7.1f} s"
              + ("" if res[t.__name__[5:]]["ok"] else "\n" + res[t.__name__[5:]]["error"]), flush=True)
    if not want:
        (RES / "gate_diffpm_cpu_suite.json").write_text(json.dumps(res, indent=1))
    print(f"[suite] {sum(1 for r in res.values() if r['ok'])} / {len(res)} ok", flush=True)
