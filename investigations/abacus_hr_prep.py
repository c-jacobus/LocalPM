"""AbacusSummit base c000_ph000 at dx = 1.95 for the matched-IC harness (2026-11-04, user: "figure ... vs Quijote HR and abacus"):
1024^3 lattice over the full periodic 2 Gpc/h box, z = 0.2, written into the harness's sim dir abacus2g so that
`QH_RES=1024 QH_BOX=2000 QH_ZEND=0.2 QH_DIR=/pscratch/sd/c/cjacobus/Abacus_harness quijote_hr_matched_forward.py run|compare abacus2g` work.
  ic    : Abacus's OWN real-phase IC displacement (abacus_tiled_extract_realphase.py's 1024^3 grad_phi_ini_grid, unit growth, the same
          field bench_codes_matched_ic.py truncates to 512), delta_L = -i k . psi spectrally (Nyquist planes zeroed), 2LPT of that field
          (aliased fft_2lpt, CPU, float32) -> psi1_1024 / psi2_1024 / dL_1024; ABSOLUTE check: sigma_8 of the grid vs the band-limited
          prediction (Quijote P(k) shape rescaled to Abacus's sigma_8 0.8079, as bench_codes does; asserted within 3%).
  truth : the z = 0.2 public A particle subsample (field_rv_A + halo_rv_A, 3%), CIC counts on 1024^3 (GPU, float32), delta = n / nbar
          - 1, CIC window divided out -- the harness's analysis_delta -- and P_shot = V / N_sample -> delta_true_1024_z0.2 + truth.json.
    python abacus_hr_prep.py ic|truth"""
import glob, json, os, sys, time
from pathlib import Path
import numpy as onp

MODE = sys.argv[1]
if MODE == "ic":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
jax.config.update("jax_enable_x64", True)

RES, BOX = 1024, 2000.0
DX = BOX / RES
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g")
AB_IC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_cache_res512_tiled_realphase/superbox_ic_res1024_box2000000_realphase")
ABD = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos/z0.200"
S8 = 0.8079


def kgrid():
    k1 = (2 * onp.pi * onp.fft.fftfreq(RES, DX)).astype(onp.float32)
    kz = (2 * onp.pi * onp.fft.rfftfreq(RES, DX)).astype(onp.float32)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def ic():
    t0 = time.time()
    src = onp.load(AB_IC / "grad_phi_ini_grid.npy", mmap_mode="r")
    assert src.shape[:3] == (RES,) * 3, src.shape
    kx, ky, kz = kgrid()
    nyq = onp.pi / DX
    dk = onp.zeros((RES, RES, RES // 2 + 1), onp.complex64)
    for a, ka in enumerate((kx, ky, kz)):
        dk -= (1j * onp.where(onp.abs(ka) >= nyq * (1 - 1e-6), 0.0, ka)).astype(onp.complex64) * \
            onp.fft.rfftn(onp.asarray(src[..., a], onp.float32)).astype(onp.complex64)
    del src
    from hyppm.lightcone import chunk_hmc_mosaic as M
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    pk = M.gf.load_pk()
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
    N = RES ** 3
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum(dtype=onp.float64) / (N * DX ** 3))) * S8 / 0.834
    s8 = float(onp.sqrt((wH * abs(dk) ** 2 * W8 ** 2).sum(dtype=onp.float64)) / N)
    del K, x8, W8, Pk, wH
    dL = onp.fft.irfftn(dk, s=(RES,) * 3).astype(onp.float32)
    del dk
    rec = dict(sim="abacus2g", res=RES, box=BOX, std_dL=float(dL.std()), sigma8_field=s8, sigma8_expected_bandlimited=s8_exp,
               ratio=s8 / s8_exp, sigma8_cosmology=S8)
    print("[ic] ABSOLUTE:", json.dumps(rec), flush=True)
    assert 0.97 < s8 / s8_exp < 1.03, "linear field miscalibrated"
    onp.save(OUT / f"dL_{RES}.npy", dL)
    from hyppm.ic.local_2lpt import fft_2lpt
    p1, p2 = fft_2lpt(jnp.asarray(dL), BOX, aliased=True)
    onp.save(OUT / f"psi1_{RES}.npy", onp.asarray(p1, onp.float32)); del p1
    onp.save(OUT / f"psi2_{RES}.npy", onp.asarray(p2, onp.float32)); del p2
    p512 = json.load(open(OUT / "prep.json")) if (OUT / "prep.json").exists() else {}
    p512[f"res{RES}"] = rec
    json.dump(p512, open(OUT / "prep.json", "w"), indent=1)
    print(f"[ic] done {time.time() - t0:.0f} s", flush=True)


def truth():
    from abacusnbody.data.read_abacus import read_asdf
    from hyppm.paint_gather import scatter_multi_scan
    t0 = time.time()
    files = sorted(glob.glob(f"{ABD}/field_rv_A/*.asdf")) + sorted(glob.glob(f"{ABD}/halo_rv_A/*.asdf"))
    dep = jax.jit(lambda c, p, w: c + scatter_multi_scan(p, w, RES, BOX, 2 ** 22, 2)[0])
    cnt = jnp.zeros((RES,) * 3, jnp.float32)
    ntot = 0
    for i, fn in enumerate(files):
        pos = onp.asarray(read_asdf(fn, load=["pos"], verbose=False)["pos"], onp.float32) + onp.float32(BOX / 2)
        pos = onp.mod(pos, onp.float32(BOX))
        ntot += pos.shape[0]
        bs = 1 << 26
        for lo in range(0, pos.shape[0], bs):                         # fixed block shape (one compile): zero-weight padding
            blk = pos[lo:lo + bs]
            m = blk.shape[0]
            w = onp.zeros((bs, 1), onp.float32); w[:m] = 1.0
            if m < bs:
                blk = onp.concatenate([blk, onp.full((bs - m, 3), BOX / 2, onp.float32)])
            cnt = dep(cnt, jnp.asarray(blk), jnp.asarray(w))
        if i % 10 == 0:
            print(f"  [{i + 1}/{len(files)}] n {ntot} ({time.time() - t0:.0f} s)", flush=True)
    delta = cnt * jnp.float32(RES ** 3 / ntot) - jnp.float32(1.0)
    del cnt
    kx, ky, kz = kgrid()
    sinc = lambda x: onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))
    W = jnp.asarray((sinc(kx * DX / 2) * sinc(ky * DX / 2) * sinc(kz * DX / 2)).astype(onp.float32) ** 2)
    d = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(delta) / W, s=(RES,) * 3).astype(jnp.float32))
    del delta, W
    onp.save(OUT / f"delta_true_{RES}_z0.2.npy", d)
    s = float(d.std()); sk = float(((d.astype(onp.float64) - d.mean()) ** 3).mean() / s ** 3)
    rec = dict(sim="abacus2g", source="AbacusSummit_base_c000_ph000 z=0.2 field_rv_A + halo_rv_A (3%), CIC 1024^3, window deconvolved",
               n_sample=int(ntot), n_implied_over_6912cubed=ntot / 0.03 / 6912.0 ** 3, P_shot=BOX ** 3 / ntot,
               evolved=dict(sigma=s, skew=sk, max=float(d.max()), frac_gt_10=float((d > 10).mean())))
    json.dump(rec, open(OUT / "truth.json", "w"), indent=1)
    print("[truth]", json.dumps(rec), f"{time.time() - t0:.0f} s", flush=True)


dict(ic=ic, truth=truth)[MODE]()
