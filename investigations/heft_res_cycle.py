"""SAMPLING_RESULTS 9.116: HMC cycle time of the potential-width HEFT galaxy likelihood per resolution configuration -- the production gradient
(cosmo3.build(): U(s, theta) and value_and_grad w.r.t. (phases, theta), bias-marginalised likelihood, the reversible N-body adjoint with
OM_REVERSIBLE=1), on ph3001's data brought to the model grid (exact Fourier truncation of the 256^3 galaxy field and phases, the field re-windowed
to the model's CIC mesh as in heft_res_convergence.py). One configuration per process (the grid is fixed at import):
    python heft_res_cycle.py prep OUTDIR                         -> OUTDIR/cycdata_N{64,128,256}.npz (CPU)
    OM_DATA_FILE=OUTDIR/cycdata_N{N}.npz OM_RES=N OM_NC=N OM_NP=n OM_MF=m python heft_res_cycle.py time OUTDIR"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
MODE, OUT = sys.argv[1], Path(sys.argv[2]); NH, BOX = 256, 500.0
SRC = os.environ.get("RC_SRC", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/sbc_data_ph3001.npz")


def trunc(Fh, n, scale):
    h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH] if n < NH else onp.r_[0:h, h + 1:NH]
    out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]
    out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]
    return out * scale


def cic_window(n):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); h = BOX / n / 2
    sc = lambda k: onp.sinc(k * h / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


if MODE == "prep":
    z = onp.load(SRC); Fd = onp.fft.rfftn(z["data"] - 1.0); Fs = onp.fft.rfftn(z["s"]); WH = cic_window(NH); OUT.mkdir(parents=True, exist_ok=True)
    for n in (64, 128, 256):
        d = 1.0 + onp.fft.irfftn(trunc(Fd / WH, n, (n / NH) ** 3) * cic_window(n), s=(n,) * 3)
        s = onp.fft.irfftn(trunc(Fs, n, (n / NH) ** 1.5), s=(n,) * 3)
        onp.savez(OUT / f"cycdata_N{n}.npz", data=d, s=s); print(f"N {n}: data mean {d.mean():.4f} sd {d.std():.3f}; s sd {s.std():.4f}")
    sys.exit(0)

sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3 as C3                                    # noqa: E402
M = C3.M; N, NP, MF = M.RES, M.SPLIT_NP, int(os.environ.get("OM_MF", 1)); t0 = time.time()
PO, T3, Ut, vgt = C3.build(); th0 = jnp.asarray(T3.theta_of(M.OM_TRUE)); s = jnp.asarray(PO.s_true)
t_build = time.time() - t0


def tm(f, reps=5):
    a = time.time(); jax.block_until_ready(f()); first = time.time() - a; ts = []
    for _ in range(reps):
        a = time.time(); jax.block_until_ready(f()); ts.append(time.time() - a)
    return float(onp.median(ts)), first


tU, cU = tm(lambda: Ut(s, th0)); tG, cG = tm(lambda: vgt(s, th0))
rec = dict(N=N, per_gpc=2 * N, NP=NP, MF=MF, U_s=tU, value_and_grad_s=tG, first_call_U_s=cU, first_call_grad_s=cG, setup_s=t_build,
           reversible=os.environ.get("OM_REVERSIBLE", "0"), U_true=float(Ut(s, th0)))
print(f"[cycle] {2 * N}/Gpc x{MF} mesh{' + in-loop PGD' if os.environ.get('OM_PGDL') else ''}, {NP} steps: U {tU:.3f} s, U + grad (phases, theta) {tG:.3f} s | first calls (compile) {cU:.0f} / {cG:.0f} s, setup {t_build:.0f} s", flush=True)
rec["pgdl"] = os.environ.get("OM_PGDL", ""); json.dump(rec, open(OUT / f"cycle_N{N}_np{NP}{'_mf' + str(MF) if MF > 1 else ''}{'_pgd' + rec['pgdl'] if rec['pgdl'] else ''}.json", "w"))
