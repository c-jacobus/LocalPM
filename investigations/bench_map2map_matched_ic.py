"""map2map's redshift-dependent N-body emulator (Jamieson+ 2024, arXiv:2408.07699; NbodyD2DStyledVNet, weights
~/map2map/map2map/model_parameters/zdep_d2d.pt) on the SAME matched Quijote linear field as bench_codes_matched_ic.py (2026-11-02
code audit). Input = Quijote fiducial #0's own Zel'dovich displacement at unit growth (the emulator's training input: Quijote LH
1 Gpc/h, 512^3, so this box is exactly the training resolution and cosmology range); style = (Omega_m, D(z = 0) = 1); the box is run
as 64 periodic-padded 128^3 crops (pad 48), the author's own inference layout (run_map2map_1gpc.py), float16 autocast as there.
Times: warm forward per crop x 64 (plus the host assembly), and the backward pass wrt the input of one crop (the gradient cost
of the emulator, float16 and float32). Positions = q + Psi_pred -> bench_codes_matched_ic.save_result (the shared analysis).

    cd investigations && python bench_map2map_matched_ic.py        -> OUT/delta_map2map_zdep.npy + meta (then `compare`)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.argv = [sys.argv[0], "pos"]                        # bench_codes_matched_ic reads MODE at import
import bench_codes_matched_ic as BC                    # noqa: E402

M2M = Path.home() / "map2map"
sys.path.insert(0, str(M2M))
import torch  # noqa: E402
from torch.amp import autocast  # noqa: E402
from map2map.models.nbody_d2d import NbodyD2DStyledVNet  # noqa: E402
from map2map.data.norms.cosmology import D as D_m2m, dis as dis_norm_fn  # noqa: E402
from map2map.data.subbox import Subbox  # noqa: E402
from map2map.utils import load_model_state_dict  # noqa: E402

RES, BOX, DX = BC.RES, BC.BOX, BC.DX
OM, Z = BC.META["Omega_m"], 0.0
NDIV, PAD = (4, 4, 4), ((48,) * 2,) * 3
MODEL = M2M / "map2map" / "model_parameters" / "zdep_d2d.pt"
dev = torch.device("cuda")

# the shared field's Zel'dovich displacement (unit growth, q = i dx): (512, 512, 512, 3) float32 -> (3, N, N, N)
psi = onp.load(BC.QC / "gp_grid_512.npy")
assert psi.shape == (RES, RES, RES, 3), psi.shape
disp = torch.from_numpy(onp.ascontiguousarray(psi.transpose(3, 0, 1, 2))).float()
del psi
std_in = float(disp.std())
dis_norm_fn(disp, z=Z, Om=OM)                          # in place: divide by dis_std * D(z)
Dz = torch.tensor([D_m2m(Z, Om=OM)]).float().to(dev)
Om_t = torch.tensor([OM]).float().to(dev)

model = NbodyD2DStyledVNet(2, 3, 3)
state = torch.load(MODEL, map_location=dev, weights_only=True)
load_model_state_dict(model, state["model"])
model.to(dev).eval()
n_par = sum(p.numel() for p in model.parameters())
print(f"map2map zdep: {n_par:,} parameters; input std {std_in:.3f} Mpc/h, normalised std {float(disp.std()):.4f}; Om {OM}, Dz {float(Dz):.4f}", flush=True)

sb = Subbox(model, 3, (RES,) * 3, NDIV, PAD, dev)
ncrop = int(onp.prod(NDIV))


def run_all():
    with torch.no_grad(), autocast("cuda", dtype=torch.float16):
        for c in range(ncrop):
            sb.forward(disp, Om_t, Dz, indx=c)
    torch.cuda.synchronize()


# warm-up (cuDNN autotune + allocator), then the timed pass
t = time.time(); run_all(); t_first = time.time() - t
sb.dis_out.zero_()
torch.cuda.reset_peak_memory_stats()
t = time.time(); run_all(); t_fwd = time.time() - t
peak_fwd = torch.cuda.max_memory_allocated() / 2 ** 30
print(f"forward: first {t_first:.1f} s, warm {t_fwd:.2f} s for {ncrop} crops ({t_fwd / ncrop:.3f} s/crop), peak {peak_fwd:.1f} GiB", flush=True)

# one crop's pure model time and its backward wrt the input (the emulator's gradient cost), float16 and float32
sb.setCrop(0)
x0 = disp[sb.crop_inds].unsqueeze(0).to(dev)
times = {}
for prec in ("fp16", "fp32"):
    ctx = autocast("cuda", dtype=torch.float16) if prec == "fp16" else torch.autocast("cuda", enabled=False)
    with torch.no_grad(), ctx:
        model(x0, Om_t, Dz); torch.cuda.synchronize()
        t = time.time()
        for _ in range(3):
            model(x0, Om_t, Dz)
        torch.cuda.synchronize(); tf = (time.time() - t) / 3
    xg = x0.clone().requires_grad_(True)
    try:
        torch.cuda.reset_peak_memory_stats()
        with ctx:
            y, _ = model(xg, Om_t, Dz)
            y.float().sum().backward()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(2):
            xg.grad = None
            with ctx:
                y, _ = model(xg, Om_t, Dz)
                y.float().sum().backward()
        torch.cuda.synchronize(); tb = (time.time() - t) / 2
        pk = torch.cuda.max_memory_allocated() / 2 ** 30
    except RuntimeError as e:                          # noqa: BLE001  (report, do not fake)
        tb, pk = None, None
        print(f"backward {prec} failed: {str(e)[:200]}", flush=True)
    times[prec] = dict(t_model_crop=tf, t_fwd_bwd_crop=tb, peak_gib=pk)
    print(f"{prec}: model forward {tf:.3f} s/crop, forward+backward {tb if tb is None else round(tb, 3)} s/crop, peak {pk} GiB", flush=True)
del xg, x0

dis_out = sb.dis_out.clone()
dis_norm_fn(dis_out, undo=True, z=Z, Om=OM)
q = onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float64) * DX] * 3, indexing="ij"), -1)
pos = q + dis_out.numpy().transpose(1, 2, 3, 0).astype(onp.float64)
del q, dis_out
rec = dict(code="map2map (zdep emulator)", mesh="U-Net, 64 crops of 128^3 + 48 pad", nstep=0, a_start=None, lpt="ZA input",
           integrator="NbodyD2DStyledVNet (Jamieson+ 2024), float16 autocast", n_params=n_par, model=str(MODEL),
           t_forward=t_fwd, t_forward_first=t_first, t_forward_per_crop=t_fwd / ncrop, gpu_peak_gib_forward=peak_fwd,
           t_grad=None if times["fp16"]["t_fwd_bwd_crop"] is None else times["fp16"]["t_fwd_bwd_crop"] * ncrop,
           t_grad_note="64 x one crop's forward+backward wrt its input (float16); no host assembly counted", crop_times=times,
           hardware="1 A100-80GB", style=dict(Omega_m=OM, Dz=float(Dz)), input_std_mpc=std_in, output_std_mpc=float(onp.std(pos - onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float64) * DX] * 3, indexing="ij"), -1))))
del sb, model, state
torch.cuda.empty_cache()                                # the analysis (JAX, float64 CIC) shares the GPU with torch's cache
BC.save_result("map2map_zdep", pos.reshape(-1, 3), rec)
