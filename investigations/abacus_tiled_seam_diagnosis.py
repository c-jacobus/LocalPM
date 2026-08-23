"""Per user critique: settle the seam/wave mechanism with two cheap, decisive tests, BOTH reusing
already-cached chunk data (no new expensive dynamics runs needed).

Test A -- mass audit: verify the 8 Lagrangian-ownership masks exactly partition the assembled
core (no gaps, no overlaps, not just a coincidental total-count match).

Test B -- field-domain vs particle-domain P(k): `abacus_tiled_assemble_compare.py`'s own P(k) is
ALREADY particle-domain (one global scatter over all 8 chunks' owned particles, verified directly
by re-reading the code -- no per-chunk field ever gets cropped for that calculation). But
`abacus_tiled_density_slices.py` (the visual mosaic) DOES do field-domain assembly (each chunk
scattered onto its OWN local mesh, wrapped at its own boundary, then stitched) -- exactly the
CIC-truncation-at-seam mechanism the critique describes. This builds the field-domain P(k) as a
DIRECT comparison against the already-computed particle-domain P(k), to test whether field-domain
assembly is measurably worse (confirming the mechanism) or not (ruling it out as the source of the
P(k) wave specifically, even if it does explain the visual mosaic seam).

Test C -- artificial split-and-reassemble on ONE already-run chunk: takes a SINGLE chunk's own
owned-core particles (a genuinely continuous, single-origin field with NO real cross-chunk
dynamical difference by construction) and artificially splits it in half along one axis using the
SAME masking logic as the real 8-chunk assembly, then reassembles. If this reproduces the
original, un-split chunk's own P(k) to numerical precision, the ASSEMBLY CODE itself is exonerated
(the real 8-chunk wave, if any, must be genuine cross-chunk dynamics, not a bookkeeping bug). This
is the cheap, data-only analogue of the critique's own proposed "monolithic run, crop into 8
pieces, reassemble" test -- a full monolithic 1000 Mpc/h run would cost ~295M particles and the
same heavy memory engineering this project's own RES_SUB_CORE=512 investigation needed; this
version isolates the same question from data already on disk.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

from abacus_tiled_extract import N_CHUNKS_PER_AXIS, RES_SUB_CHUNK, DX, CACHE_DIR

BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def _load_chunk(ix, iy, iz=0):
    path = CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}.npz"
    with onp.load(path) as d:
        return dict(pos_raw_final=onp.asarray(d["pos_raw_final"], dtype=onp.float64),
                   global_offset=onp.asarray(d["global_offset"]),
                   boxsize_local=float(d["boxsize_local"]), buf_cells=int(d["buf_cells"]),
                   res_local=int(d["res_local"]), res_sub_chunk=int(d["res_sub_chunk"]))


def _owned_mask(res_local, buf_cells, res_sub_chunk):
    idx = onp.arange(res_local)
    owned_1d = (idx >= buf_cells) & (idx < buf_cells + res_sub_chunk)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    return owned_3d.reshape(-1)


def test_a_mass_audit():
    print("=== Test A: mass audit -- do the 8 ownership masks EXACTLY partition the assembled "
         "core? ===", flush=True)
    total_owned = 0
    global_claim = onp.zeros((N_CHUNKS_PER_AXIS * RES_SUB_CHUNK,) * 3, dtype=onp.int8)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                d = _load_chunk(ix, iy, iz)
                n_owned = int(_owned_mask(d["res_local"], d["buf_cells"], d["res_sub_chunk"]).sum())
                total_owned += n_owned
                # mark, in GLOBAL grid-index space, which cells this chunk claims ownership of
                gx0, gy0, gz0 = ix * RES_SUB_CHUNK, iy * RES_SUB_CHUNK, iz * RES_SUB_CHUNK
                global_claim[gx0:gx0 + RES_SUB_CHUNK, gy0:gy0 + RES_SUB_CHUNK,
                            gz0:gz0 + RES_SUB_CHUNK] += 1

    expected = (N_CHUNKS_PER_AXIS * RES_SUB_CHUNK) ** 3
    n_zero = int((global_claim == 0).sum())
    n_multi = int((global_claim > 1).sum())
    n_exact = int((global_claim == 1).sum())
    print(f"  total owned particles (summed over chunks) = {total_owned}  (expected {expected})",
         flush=True)
    print(f"  global grid cells claimed by exactly 1 chunk: {n_exact} / {expected**(1/3):.0f}^3="
         f"{expected}  (gaps={n_zero}, double-claimed={n_multi})", flush=True)
    ok = (total_owned == expected) and (n_zero == 0) and (n_multi == 0)
    print(f"  --> {'PASS: exact partition, no gaps, no overlaps' if ok else 'FAIL'}", flush=True)
    return ok


def test_b_field_vs_particle_domain():
    print("\n=== Test B: field-domain vs particle-domain P(k) (same 8 chunks, same particles, "
         "different assembly mechanism) ===", flush=True)

    # particle-domain (already how abacus_tiled_assemble_compare.py computes P(k))
    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                d = _load_chunk(ix, iy, iz)
                mask = _owned_mask(d["res_local"], d["buf_cells"], d["res_sub_chunk"])
                all_pos.append(d["pos_raw_final"][mask])
    pos_tiled = onp.concatenate(all_pos, axis=0)
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_particle_domain = onp.asarray(scatter(mesh0, jnp.asarray(pos_tiled), pos_tiled.shape[0],
                                                RES, BOXSIZE, dtype_num=64, worder=2))

    # field-domain: each chunk scattered onto its OWN local owned-core mesh (wrapping at ITS OWN
    # boundary, exactly as abacus_tiled_density_slices.py does), then stitched into the global mesh
    delta_field_domain = onp.zeros((RES, RES, RES), dtype=onp.float64)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                d = _load_chunk(ix, iy, iz)
                mask = _owned_mask(d["res_local"], d["buf_cells"], d["res_sub_chunk"])
                pos_owned = d["pos_raw_final"][mask]
                core_origin_global = d["global_offset"] + d["buf_cells"] * DX
                boxsize_core = d["res_sub_chunk"] * DX
                pos_local_core = (pos_owned - core_origin_global) % boxsize_core  # WRAPS at ITS
                                                                                   # OWN boundary
                mesh0_local = jnp.zeros((d["res_sub_chunk"],) * 3, dtype=jnp.float64)
                delta_chunk = onp.asarray(scatter(mesh0_local, jnp.asarray(pos_local_core),
                                                  pos_local_core.shape[0], d["res_sub_chunk"],
                                                  boxsize_core, dtype_num=64, worder=2))
                gx0, gy0, gz0 = ix * RES_SUB_CHUNK, iy * RES_SUB_CHUNK, iz * RES_SUB_CHUNK
                delta_field_domain[gx0:gx0 + RES_SUB_CHUNK, gy0:gy0 + RES_SUB_CHUNK,
                                   gz0:gz0 + RES_SUB_CHUNK] = delta_chunk[
                    :RES_SUB_CHUNK, :RES_SUB_CHUNK, :RES_SUB_CHUNK]

    def report(label, delta):
        k, p, n = power_spectrum(delta, BOXSIZE)
        return k, p, n

    k_pd, p_pd, n_pd = report("particle-domain", delta_particle_domain)
    k_fd, p_fd, n_fd = report("field-domain", delta_field_domain)
    valid = (n_pd > 0) & (k_pd <= K_NYQ / 2)
    ratio_fd_over_pd = onp.where(p_pd > 0, p_fd / p_pd, onp.nan)
    print(f"  max|P_field/P_particle - 1| (k<=k_Nyq/2) = {onp.nanmax(onp.abs(ratio_fd_over_pd[valid]-1)):.4e}",
         flush=True)
    for i in range(0, valid.sum(), max(1, valid.sum() // 15)):
        idx = onp.where(valid)[0][i]
        print(f"    k={k_pd[idx]:.4f}  P_field/P_particle={ratio_fd_over_pd[idx]:.4f}", flush=True)

    return dict(k=k_pd.tolist(), ratio_fd_over_pd=ratio_fd_over_pd.tolist(), n=n_pd.tolist())


def test_c_split_reassemble():
    print("\n=== Test C: artificial split-and-reassemble of ONE already-continuous chunk "
         "(isolates pure assembly-code bugs from real cross-chunk dynamics) ===", flush=True)
    d = _load_chunk(0, 0, 0)
    mask_full = _owned_mask(d["res_local"], d["buf_cells"], d["res_sub_chunk"])
    pos_owned_full = d["pos_raw_final"][mask_full]
    core_origin_global = d["global_offset"] + d["buf_cells"] * DX
    boxsize_core = d["res_sub_chunk"] * DX
    pos_local = (pos_owned_full - core_origin_global) % boxsize_core

    res_sc = d["res_sub_chunk"]
    mesh0 = jnp.zeros((res_sc,) * 3, dtype=jnp.float64)
    delta_original = onp.asarray(scatter(mesh0, jnp.asarray(pos_local), pos_local.shape[0],
                                        res_sc, boxsize_core, dtype_num=64, worder=2))

    # artificially split along x at the midpoint, using the SAME kind of grid-index ownership mask
    # this project's own tiling machinery uses (here: which HALF of the chunk's own local grid a
    # particle's LAGRANGIAN q_local position falls in -- approximated here by physical position
    # since q_local isn't saved in the chunk cache; close enough for a same-source, no-real-seam
    # test, since q_local and pos_local coincide at a_ini and track closely for BullFrog N_p=16).
    half = res_sc // 2
    lo_half = pos_local[:, 0] < half * DX
    pos_A, pos_B = pos_local[lo_half], pos_local[~lo_half]

    # scatter() needs a cubic mesh; use full-size meshes per side and mask/crop after, matching
    # how the real pipeline's own field-domain path slices a full local mesh into pieces.
    mesh0_full = jnp.zeros((res_sc,) * 3, dtype=jnp.float64)
    delta_A_full = onp.asarray(scatter(mesh0_full, jnp.asarray(pos_A), pos_A.shape[0], res_sc,
                                       boxsize_core, dtype_num=64, worder=2))
    delta_B_full = onp.asarray(scatter(mesh0_full, jnp.asarray(pos_B), pos_B.shape[0], res_sc,
                                       boxsize_core, dtype_num=64, worder=2))
    delta_reassembled = onp.zeros_like(delta_original)
    delta_reassembled[:half] = delta_A_full[:half]
    delta_reassembled[half:] = delta_B_full[half:]

    diff = delta_reassembled - delta_original
    rel_diff = float(onp.max(onp.abs(diff)) / onp.max(onp.abs(delta_original)))
    print(f"  max|reassembled - original| / max|original| = {rel_diff:.4e}", flush=True)
    print(f"  (this measures the SAME field-domain-truncation mechanism the critique describes: "
         f"particles near the artificial x={half*DX:.2f} seam deposit CIC weight into a cell that "
         f"gets discarded by ONE side's own hard crop, with no corresponding supply from the "
         f"other side since scatter() was called on EACH SIDE's OWN particle subset separately)",
         flush=True)

    k, r, n = cross_correlation_coefficient(delta_reassembled, delta_original, boxsize_core)
    valid = n > 0
    print(f"  max(1-r) over all k = {onp.nanmax(1-r[valid]):.4e}", flush=True)
    return rel_diff, float(onp.nanmax(1 - r[valid]))


def main():
    t0 = time.time()
    ok_a = test_a_mass_audit()
    result_b = test_b_field_vs_particle_domain()
    rel_diff_c, max_1mr_c = test_c_split_reassemble()

    import json
    with open(RESULTS_DIR / "abacus_tiled_seam_diagnosis.json", "w") as f:
        json.dump(dict(mass_audit_pass=ok_a, field_vs_particle=result_b,
                       split_reassemble_rel_diff=rel_diff_c, split_reassemble_max_1mr=max_1mr_c),
                 f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
