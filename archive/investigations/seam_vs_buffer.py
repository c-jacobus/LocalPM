"""How sharp is the chunk-face discontinuity, and does a wider buffer remove it?

The visible cross at the chunk faces in a rendered z=0 density is either (a) real structure that
happens to sit there, (b) a rendering/assembly mistake, or (c) genuine under-communication between
the patches -- each chunk sees its neighbours only through a buffer of 2LPT-sourced material, and
if that buffer is too thin the two sides of a face are evolved in measurably different
environments and their structures stop lining up.

METRIC. On the z=0 density slab, take the mean absolute column-to-column difference
`d[i] = mean_y |rho[i+1, y] - rho[i, y]|`. At a face this picks up the mismatch directly. Report
`d(face) / median(d)` -- a ratio of 1 means the face is indistinguishable from anywhere else in
the box, which is what "communicating properly" should look like. The ratio is used rather than
the raw value because a smoother field has smaller differences everywhere, so the raw number is
not comparable between the target and a band-limited fit.

Run one buffer per process: `CA_BUF` is read at import time by the harness.

    for B in 12 18 26 32; do CA_BUF=$B ... python3 seam_vs_buffer.py <field.npy>; done
"""
import os
import sys

import numpy as onp
import jax.numpy as jnp

import chunk_infer_galaxy_render as G
import chunk_infer_anneal as CA
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

BOX, RES = G.BOX, G.RES


def seam_ratio(rho2d, n_chunk):
    """`(ratio_x, ratio_y, baseline)` for the chunk faces of a `n_chunk^3` tiling."""
    dx_ = onp.abs(onp.diff(rho2d, axis=0)).mean(axis=1)
    dy_ = onp.abs(onp.diff(rho2d, axis=1)).mean(axis=0)
    faces = [c * (RES // n_chunk) for c in range(1, n_chunk)]
    base_x = onp.median(onp.delete(dx_, [f - 1 for f in faces]))
    base_y = onp.median(onp.delete(dy_, [f - 1 for f in faces]))
    rx = max(dx_[f - 1] / base_x for f in faces)
    ry = max(dy_[f - 1] / base_y for f in faces)
    return rx, ry, 0.5 * (base_x + base_y)


def main():
    field = sys.argv[1]
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    dL = onp.load(field).astype(onp.float64)
    if G.FIT_SMOOTH > 0 and os.environ.get("SB_SMOOTH", "0") != "0":
        dL = G.taper_smooth(dL, G.FIT_SMOOTH, BOX / RES)
    pos, _, _ = G.forward_state(cosmo, dL)
    rho = G.matter_slab(pos, BOX / 2.0, G.SLAB)
    rx, ry, base = seam_ratio(rho, CA.N_CHUNK)
    print(f"  buf={CA.BUF:3d} cells = {CA.BUF * CA.DX:6.1f} Mpc/h   res_local={CA.NL:4d}   "
          f"seam/interior:  x={rx:6.3f}  y={ry:6.3f}   (interior |d rho| = {base:.4f})",
          flush=True)


if __name__ == "__main__":
    main()
