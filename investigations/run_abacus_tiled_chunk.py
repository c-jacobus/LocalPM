import sys
from abacus_tiled_subchunk import run_subchunk

if __name__ == "__main__":
    ix, iy, iz = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    tag = sys.argv[4] if len(sys.argv) > 4 else f"{ix}_{iy}_{iz}"
    run_subchunk(ix, iy, iz, out_tag=tag, force=True)
