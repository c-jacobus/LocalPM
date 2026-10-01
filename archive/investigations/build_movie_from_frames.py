"""Assemble the per-iteration PNG frames saved by `hmc_chunked_no_bias_v4_random_movie.py` into an
animated GIF (via Pillow, already available in the LagrangianCA env -- no imageio/ffmpeg needed).
Usage: python build_movie_from_frames.py <frames_dir> <out_gif> [stride] [duration_ms]
"""
import sys
from pathlib import Path
from PIL import Image


def main():
    frames_dir = Path(sys.argv[1])
    out_gif = Path(sys.argv[2])
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    duration_ms = int(sys.argv[4]) if len(sys.argv) > 4 else 120

    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        print(f"no frames found in {frames_dir}", flush=True)
        sys.exit(1)
    frame_paths = frame_paths[::stride]
    print(f"{len(frame_paths)} frames (stride={stride}) from {frames_dir}", flush=True)

    imgs = [Image.open(p).convert("P", palette=Image.ADAPTIVE, colors=128) for p in frame_paths]
    # hold the last frame longer so the final state is easy to read
    durations = [duration_ms] * (len(imgs) - 1) + [max(duration_ms * 6, 1000)]
    imgs[0].save(out_gif, save_all=True, append_images=imgs[1:], duration=durations, loop=0,
                optimize=True)
    size_mb = out_gif.stat().st_size / 1e6
    print(f"saved {out_gif} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
