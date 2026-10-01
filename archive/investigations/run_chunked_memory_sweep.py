"""Driver for `chunked_memory_sweep.py`: builds the full config grid, dispatches one process per
config across the node's 4 GPUs (round-robin, max 4 concurrent), collects each config's own JSON
result, and prints a final summary table. Run on the login-adjacent shell (this script itself
does no GPU work -- it only launches subprocesses that do, exactly as done manually earlier this
session, now just automated across the whole grid)."""
import json
import os
import subprocess
import time

OUT_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/chunked_memory_sweep"
os.makedirs(OUT_DIR, exist_ok=True)
PYTHON = "conda run -p /pscratch/sd/c/cjacobus/conda-envs/LagrangianCA python"
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chunked_memory_sweep.py")


def n_chunks_ghost_for(res_ghost):
    if res_ghost <= 144:
        return 1
    if res_ghost <= 288:
        return 8
    if res_ghost <= 432:
        return 16
    if res_ghost <= 576:
        return 32
    if res_ghost <= 864:
        return 64
    return 128


def chunk_size_local_for(res_local):
    if res_local <= 250:
        return 0
    return (res_local ** 3) // 8


def build_grid():
    configs = []

    # Sweep A: fixed chunk size (production-validated core=144/buf=30), same-res ghost
    # (ghost_factor=1), vary total box size via res_ghost -- 1000/2000/3000/4000 Mpc/h @ dx=3.4722.
    for res_ghost in [288, 576, 864, 1152]:
        configs.append(dict(res_core=144, buf_cells=30, res_ghost=res_ghost, ghost_factor=1,
                            group="A_boxsize_samegres"))

    # Sweep B: at the box sizes where A is expected to strain/fail, does ghost-mesh-decoupling
    # (coarser ghost mesh) restore feasibility? boxsize_ghost held fixed per row; ghost_factor
    # increases -> res_ghost decreases proportionally.
    for boxsize_mpc, res_ghost_native in [(3000, 864), (4000, 1152)]:
        for gf in [2, 4, 8]:
            res_ghost = res_ghost_native // gf
            if res_ghost < 36:
                continue
            configs.append(dict(res_core=144, buf_cells=30, res_ghost=res_ghost, ghost_factor=gf,
                                group=f"B_decouple_box{boxsize_mpc}"))

    # Sweep C: fixed production box (2000 Mpc/h, res_ghost=576, ghost_factor=1), vary chunk core
    # resolution to find the largest core size that still fits gradients.
    for res_core in [96, 128, 144, 176, 208, 256, 320]:
        configs.append(dict(res_core=res_core, buf_cells=30, res_ghost=576, ghost_factor=1,
                            group="C_corescan"))

    # Sweep D: fixed production box + core=144, vary buffer width (cells; ~50/100/150/200 Mpc/h
    # at dx=3.4722) -- the accuracy/memory tradeoff this project's own buffer-width work already
    # characterizes for ACCURACY; this sweep adds the MEMORY side of that same tradeoff.
    for buf_cells in [14, 29, 43, 58]:
        configs.append(dict(res_core=144, buf_cells=buf_cells, res_ghost=576, ghost_factor=1,
                            group="D_bufscan"))

    for c in configs:
        c["n_chunks_ghost"] = n_chunks_ghost_for(c["res_ghost"])
        c["res_local"] = c["res_core"] + 2 * c["buf_cells"]
        c["chunk_size_local"] = chunk_size_local_for(c["res_local"])
        c["tag"] = f"core{c['res_core']}_buf{c['buf_cells']}_ghost{c['res_ghost']}_gf{c['ghost_factor']}"
    return configs


def launch(cfg, gpu_idx):
    out_json = os.path.join(OUT_DIR, f"{cfg['tag']}.json")
    log_path = os.path.join(OUT_DIR, f"{cfg['tag']}.log")
    cfg["out_json"] = out_json
    cmd = (f"CUDA_VISIBLE_DEVICES={gpu_idx} JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_ALLOCATOR=platform "
          f"{PYTHON} {SCRIPT} {cfg['res_core']} {cfg['buf_cells']} {cfg['res_ghost']} "
          f"{cfg['ghost_factor']} {cfg['n_chunks_ghost']} {cfg['chunk_size_local']} {out_json} "
          f"> {log_path} 2>&1")
    proc = subprocess.Popen(cmd, shell=True)
    return proc


def main():
    configs = build_grid()
    print(f"Total configs: {len(configs)}", flush=True)
    n_gpus = 4
    PER_JOB_TIMEOUT_S = 480
    running = {}  # gpu_idx -> (proc, cfg, start_time)
    pending = list(configs)
    completed = []

    while pending or running:
        # fill free GPUs
        for gpu_idx in range(n_gpus):
            if gpu_idx not in running and pending:
                cfg = pending.pop(0)
                print(f"[gpu {gpu_idx}] launching {cfg['tag']} (group={cfg['group']})", flush=True)
                proc = launch(cfg, gpu_idx)
                running[gpu_idx] = (proc, cfg, time.time())
        time.sleep(5)
        for gpu_idx in list(running.keys()):
            proc, cfg, t_start = running[gpu_idx]
            if proc.poll() is not None:
                print(f"[gpu {gpu_idx}] finished {cfg['tag']} (exit={proc.returncode})", flush=True)
                completed.append(cfg)
                del running[gpu_idx]
            elif time.time() - t_start > PER_JOB_TIMEOUT_S:
                print(f"[gpu {gpu_idx}] TIMEOUT killing {cfg['tag']} after {PER_JOB_TIMEOUT_S}s",
                     flush=True)
                proc.kill()
                out_json = os.path.join(OUT_DIR, f"{cfg['tag']}.json")
                with open(out_json, "w") as f:
                    json.dump({"tag": cfg["tag"], **cfg, "fatal_error": "TIMEOUT",
                              "forward_ok": None, "grad_ok": None}, f, indent=2)
                completed.append(cfg)
                del running[gpu_idx]

    # aggregate
    rows = []
    for cfg in configs:
        out_json = os.path.join(OUT_DIR, f"{cfg['tag']}.json")
        if os.path.exists(out_json):
            with open(out_json) as f:
                r = json.load(f)
        else:
            r = {"tag": cfg["tag"], "fatal_error": "no output json (crashed before writing)"}
        rows.append(r)

    agg_path = os.path.join(OUT_DIR, "aggregate.json")
    with open(agg_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nAggregate written to {agg_path}", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    hdr = (f"{'tag':45s} {'res_local':>9s} {'res_ghost':>9s} {'gf':>3s} {'fwd':>5s} "
          f"{'fwd_GiB':>8s} {'grad':>5s} {'grad_GiB':>9s} {'grad_s':>7s}")
    print(hdr, flush=True)
    for r in rows:
        tag = r.get("tag", "?")
        res_local = r.get("res_local", "?")
        res_ghost = r.get("res_ghost", "?")
        gf = r.get("ghost_factor", "?")
        fwd = "OK" if r.get("forward_ok") else ("FAIL" if r.get("forward_ok") is False else "ERR")
        fwd_gib = r.get("forward_peak_gib")
        fwd_gib_s = f"{fwd_gib:.2f}" if isinstance(fwd_gib, (int, float)) else "?"
        grad = "OK" if r.get("grad_ok") else ("FAIL" if r.get("grad_ok") is False else "-")
        grad_gib = r.get("grad_peak_gib")
        grad_gib_s = f"{grad_gib:.2f}" if isinstance(grad_gib, (int, float)) else "?"
        grad_s = r.get("grad_wall_s")
        grad_s_s = f"{grad_s:.1f}" if isinstance(grad_s, (int, float)) else "-"
        print(f"{tag:45s} {str(res_local):>9s} {str(res_ghost):>9s} {str(gf):>3s} {fwd:>5s} "
             f"{fwd_gib_s:>8s} {grad:>5s} {grad_gib_s:>9s} {grad_s_s:>7s}", flush=True)


if __name__ == "__main__":
    main()
