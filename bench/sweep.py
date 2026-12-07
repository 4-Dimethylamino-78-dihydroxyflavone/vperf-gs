"""Train one staged scene at several settings and score every result on the same pixels.

    python sweep.py --scene <staged scene> --engine <perf-gs checkout> --out <folder> \
        balanced:4 balanced:2 balanced:1 balanced:2:1000000 quality:2

Each run is `preset:divisor[:max-splats[:seed]]`. The scene must be one perf-gs
reads as it is (images/ + binary PINHOLE sparse/0): a stage kept by
`vperf-gs --keep-stage`, or COLMAP's undistorted output. Every eighth view is
held out. For each run this records the trainer's time, the memory it took
(the process's peak commit, the system's lowest free commit, the GPU's peak),
and the held-out PSNR and SSIM with the splat drawn at full, half and quarter
size (eval_ply.py). A run whose result.json exists is skipped, so a sweep can
be stopped and started again.

Run it with the trainer's Python. The memory figures are Windows-only.
"""

import argparse
import ctypes
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024.0 ** 3
WINDOWS = os.name == "nt"

if WINDOWS:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                    ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                    ("avail_extended", ctypes.c_uint64)]

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                    ("exe", ctypes.c_char * 260)]

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                    ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]


def commit_free() -> float | None:
    """GiB the system can still commit."""
    if not WINDOWS:
        return None
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_page / GIB


def gpu_used() -> float | None:
    """GiB in use on the first GPU, every process counted."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.splitlines()[0]) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def children(pid: int) -> list[int]:
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    entry = ProcessEntry()
    entry.size = ctypes.sizeof(entry)
    found = []
    more = kernel32.Process32First(snapshot, ctypes.byref(entry))
    while more:
        if entry.parent == pid:
            found.append(entry.pid)
        more = kernel32.Process32Next(snapshot, ctypes.byref(entry))
    kernel32.CloseHandle(snapshot)
    return found


class Watch(threading.Thread):
    """Samples memory while a process runs. A venv's python.exe is a launcher
    that starts the real interpreter as a child, so the child is the one whose
    peak is wanted; its handle is held open so the peak can be read after it
    has gone."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.handles: dict[int, int] = {}
        self.low_commit = commit_free()
        self.high_gpu = gpu_used()

    def run(self) -> None:
        tick = 0
        while not self.stop.wait(0.25):
            free = commit_free()
            if free is not None and (self.low_commit is None or free < self.low_commit):
                self.low_commit = free
            if WINDOWS and tick < 40:
                for pid in [self.pid, *children(self.pid)]:
                    if pid not in self.handles:
                        handle = kernel32.OpenProcess(0x1000, False, pid)
                        if handle:
                            self.handles[pid] = handle
            if tick % 4 == 0:
                used = gpu_used()
                if used is not None and (self.high_gpu is None or used > self.high_gpu):
                    self.high_gpu = used
            tick += 1

    def peak_commit(self) -> float | None:
        """The largest peak commit among the watched processes, in GiB."""
        peaks = []
        for handle in self.handles.values():
            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                peaks.append(counters.peak_pagefile / GIB)
            kernel32.CloseHandle(handle)
        return max(peaks) if peaks else None


def run_watched(command: list[str], cwd: Path, env: dict, log: Path) -> dict:
    before_commit, before_gpu = commit_free(), gpu_used()
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as sink:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT)
        watch = Watch(process.pid)
        watch.start()
        code = process.wait()
        watch.stop.set()
        watch.join()
    return {
        "exit": code, "wall_s": time.perf_counter() - started,
        "commit_free_before_gib": before_commit, "commit_free_lowest_gib": watch.low_commit,
        "gpu_used_before_gib": before_gpu, "gpu_used_peak_gib": watch.high_gpu,
        "process_peak_commit_gib": watch.peak_commit(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="preset:divisor[:max-splats[:seed]]")
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--engine", type=Path, required=True, help="the perf-gs checkout")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--score-at", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--fit-at", type=int, default=4, help="the divisor the training views are scored at")
    ap.add_argument("--extra", default="", help="more trainer options for every run, as one quoted string")
    ap.add_argument("--tag", default="", help="added to each run's name, to keep runs with --extra apart")
    cli = ap.parse_args()

    scene, out = cli.scene.resolve(), cli.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(cli.engine.resolve() / "src"))

    for spec in cli.runs:
        parts = spec.split(":")
        preset, divisor = parts[0], int(parts[1])
        max_splats = int(parts[2]) if len(parts) > 2 and parts[2] else None
        seed = int(parts[3]) if len(parts) > 3 and parts[3] else None
        label = spec.replace(":", "_").replace("+", "plus") + (f"_{cli.tag}" if cli.tag else "")
        run_dir = out / "outputs" / "train" / label
        result_path = out / f"{label}.json"
        if result_path.is_file():
            print(f"[sweep] {spec}: already done", flush=True)
            continue

        command = [sys.executable, "-m", "trainer.frontend.app", "--scene", str(scene), "--no-viewer",
                   "--save-ply", "--run-name", label, "--preset", preset, "--downsample", str(divisor),
                   "--eval", "1", "--eval-holdout-stride", str(cli.stride), "--final-test-psnr", "--run-report"]
        if max_splats is not None:
            command += ["--max-splats", str(max_splats)]
        if seed is not None:
            command += ["--seed", str(seed)]
        command += shlex.split(cli.extra)
        print(f"[sweep] {spec}: training", flush=True)
        result = {"spec": spec, "extra": cli.extra, "preset": preset, "divisor": divisor, "max_splats": max_splats, "seed": seed,
                  "train": run_watched(command, out, env, out / f"{label}.train.log")}

        report_path = run_dir / "run_report.json"
        if result["train"]["exit"] == 0 and report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            timing, quality = report.get("timing", {}), report.get("quality", {})
            result["report"] = {
                "size": [report["scene"]["width"], report["scene"]["height"]],
                "n_train": report["scene"]["n_train"], "n_test": report["scene"]["n_test"],
                "iters": report.get("iters_completed"),
                "train_wall_s": timing.get("train_wall_s"), "train_active_s": timing.get("train_active_s"),
                "process_wall_s": timing.get("process_wall_s"),
                "splats": report["model"]["n_gaussians"], "max_splats": report["model"].get("max_splats"),
                "psnr_at_train_size": quality.get("psnr_srgb"), "ssim_at_train_size": quality.get("ssim_srgb"),
                "gpu_planned_gib": report.get("memory", {}).get("gpu", {}).get("total_bytes", 0) / GIB or None,
                "memory": {k: v for k, v in report.get("memory", {}).items() if not isinstance(v, dict)},
            }
            ply = run_dir / "output.ply"
            result["ply_mb"] = ply.stat().st_size / 1e6 if ply.is_file() else None
            result["scores"] = {}
            for at in cli.score_at:
                score_path = out / f"{label}.at{at}.json"
                scored = run_watched([sys.executable, str(HERE / "eval_ply.py"), str(run_dir), str(scene),
                                      "--downsample", str(at), "--stride", str(cli.stride),
                                      "--out", str(score_path)], out, env, out / f"{label}.at{at}.log")
                if scored["exit"] == 0 and score_path.is_file():
                    score = json.loads(score_path.read_text(encoding="utf-8"))
                    result["scores"][str(at)] = {k: score[k] for k in
                                                 ("size", "psnr", "ssim", "sort_overflow", "render_ms")}
                else:
                    result["scores"][str(at)] = {"error": f"exit {scored['exit']}"}

            # The same splat on views it trained on (at quarter size unless told): the gap to the
            # held-out score is what the poses and the view count cost, not the image size.
            fit_path = out / f"{label}.fit.json"
            fitted = run_watched([sys.executable, str(HERE / "eval_ply.py"), str(run_dir), str(scene),
                                  "--downsample", str(cli.fit_at), "--stride", str(cli.stride), "--offset", str(cli.stride // 2),
                                  "--out", str(fit_path)], out, env, out / f"{label}.fit.log")
            if fitted["exit"] == 0 and fit_path.is_file():
                result["fit_psnr_at4"] = json.loads(fit_path.read_text(encoding="utf-8"))["psnr"]

        result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        train, rep = result["train"], result.get("report")
        if rep:
            scores = "  ".join(f"@{k} {v['psnr']:.2f}" if "psnr" in v else f"@{k} failed"
                               for k, v in result["scores"].items())
            print(f"[sweep] {spec}: {rep['size'][0]}x{rep['size'][1]}  train {rep['train_wall_s']:.0f} s "
                  f"(wall {train['wall_s']:.0f} s)  {rep['splats']:,} splats  "
                  f"peak commit {train['process_peak_commit_gib'] or 0:.2f} GiB  PSNR {scores}  "
                  f"fit {result.get('fit_psnr_at4') or 0:.2f}", flush=True)
        else:
            print(f"[sweep] {spec}: FAILED, exit {train['exit']} after {train['wall_s']:.0f} s; "
                  f"free commit fell to {train['commit_free_lowest_gib'] or 0:.1f} GiB "
                  f"(see {label}.train.log)", flush=True)


if __name__ == "__main__":
    main()
