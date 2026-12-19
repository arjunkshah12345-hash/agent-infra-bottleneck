#!/usr/bin/env python3
"""Measure realistic light-path CPU / latency / RSS on the host prototype.

Replaces the prereg placeholder P_light=$0 + 2 ms with measured host costs
(interpreter + CAS reads/writes) plus a modeled storage/sync overhead.

Writes results/lightpath_cost_r6/measurement.json (no secrets).
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.cas import WorkspaceCAS  # noqa: E402
from lightpath.classify import EditorOp, classify  # noqa: E402
from lightpath.interp import run_editor, run_pipeline  # noqa: E402
from lightpath.swe_editor import SweEditorState, run_swe_editor  # noqa: E402

OUT = ROOT / "results" / "lightpath_cost_r6" / "measurement.json"

# Host CPU accounting rate for light-path serve (same order as resume CPU
# amortization in prereg: $1e-5 per ~50 ms · vCPU → ~$0.72 / vCPU-hour).
# Used only to convert measured CPU-seconds into $ for ranking policies.
P_HOST_CPU_PER_S = 0.72 / 3600.0  # ≈ $2e-4 / s
# Object-store class PUT/GET amortised per light call that touches tip bytes.
P_STORE_PER_GB = 0.0004  # GET+PUT class; sensitivity reported separately
# Sync: tip gzip re-pack after mutating editor ops (create); read-only = 0.
TIP_SYNC_BYTES_CREATE = 2 * 1024  # ~2 KiB tip delta amortized
TIP_SYNC_BYTES_READONLY = 0

N_WARMUP = 20
N_ITERS = 200


def _rss_mb() -> float:
    # ru_maxrss is bytes on macOS, KiB on Linux
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024.0


def _seed_cas(n_files: int = 40, file_bytes: int = 4096) -> WorkspaceCAS:
    cas = WorkspaceCAS()
    cas.mkdir("pkg")
    body = (b"line %d placeholder text for light-path bench\n" % 0) * (file_bytes // 40 + 1)
    body = body[:file_bytes]
    for i in range(n_files):
        cas.write_file(f"pkg/f{i:03d}.txt", body)
        cas.write_file(f"pkg/m{i:03d}.py", b"x = %d\n" % i)
    cas.write_file("README.md", b"# demo\n" + b"x\n" * 100)
    return cas


def _bench_call(fn, iters: int = N_ITERS) -> dict:
    for _ in range(N_WARMUP):
        fn()
    times = []
    tracemalloc.start()
    t_cpu0 = time.process_time()
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    cpu_s = time.process_time() - t_cpu0
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    times.sort()
    return {
        "n": iters,
        "lat_ms_mean": statistics.fmean(times),
        "lat_ms_p50": times[len(times) // 2],
        "lat_ms_p95": times[int(0.95 * (len(times) - 1))],
        "lat_ms_p99": times[int(0.99 * (len(times) - 1))],
        "cpu_s_total": cpu_s,
        "cpu_ms_per_call": (cpu_s / iters) * 1000.0,
        "tracemalloc_peak_mb": peak / (1024 * 1024),
        "rss_max_mb": _rss_mb(),
    }


def main() -> None:
    cas = _seed_cas()
    # Force CAS materialization once
    _ = cas.read_bytes("pkg/f000.txt")

    benches: dict[str, dict] = {}

    def oh_view():
        run_editor(cas, EditorOp("view", "pkg/f000.txt", {}))

    def oh_view_range():
        run_editor(cas, EditorOp("view", "pkg/f000.txt", {"view_range": (1, 40)}))

    def oh_create():
        # unique path per call would blow memory; overwrite same path via write
        name = "pkg/_bench_create.txt"
        if cas.get_meta(name) is not None:
            # delete by overwriting empty then recreate via editor create needs absent
            # use raw write for reset
            cas.write_file(name + ".bak", b"")
        # create on a rotating path within a small set
        oh_create.i = getattr(oh_create, "i", 0) + 1
        p = f"pkg/_c{oh_create.i % 8}.txt"
        try:
            run_editor(cas, EditorOp("create", p, {"file_text": "hello\nworld\n"}))
        except Exception:
            cas.write_file(p, b"")
            # if exists, just write
            cas.write_file(p, b"hello\nworld\n")

    def bash_cat():
        elig = classify("cat pkg/f000.txt")
        run_pipeline(cas, elig.pipeline, cwd="")

    def bash_grep():
        elig = classify("grep -n placeholder pkg/f000.txt")
        run_pipeline(cas, elig.pipeline, cwd="")

    def bash_cd_ls():
        elig = classify("cd pkg && ls -1")
        run_pipeline(cas, elig.pipeline, cwd="")

    def swe_open():
        st = SweEditorState()
        run_swe_editor(cas, st, 'open "pkg/f000.txt"')

    def swe_goto():
        st = SweEditorState(current_file="pkg/f000.txt", display_path="/workspace/pkg/f000.txt")
        # approximate window state
        st.first_line = 1
        st.window = 100
        run_swe_editor(cas, st, "goto 10")

    for name, fn in [
        ("oh_view", oh_view),
        ("oh_view_range", oh_view_range),
        ("oh_create", oh_create),
        ("bash_cat", bash_cat),
        ("bash_grep", bash_grep),
        ("bash_cd_ls", bash_cd_ls),
        ("swe_open", swe_open),
        ("swe_goto", swe_goto),
    ]:
        benches[name] = _bench_call(fn)

    # Aggregate primary light-path latency: mix weighted toward editor views
    # (r4 audit: ~86% of light admits are editor).
    weights = {
        "oh_view": 0.35,
        "swe_open": 0.25,
        "swe_goto": 0.10,
        "oh_create": 0.05,
        "bash_cat": 0.10,
        "bash_grep": 0.10,
        "bash_cd_ls": 0.05,
    }
    lat_mean = sum(weights[k] * benches[k]["lat_ms_mean"] for k in weights)
    lat_p95 = sum(weights[k] * benches[k]["lat_ms_p95"] for k in weights)
    cpu_ms = sum(weights[k] * benches[k]["cpu_ms_per_call"] for k in weights)

    # $ per light call = host CPU + storage GET for read + tip sync for mutate
    # Assume 8 KiB mean CAS read per call; create adds tip sync.
    mean_read_gb = 8 * 1024 / 1e9
    cpu_cost = (cpu_ms / 1000.0) * P_HOST_CPU_PER_S
    store_get = mean_read_gb * P_STORE_PER_GB
    # mutate share ~5% (create) in the weight mix
    sync_gb = (weights["oh_create"] * TIP_SYNC_BYTES_CREATE) / 1e9
    store_sync = sync_gb * P_STORE_PER_GB
    p_light = cpu_cost + store_get + store_sync

    # Sensitivity multipliers on P_light
    sensitivity = {
        "p_light_x0.1": p_light * 0.1,
        "p_light_x1": p_light,
        "p_light_x10": p_light * 10,
        "lat_measured_ms": lat_mean,
        "lat_p95_mix_ms": lat_p95,
        "lat_prereg_placeholder_ms": 2.0,
    }

    out = {
        "host": {
            "platform": sys.platform,
            "rss_max_mb_process": _rss_mb(),
            "cas_files_seeded": 40 * 2 + 1,
        },
        "per_call_type": benches,
        "mix_weights": weights,
        "primary": {
            "light_lat_ms_mean": lat_mean,
            "light_lat_ms_p95_mix": lat_p95,
            "light_cpu_ms_mean": cpu_ms,
            "P_light_usd_per_call": p_light,
            "P_host_cpu_per_s": P_HOST_CPU_PER_S,
            "P_store_per_GB": P_STORE_PER_GB,
            "components_usd": {
                "cpu": cpu_cost,
                "store_get": store_get,
                "tip_sync": store_sync,
            },
            "note": (
                "Replaces prereg P_light=$0 + 2ms. Latency is measured host "
                "interpreter+CAS; $ is host-CPU amortization + object-store GET "
                "+ tip sync on mutating creates."
            ),
        },
        "sensitivity": sensitivity,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({"primary": out["primary"], "wrote": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
