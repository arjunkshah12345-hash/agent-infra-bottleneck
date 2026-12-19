#!/usr/bin/env python3
"""Kaggle kernel: editor fidelity FRESH held-out ≥10k/framework.

Kernel: KAGGLE_USER/jp-editor-fidelity-r6 (is_private: true).
EVAL=sha1(instance_id) odd; FRESH=sha1[-2] odd within EVAL.
Replays admitted editor ops vs trajectory GT; stop at mutating bash.
"""

# %% [code]
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

OUT = Path("/kaggle/working")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
REPO_CACHE = Path("/tmp/jp-repos")
TARGET = 10_000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ensure_paths():
    roots = [
        Path("/kaggle/input/jp-lightpath-src"),
        Path("/kaggle/working"),
    ]
    for root in roots:
        proto = root / "proto"
        if (proto / "lightpath").is_dir():
            sys.path.insert(0, str(proto))
        if (root / "lightpath").is_dir():
            sys.path.insert(0, str(root))
        fid = root / "bench" / "editor_fidelity"
        if (fid / "fidelity_lib.py").is_file():
            sys.path.insert(0, str(fid))
    # Always materialize fidelity_lib into working for import reliability
    for src in (
        Path("/kaggle/input/jp-lightpath-src/fidelity_lib.py"),
        Path("/kaggle/input/jp-lightpath-src/bench/editor_fidelity/fidelity_lib.py"),
        Path("/kaggle/working/bench/editor_fidelity/fidelity_lib.py"),
    ):
        if src.is_file():
            dest = Path("/kaggle/working/fidelity_lib.py")
            dest.write_text(src.read_text())
            sys.path.insert(0, "/kaggle/working")
            break
    # Dataset root itself may be importable
    sys.path.insert(0, "/kaggle/input/jp-lightpath-src")


ensure_paths()
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

try:
    from fidelity_lib import (  # noqa: E402
        detect_oh_guest_prefix,
        detect_swe_root_display,
        ensure_repo,
        ingest_with_guest_prefix,
        replay_oh_run,
        replay_swe_run,
        slice_bucket,
    )
except ModuleNotFoundError:
    # Last-resort: exec from known dataset path
    import importlib.util

    p = Path("/kaggle/input/jp-lightpath-src/bench/editor_fidelity/fidelity_lib.py")
    spec = importlib.util.spec_from_file_location("fidelity_lib", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    detect_oh_guest_prefix = mod.detect_oh_guest_prefix
    detect_swe_root_display = mod.detect_swe_root_display
    ensure_repo = mod.ensure_repo
    ingest_with_guest_prefix = mod.ingest_with_guest_prefix
    replay_oh_run = mod.replay_oh_run
    replay_swe_run = mod.replay_swe_run
    slice_bucket = mod.slice_bucket

from lightpath.cas import WorkspaceCAS  # noqa: E402


def summarize(results_by_fw: dict) -> dict:
    out = {}
    for fw, rows in results_by_fw.items():
        match = sum(1 for r in rows if r.status == "match")
        mism = sum(1 for r in rows if r.status == "mismatch")
        compared = match + mism
        out[fw] = {
            "compared": compared,
            "match": match,
            "mismatch": mism,
            "exact_match_rate": match / compared if compared else None,
            "by_category": {},
        }
        cats = defaultdict(lambda: {"match": 0, "mismatch": 0})
        for r in rows:
            if r.status in ("match", "mismatch"):
                cats[r.category][r.status] += 1
        for c, d in cats.items():
            n = d["match"] + d["mismatch"]
            out[fw]["by_category"][c] = {
                **d,
                "compared": n,
                "exact_match_rate": d["match"] / n if n else None,
            }
    return out


def load_base_commits() -> dict:
    bc = {}
    # SWE-rebench
    try:
        p = hf_hub_download("nebius/SWE-rebench", "data/train-00000-of-00001.parquet", repo_type="dataset")
        # may be multi-file — scan hub cache
    except Exception as e:
        log("rebench download note", e)
        p = None
    for f in Path("/tmp/hf/hub").rglob("*.parquet"):
        if "SWE-rebench" in str(f) and "SWE-rebench-openhands" not in str(f) and "SWE-agent" not in str(f):
            try:
                t = pq.read_table(f, columns=["instance_id", "repo", "base_commit"])
                for i in range(t.num_rows):
                    bc[t.column("instance_id")[i].as_py()] = (
                        t.column("repo")[i].as_py(),
                        t.column("base_commit")[i].as_py(),
                    )
            except Exception:
                pass
    # bundled swebench_bc
    for cand in (
        Path("/kaggle/input/jp-lightpath-src/swebench_bc.json"),
        Path("/kaggle/working/swebench_bc.json"),
    ):
        if cand.exists():
            for k, v in json.loads(cand.read_text()).items():
                bc.setdefault(k, (v[0], v[1]))
    log("base_commits", len(bc))
    return bc


def run_oh(bc: dict) -> list:
    oh_path = hf_hub_download(
        "nebius/SWE-rebench-openhands-trajectories",
        "trajectories.parquet",
        repo_type="dataset",
    )
    log("OH parquet", oh_path)
    jobs = defaultdict(list)
    pf = pq.ParquetFile(oh_path)
    scanned = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["instance_id", "repo", "trajectory"])
        for i in range(t.num_rows):
            iid = t.column("instance_id")[i].as_py()
            if slice_bucket(iid) != "fresh":
                continue
            if iid not in bc:
                continue
            repo, commit = bc[iid]
            jobs[(repo, commit)].append((iid, t.column("trajectory")[i].as_py()))
            scanned += 1
        if scanned >= TARGET * 4:
            break
    order = sorted(jobs.keys(), key=lambda k: -len(jobs[k]))
    log("OH queued", scanned, "batches", len(order))
    rows = []
    for repo, commit in order:
        if sum(1 for r in rows if r.status in ("match", "mismatch")) >= TARGET:
            break
        try:
            repo_dir = ensure_repo(REPO_CACHE, repo, commit)
        except Exception as e:
            log("clone fail", repo, e)
            continue
        for iid, traj in jobs[(repo, commit)]:
            if sum(1 for r in rows if r.status in ("match", "mismatch")) >= TARGET:
                break
            guest = detect_oh_guest_prefix(traj)
            cas = WorkspaceCAS()
            try:
                ingest_with_guest_prefix(cas, repo_dir, guest)
                res, _ = replay_oh_run(traj, cas, guest)
                rows.extend(res)
            except Exception as e:
                log("replay fail", iid, e)
            n = sum(1 for r in rows if r.status in ("match", "mismatch"))
            if n % 500 == 0 and n:
                log("OH compared", n)
        # prune
        import shutil
        for p in list(REPO_CACHE.iterdir()) if REPO_CACHE.exists() else []:
            if p.is_dir() and p.name != repo.replace("/", "__"):
                shutil.rmtree(p, ignore_errors=True)
    return rows


def run_swe(bc: dict) -> list:
    # download one shard at a time
    rows = []
    for i in range(12):
        if sum(1 for r in rows if r.status in ("match", "mismatch")) >= TARGET:
            break
        try:
            shard = hf_hub_download(
                "nebius/SWE-agent-trajectories",
                f"data/train-{i:05d}-of-00012.parquet",
                repo_type="dataset",
            )
        except Exception as e:
            log("swe shard fail", i, e)
            continue
        log("SWE shard", shard)
        pf = pq.ParquetFile(shard)
        jobs = defaultdict(list)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            cols = {name: t.column(name) for name in t.column_names}
            for j in range(t.num_rows):
                iid = cols["instance_id"][j].as_py()
                if slice_bucket(iid) != "fresh":
                    continue
                if iid not in bc:
                    continue
                repo, commit = bc[iid]
                jobs[(repo, commit)].append((iid, cols["trajectory"][j].as_py()))
        for repo, commit in sorted(jobs.keys(), key=lambda k: -len(jobs[k])):
            if sum(1 for r in rows if r.status in ("match", "mismatch")) >= TARGET:
                break
            try:
                repo_dir = ensure_repo(REPO_CACHE, repo, commit)
            except Exception as e:
                log("clone fail", repo, e)
                continue
            for iid, traj in jobs[(repo, commit)]:
                if sum(1 for r in rows if r.status in ("match", "mismatch")) >= TARGET:
                    break
                root = detect_swe_root_display(traj)
                cas = WorkspaceCAS()
                try:
                    cas.ingest_tree(repo_dir)
                    res, _ = replay_swe_run(traj, cas, root_display=root)
                    rows.extend(res)
                except Exception as e:
                    log("swe replay fail", iid, e)
            import shutil
            for p in list(REPO_CACHE.iterdir()) if REPO_CACHE.exists() else []:
                if p.is_dir() and p.name != repo.replace("/", "__"):
                    shutil.rmtree(p, ignore_errors=True)
        n = sum(1 for r in rows if r.status in ("match", "mismatch"))
        log("SWE compared after shard", i, n)
    return rows


def main():
    REPO_CACHE.mkdir(parents=True, exist_ok=True)
    bc = load_base_commits()
    by_fw = {}
    by_fw["openhands"] = run_oh(bc)
    summary_oh = {
        "slice": "fresh",
        "eval_rule": "sha1(instance_id) odd",
        "slice_rule": "debug=sha1[-2] even; fresh=sha1[-2] odd (within EVAL)",
        "target_per_fw": TARGET,
        "frameworks": summarize({"openhands": by_fw["openhands"]}),
    }
    (OUT / "fresh_oh.json").write_text(json.dumps(summary_oh, indent=2))
    log("wrote fresh_oh", summary_oh["frameworks"])

    by_fw["swe-agent"] = run_swe(bc)
    summary = {
        "slice": "fresh",
        "eval_rule": "sha1(instance_id) odd",
        "slice_rule": "debug=sha1[-2] even; fresh=sha1[-2] odd (within EVAL)",
        "target_per_fw": TARGET,
        "frameworks": summarize(by_fw),
        "wrappers": "bench/editor_fidelity/wrappers.md",
    }
    (OUT / "fresh_both.json").write_text(json.dumps(summary, indent=2))
    (OUT / "fresh_swe.json").write_text(json.dumps({
        **summary,
        "frameworks": summarize({"swe-agent": by_fw["swe-agent"]}),
    }, indent=2))
    log("DONE", json.dumps(summary["frameworks"]))


if __name__ == "__main__":
    main()
