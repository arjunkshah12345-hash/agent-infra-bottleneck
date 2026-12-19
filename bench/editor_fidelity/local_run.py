#!/usr/bin/env python3
"""Local editor fidelity: debug slice then fresh held-out slice.

Usage:
  PYTHONPATH=proto:bench/editor_fidelity python3 bench/editor_fidelity/local_run.py \
      --slice debug --target 500 --out results/editor_fidelity_r5/debug.json
  PYTHONPATH=proto:bench/editor_fidelity python3 bench/editor_fidelity/local_run.py \
      --slice fresh --target 500 --out results/editor_fidelity_r5/fresh.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fidelity_lib import (  # noqa: E402
    detect_oh_guest_prefix,
    detect_swe_root_display,
    ensure_repo,
    eval_sample,
    ingest_with_guest_prefix,
    replay_oh_run,
    replay_swe_run,
    slice_bucket,
)
from lightpath.cas import WorkspaceCAS  # noqa: E402

_OH_CANDS = list(
    (
        Path.home()
        / ".cache/huggingface/hub/datasets--nebius--SWE-rebench-openhands-trajectories/snapshots"
    ).glob("*/trajectories.parquet")
) + list(Path("/tmp/oh-traj").glob("**/*.parquet")) + list(Path("/tmp").glob("**/trajectories.parquet"))
if not _OH_CANDS:
    # download on demand
    from huggingface_hub import hf_hub_download
    _OH_CANDS = [Path(hf_hub_download(
        "nebius/SWE-rebench-openhands-trajectories",
        "trajectories.parquet",
        repo_type="dataset",
    ))]
OH_PARQUET = _OH_CANDS[0]
REBENCH = list(
    (
        Path.home() / ".cache/huggingface/hub/datasets--nebius--SWE-rebench/snapshots"
    ).glob("*/data/*.parquet")
) + list(Path("/tmp/swe-rebench").glob("data/*.parquet"))
_SWE_CANDS = list(
    (
        Path.home()
        / ".cache/huggingface/hub/datasets--nebius--SWE-agent-trajectories/snapshots"
    ).glob("*/data/train-00000-of-00012.parquet")
) + [Path("/tmp/swe-agent-traj-sample/data/train-00000-of-00012.parquet")]
SWE_PARQUET = next((p for p in _SWE_CANDS if p.exists()), _SWE_CANDS[-1])
REPO_CACHE = Path("/tmp/jp-repos")


def load_base_commits() -> dict:
    bc = {}
    for f in REBENCH:
        t = pq.read_table(f, columns=["instance_id", "repo", "base_commit"])
        for i in range(t.num_rows):
            bc[t.column("instance_id")[i].as_py()] = (
                t.column("repo")[i].as_py(),
                t.column("base_commit")[i].as_py(),
            )
    # Supplement with SWE-bench test (classic instance ids)
    for extra in (
        Path("/tmp/swe-bench/data/test-00000-of-00001.parquet"),
        ROOT / "results/editor_fidelity_r5/swebench_bc.json",
    ):
        if not extra.exists():
            continue
        if extra.suffix == ".json":
            import json as _json
            for k, v in _json.loads(extra.read_text()).items():
                bc.setdefault(k, (v[0], v[1]))
        else:
            t = pq.read_table(extra, columns=["instance_id", "repo", "base_commit"])
            for i in range(t.num_rows):
                bc.setdefault(
                    t.column("instance_id")[i].as_py(),
                    (t.column("repo")[i].as_py(), t.column("base_commit")[i].as_py()),
                )
    return bc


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


def _prune_repo_cache(keep_last: int = 3) -> None:
    """Keep only the most recently modified repos to bound disk use."""
    if not REPO_CACHE.is_dir():
        return
    kids = sorted(
        (p for p in REPO_CACHE.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    import shutil

    for p in kids[keep_last:]:
        try:
            shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


# Repos that blow disk/time on clone+ingest — skip for scale fidelity.
_OH_SKIP_REPOS = {
    "spacetelescope/jwst",
    "apache/airflow",
    "pandas-dev/pandas",
    "numpy/numpy",
    "scipy/scipy",
    "matplotlib/matplotlib",
    "scikit-learn/scikit-learn",
    "pytorch/pytorch",
    "tensorflow/tensorflow",
    "huggingface/transformers",
    "conan-io/conan",
    "sympy/sympy",
    "django/django",
    "Homebrew/brew",
}


def run_oh(bc: dict, which: str, target: int, t0: float) -> list:
    """Batch by (repo, commit) so each clone yields many compares."""
    from collections import defaultdict

    jobs = defaultdict(list)  # (repo, commit) -> [(iid, traj), ...]
    pf = pq.ParquetFile(OH_PARQUET)
    scanned = 0
    skipped_huge = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["instance_id", "repo", "trajectory"])
        for i in range(t.num_rows):
            iid = t.column("instance_id")[i].as_py()
            if slice_bucket(iid) != which:
                continue
            if iid not in bc:
                continue
            repo, commit = bc[iid]
            if repo in _OH_SKIP_REPOS:
                skipped_huge += 1
                continue
            traj = t.column("trajectory")[i].as_py()
            jobs[(repo, commit)].append((iid, traj))
            scanned += 1
        # Early stop collecting once we have ample instances (overshoot target)
        if scanned >= max(target * 4, 8000):
            break
    # Prefer mid-size batches (many compares, not mega-repos). Cap batch fanout.
    order = sorted(jobs.keys(), key=lambda k: (-min(len(jobs[k]), 40), -len(jobs[k])))
    print(
        f"[{time.time()-t0:5.0f}s] OH queued instances={scanned} "
        f"repo_batches={len(order)} skipped_huge={skipped_huge}",
        flush=True,
    )
    rows = []
    for repo, commit in order:
        if sum(1 for r in rows if r.status in ("match", "mismatch")) >= target:
            break
        batch = jobs[(repo, commit)]
        try:
            repo_dir = ensure_repo(REPO_CACHE, repo, commit)
        except Exception as e:
            print(f"[{time.time()-t0:5.0f}s] OH clone fail {repo}: {e}", flush=True)
            continue
        # Bound ingest cost: skip if working tree is huge
        try:
            du = sum(p.stat().st_size for p in repo_dir.rglob("*") if p.is_file())
        except Exception:
            du = 0
        if du > 80 * 1024 * 1024:  # 80 MiB unpacked
            print(
                f"[{time.time()-t0:5.0f}s] OH skip large tree {repo} "
                f"bytes={du}",
                flush=True,
            )
            _prune_repo_cache(keep_last=0)
            continue
        for iid, traj in batch:
            if sum(1 for r in rows if r.status in ("match", "mismatch")) >= target:
                break
            guest = detect_oh_guest_prefix(traj)
            cas = WorkspaceCAS()
            try:
                ingest_with_guest_prefix(cas, repo_dir, guest)
                res, _ = replay_oh_run(traj, cas, guest)
                rows.extend(res)
            except Exception as e:
                print(f"[{time.time()-t0:5.0f}s] OH replay fail {iid}: {e}", flush=True)
                continue
            n = sum(1 for r in rows if r.status in ("match", "mismatch"))
            if n % 50 < 3 or n in (200, 500, 1000, 2000, 5000, 10000):
                print(
                    f"[{time.time()-t0:5.0f}s] OH {which} compared={n} "
                    f"match={sum(1 for r in rows if r.status=='match')} "
                    f"mism={sum(1 for r in rows if r.status=='mismatch')} "
                    f"last={iid} repo={repo}",
                    flush=True,
                )
                ck = {
                    "slice": which,
                    "partial": True,
                    "target_per_fw": target,
                    "frameworks": summarize({"openhands": rows}),
                }
                Path(f"/tmp/fid_oh_{which}_ckpt.json").write_text(
                    json.dumps(ck, indent=2)
                )
        _prune_repo_cache(keep_last=1)
    return rows


def run_swe(bc: dict, which: str, target: int, t0: float) -> list:
    rows = []
    if not SWE_PARQUET.exists():
        print("SWE parquet missing", SWE_PARQUET, flush=True)
        return rows
    shards = sorted(SWE_PARQUET.parent.glob("train-*.parquet"))
    if not shards:
        shards = [SWE_PARQUET]
    for shard in shards:
        if sum(1 for r in rows if r.status in ("match", "mismatch")) >= target:
            break
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            if sum(1 for r in rows if r.status in ("match", "mismatch")) >= target:
                break
            t = pf.read_row_group(rg)
            cols = {name: t.column(name) for name in t.column_names}
            for i in range(t.num_rows):
                if sum(1 for r in rows if r.status in ("match", "mismatch")) >= target:
                    break
                iid = cols["instance_id"][i].as_py()
                if slice_bucket(iid) != which:
                    continue
                if iid not in bc:
                    continue
                repo, commit = bc[iid]
                traj = cols["trajectory"][i].as_py()
                root = detect_swe_root_display(traj)
                try:
                    repo_dir = ensure_repo(REPO_CACHE, repo, commit)
                except Exception as e:
                    print(
                        f"[{time.time()-t0:5.0f}s] SWE clone fail {repo}: {e}",
                        flush=True,
                    )
                    continue
                try:
                    cas = WorkspaceCAS()
                    cas.ingest_tree(repo_dir)
                    res, _ = replay_swe_run(traj, cas, root_display=root)
                    rows.extend(res)
                except Exception as e:
                    print(
                        f"[{time.time()-t0:5.0f}s] SWE replay fail {iid}: {e}",
                        flush=True,
                    )
                    continue
                try:
                    _prune_repo_cache(keep_last=40)
                except Exception:
                    pass
                n = sum(1 for r in rows if r.status in ("match", "mismatch"))
                if n % 50 < 5 or n in (500, 1000, 2000, 5000, 10000):
                    print(
                        f"[{time.time()-t0:5.0f}s] SWE {which} compared={n} "
                        f"last={iid}",
                        flush=True,
                    )
                if n > 0 and n % 500 == 0:
                    ck = {
                        "slice": which,
                        "partial": True,
                        "target_per_fw": target,
                        "frameworks": summarize({"swe-agent": rows}),
                    }
                    Path(f"/tmp/fid_swe_{which}_ckpt.json").write_text(
                        json.dumps(ck, indent=2)
                    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["debug", "fresh"], required=True)
    ap.add_argument("--target", type=int, default=500, help="per-framework compares")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fw", choices=["oh", "swe", "both"], default="both")
    args = ap.parse_args()
    t0 = time.time()
    print("loading base commits…", flush=True)
    bc = load_base_commits()
    print("bc", len(bc), flush=True)
    by_fw = {}
    if args.fw in ("oh", "both"):
        by_fw["openhands"] = run_oh(bc, args.slice, args.target, t0)
    if args.fw in ("swe", "both"):
        by_fw["swe-agent"] = run_swe(bc, args.slice, args.target, t0)
    summary = {
        "slice": args.slice,
        "eval_rule": "sha1(instance_id) odd",
        "slice_rule": "debug=sha1[-2] even; fresh=sha1[-2] odd (within EVAL)",
        "target_per_fw": args.target,
        "frameworks": summarize(by_fw),
        "mismatch_examples": {},
    }
    for fw, rows in by_fw.items():
        ex = [
            {"category": r.category, "detail": r.detail}
            for r in rows
            if r.status == "mismatch"
        ][:30]
        summary["mismatch_examples"][fw] = ex
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["frameworks"], indent=2))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
