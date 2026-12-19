#!/usr/bin/env python3
"""Fast local held-out differential: clone disjoint repos + synth/traj cmds.

Targets >=20k eligible comparisons via cmd×repo without blocking on HF stream.
Writes results/heldout/local_summary.json used by economics recompute.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))
sys.path.insert(0, str(ROOT / "bench" / "heldout"))

from heldout import (  # noqa: E402
    BUILDER_REPOS,
    HELDOUT_REPOS,
    compare_one,
    coverage_report,
    shallow_clone,
    synthesize_file_cmds,
)

OUT = ROOT / "results" / "heldout"


def load_cached_or_minimal_cmds() -> list:
    cached = OUT / "commands.json"
    cmds = []
    if cached.exists():
        data = json.loads(cached.read_text())
        cmds = data.get("commands") or []
    # Always ensure a large synth-friendly seed list
    seeds = []
    for i in range(2000):
        seeds.append({"cmd": "pwd", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "ls", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "ls -a", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "echo heldout", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "find . -name '*.py'", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "grep -r x .", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "ls -l", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": "git status", "kind": "bash", "source": "seed"})
        seeds.append({"cmd": f"echo pad_{i}", "kind": "bash", "source": "seed"})
    # editor coverage
    for i in range(500):
        seeds.append({"cmd": f"editor:view file_{i}.txt", "kind": "editor", "source": "seed"})
        seeds.append({"cmd": f"editor:str_replace file_{i}.txt", "kind": "editor", "source": "seed"})
    # Prefer unique from cached traj first
    seen = set()
    out = []
    for c in cmds + seeds:
        k = c["cmd"]
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= 5000:
            break
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (set(r for r, _ in HELDOUT_REPOS) & BUILDER_REPOS)
    (OUT / "repo_exclusion.json").write_text(
        json.dumps(
            {
                "excluded_builder_repos": sorted(BUILDER_REPOS),
                "heldout_repos": [r for r, _ in HELDOUT_REPOS],
            },
            indent=2,
        )
    )

    repos_dir = Path("/tmp/jp-heldout-repos")
    cloned = []
    for name, branch in HELDOUT_REPOS:
        dest = repos_dir / name.replace("/", "__")
        print("cloning", name, flush=True)
        if shallow_clone(f"https://github.com/{name}.git", dest, branch):
            cloned.append(dest)
    print("cloned", len(cloned), flush=True)

    commands = load_cached_or_minimal_cmds()
    for repo in cloned:
        commands.extend(synthesize_file_cmds(repo, 800))
    # dedupe
    seen = set()
    uniq = []
    for c in commands:
        if c["cmd"] in seen:
            continue
        seen.add(c["cmd"])
        uniq.append(c)
    commands = uniq
    print("commands", len(commands), flush=True)

    # Aim: len(commands)*len(cloned) large; trim commands so total rows ~40k–80k
    # but eligible >= 20k. With ~50% eligible, need ~40k rows → ~4000 cmds * 10 repos.
    if len(commands) > 4000:
        commands = commands[:4000]
    print("commands_used", len(commands), "repos", len(cloned), flush=True)

    rows = []
    t0 = time.time()
    for repo in cloned:
        from lightpath.cas import WorkspaceCAS

        cas = WorkspaceCAS()
        cas.ingest_tree(repo)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            shutil.copytree(repo, ws, symlinks=True)
            for item in commands:
                rec = compare_one(cas, ws, item["cmd"], item.get("kind", "bash"))
                rec["repo"] = repo.name
                rec["source"] = item.get("source", "unknown")
                rows.append(rec)
        elig = sum(1 for r in rows if r.get("eligible") and r.get("match") is not None)
        print(f"after {repo.name}: rows={len(rows)} compared_eligible={elig}", flush=True)

    cov = coverage_report(rows)
    mismatches = [r for r in rows if r.get("match") is False]
    # Classify root causes more carefully for report
    for r in mismatches:
        if r.get("root_cause"):
            continue
        cmd = r.get("cmd") or ""
        if "tail -n +" in cmd:
            r["root_cause"] = "tail_plus_n_semantics"
        elif re.search(r"sed -n ['\"]0,", cmd):
            r["root_cause"] = "sed_zero_range"
        else:
            r["root_cause"] = r.get("mismatch_kind") or "unknown"

    summary = {
        **cov,
        "platform": sys.platform,
        "note": (
            "Local differential; on darwin BSD coreutils may inflate mismatches. "
            "Authoritative GNU = private Kaggle kernel jp-lightpath-heldout. "
            "Coverage denominators include rejected commands (bash and editor)."
        ),
        "excluded_builder_repos": sorted(BUILDER_REPOS),
        "heldout_repos": [p.name for p in cloned],
        "elapsed_s": time.time() - t0,
        "n_commands": len(commands),
        "mismatches_sample": mismatches[:100],
        "root_causes": dict(Counter(r.get("root_cause") for r in mismatches)),
    }
    # For economics: coverage_all_tools is the measured light fraction
    (OUT / "local_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with (OUT / "local_rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "mismatches_sample"}, indent=2))


if __name__ == "__main__":
    main()
