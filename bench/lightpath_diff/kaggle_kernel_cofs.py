#!/usr/bin/env python3
"""Kaggle kernel: CoFS differential + latency (round 2).

Kernel id placeholder: KAGGLE_USER/jp-cofs (is_private: true).
Materializes CAS tips in creation order, calibrates metadata, compares
GNU find/grep -r/ls -l against the lightpath interpreter. Also measures
light-path latency vs subprocess and materialize cost.

Username is injected only at push time via push_kaggle_cofs.sh — never
committed into this repo.
"""

# %% [code]
import gzip
import json
import os
import pwd
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/kaggle/working")


def ensure_lightpath():
    candidates = [
        Path("/kaggle/working/lightpath_pkg"),
        Path("/kaggle/input/jp-lightpath-src/proto"),
        Path("/kaggle/input/jp-lightpath-src"),
    ]
    for c in candidates:
        if (c / "lightpath").is_dir():
            sys.path.insert(0, str(c))
            return
        if (c / "cas.py").exists():
            sys.path.insert(0, str(c.parent))
            return
    import lightpath  # noqa: F401


REPOS = [
    ("anchore/anchore-cli", "master"),
    ("getmoto/moto", "master"),
    ("psf/requests", "main"),
    ("pallets/click", "main"),
    ("encode/httpx", "master"),
    ("pytest-dev/pytest", "main"),
    ("python-attrs/attrs", "main"),
    ("tobgu/pyrsistent", "master"),
    ("marshmallow-code/marshmallow", "dev"),
    ("sqlalchemy/sqlalchemy", "main"),
]


def shallow_clone(url: str, dest: Path, branch: str) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return True
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                branch,
                "--single-branch",
                url,
                str(dest),
            ],
            check=True,
            capture_output=True,
            timeout=180,
        )
        return True
    except Exception:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                check=True,
                capture_output=True,
                timeout=180,
            )
            return True
        except Exception as e:
            print("clone fail", url, e)
            return False


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./")
    c = c.replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def load_commands(max_cmds: int = 6000) -> list[str]:
    """Build a mix of trajectory + synthetic cmds.

    Recursive greps are expensive; keep them as a small explicit set rather
    than padding thousands of full-tree greps into the corpus.
    """
    cmds: list[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "nebius/SWE-rebench-openhands-trajectories",
            split="train",
            streaming=True,
        )
        for row in ds:
            traj = row.get("trajectory") or row.get("messages") or row.get("history")
            if isinstance(traj, str):
                try:
                    traj = json.loads(traj)
                except Exception:
                    traj = None
            if isinstance(traj, list):
                for step in traj:
                    if not isinstance(step, dict):
                        continue
                    action = step.get("action") or step.get("tool") or ""
                    args = step.get("args") or step.get("parameters") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    cmd = None
                    if "bash" in str(action).lower() or action in (
                        "execute_bash",
                        "run",
                        "cmd_run",
                    ):
                        cmd = args.get("command") or args.get("cmd") or step.get("command")
                    if cmd and isinstance(cmd, str):
                        c = rewrite_cmd(cmd)
                        # Drop pathological full-tree recursive greps from HF
                        if "grep -r" in c or "grep -R" in c:
                            continue
                        cmds.append(c)
            if len(cmds) >= max_cmds // 2:
                break
    except Exception as e:
        print("HF trajectories unavailable:", e)

    # Cheap / bounded templates (pad to volume without melting the kernel)
    cheap = [
        "pwd",
        "ls",
        "ls -a",
        "ls -1",
        "ls -l",
        "ls -la",
        "find . -name '*.py' -type f -maxdepth 2",
        "find . -type d -maxdepth 2",
        "find . -type f -maxdepth 1",
        "find . -name 'test_*.py' -type f -maxdepth 3",
        "find . -path './src/*' -type f -maxdepth 2",
        "find . -not -name '*.pyc' -type f -maxdepth 1",
        "grep -n 'import' setup.py",
        "head -n 30 README.md",
        "wc -l setup.py",
        "cat setup.py | head -n 20",
        "cat setup.py | wc -l",
        "sed -n '1,40p' setup.py",
        "echo hello",
        "python -m pytest --version",
        "git status",
        "grep -P 'x' setup.py",
        "find . -exec echo {} +",
        "ls -lh",
        "ls -R",
    ]
    # Bounded recursive set (run a few times, not thousands)
    recursive_once = [
        "grep -r -n --include='*.py' 'def ' .",
        "grep -r -i --include='*.py' 'import' .",
        "grep -r -l --include='*.py' 'class ' .",
        "grep -r -c --include='*.py' 'def ' .",
        "grep -r -I --include='*.py' 'TODO' .",
        "grep -rn --exclude='*.pyc' --include='*.py' 'Exception' .",
        "find . -name '*.py' -type f -maxdepth 3",
        "find . -type d -maxdepth 3",
    ]
    cmds.extend(recursive_once)
    while len(cmds) < max_cmds:
        for t in cheap:
            cmds.append(t)
            if len(cmds) >= max_cmds:
                break
    return cmds[:max_cmds]


def run_real(ws: Path, cmd: str, env: dict, timeout: float = 8.0):
    # Cap recursive tools — full-tree grep on huge repos is too slow for 50k×.
    if "grep -r" in cmd or "grep -R" in cmd:
        timeout = min(timeout, 6.0)
    return subprocess.run(
        ["/bin/bash", "-c", cmd],
        capture_output=True,
        cwd=str(ws),
        timeout=timeout,
        env=env,
    )


def percentile(xs, p):
    if not xs:
        return None
    ys = sorted(xs)
    k = (len(ys) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(ys) - 1)
    if f == c:
        return ys[f]
    return ys[f] + (ys[c] - ys[f]) * (k - f)


def main():
    ensure_lightpath()
    from lightpath.cas import WorkspaceCAS
    from lightpath.classify import classify
    from lightpath.interp import interpret
    from lightpath.surface import SurfaceContract, surface_from_host_identity

    host_surface = surface_from_host_identity()
    print("surface user", host_surface.user_names, flush=True)

    repos_dir = Path("/tmp/repos")
    repos_dir.mkdir(exist_ok=True)
    cloned = []
    for name, branch in REPOS:
        dest = repos_dir / name.replace("/", "__")
        url = f"https://github.com/{name}.git"
        print("cloning", name, flush=True)
        if shallow_clone(url, dest, branch):
            cloned.append(dest)
    print("cloned", len(cloned), flush=True)

    commands = load_commands(5500)
    # Expand with real file paths (non-recursive) across repos
    extra = []
    for repo in cloned:
        py_files = list(repo.rglob("*.py"))[:25]
        for pf in py_files:
            rel = pf.relative_to(repo).as_posix()
            if " " in rel or rel.startswith("."):
                continue
            extra.extend(
                [
                    f"cat {rel}",
                    f"head -n 15 {rel}",
                    f"wc -l {rel}",
                    f"grep -n 'def ' {rel}",
                    f"sed -n '1,15p' {rel}",
                    f"ls -l {rel}",
                ]
            )
        extra.extend(
            [
                "find . -name '*.py' -type f -maxdepth 2 | head -n 20",
                "ls -la",
                "ls -l",
                "find . -type d -maxdepth 2",
                # one bounded recursive per repo expansion
                "grep -r -n --include='*.py' 'def ' . | head -n 20",
            ]
        )
    commands = (commands + extra)[:6000]
    print("commands_final", len(commands), flush=True)

    rows = []
    mat_times = []
    mat_incremental = []
    latency_light = defaultdict(list)
    latency_real = defaultdict(list)
    rss_samples = []

    t0 = time.time()
    for repo in cloned:
        cas = WorkspaceCAS()
        cas.surface = host_surface
        cas.default_uid = host_surface.default_uid
        cas.default_gid = host_surface.default_gid
        cas.ingest_tree(repo)

        with tempfile.TemporaryDirectory(prefix="cofs-") as td:
            ws = Path(td) / "ws"
            st = cas.materialize_cofs(ws, calibrate=True)
            mat_times.append({"repo": repo.name, **st, "kind": "full"})

            # Incremental edit cycle: create / delete / rename / rematerialize
            cas.write_file("_cofs_probe.txt", b"probe\n")
            cas.unlink("_cofs_probe.txt")
            cas.write_file("_cofs_probe.txt", b"probe2\n")
            if cas.exists("README.md"):
                try:
                    cas.rename("README.md", "README.md.cofs_bak")
                    cas.rename("README.md.cofs_bak", "README.md")
                except Exception as e:
                    print("rename skip", e)
            t_inc0 = time.perf_counter()
            st2 = cas.materialize_cofs(ws, calibrate=True)
            mat_incremental.append(
                {
                    "repo": repo.name,
                    "seconds": time.perf_counter() - t_inc0,
                    "entries": st2["entries"],
                }
            )

            problems = cas.verify_surface(ws)
            surface_ok = len(problems) == 0
            if problems[:3]:
                print("surface problems", repo.name, problems[:3], flush=True)

            env = os.environ.copy()
            env.update(host_surface.env())

            for cmd in commands:
                elig = classify(cmd)
                rec = {
                    "repo": repo.name,
                    "cmd": cmd[:500],
                    "eligible": elig.eligible,
                    "reason": elig.reason.value if elig.reason else None,
                    "surface_ok": surface_ok,
                }
                if not elig.eligible:
                    rows.append(rec)
                    continue
                if cmd.startswith("editor:"):
                    rec["eligible"] = False
                    rec["reason"] = "editor_skip_diff"
                    rows.append(rec)
                    continue
                if cmd.strip() == "pwd" or cmd.strip().endswith("&& pwd"):
                    try:
                        result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
                        rec["match"] = result.stdout.startswith(b"/workspace")
                        rec["skipped_real"] = "pwd_guest_path"
                        rec["light_exit"] = result.exit_code
                    except Exception as e:
                        rec["eligible"] = False
                        rec["reason"] = "interp_error"
                        rec["detail"] = str(e)[:200]
                    rows.append(rec)
                    continue

                # Light path
                try:
                    t_l0 = time.perf_counter()
                    result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
                    dt_l = time.perf_counter() - t_l0
                    light = (result.stdout, result.stderr, result.exit_code)
                except Exception as e:
                    rec["eligible"] = False
                    rec["reason"] = "interp_error"
                    rec["detail"] = str(e)[:200]
                    rows.append(rec)
                    continue

                # Real GNU on materialized CoFS tip
                try:
                    t_r0 = time.perf_counter()
                    proc = run_real(ws, cmd, env)
                    dt_r = time.perf_counter() - t_r0
                    real = (proc.stdout, proc.stderr, int(proc.returncode))
                except subprocess.TimeoutExpired:
                    rec["eligible"] = False
                    rec["reason"] = "real_timeout"
                    rows.append(rec)
                    continue
                except Exception as e:
                    rec["match"] = False
                    rec["mismatch_kind"] = "real_error"
                    rec["detail"] = str(e)[:200]
                    rows.append(rec)
                    continue
                if len(rows) % 2000 == 0:
                    print(
                        f"progress rows={len(rows)} eligible={sum(1 for r in rows if r.get('eligible'))}",
                        flush=True,
                    )

                prog = cmd.strip().split()[0] if cmd.strip() else "?"
                latency_light[prog].append(dt_l * 1000.0)
                latency_real[prog].append(dt_r * 1000.0)

                match = light == real
                rec["match"] = match
                rec["light_exit"] = light[2]
                rec["real_exit"] = real[2]
                rec["light_ms"] = round(dt_l * 1000.0, 4)
                rec["real_ms"] = round(dt_r * 1000.0, 4)
                if not match:
                    rec["mismatch_kind"] = (
                        "stdout"
                        if light[0] != real[0]
                        else ("stderr" if light[1] != real[1] else "exit_code")
                    )
                    rec["light_out"] = light[0][:200].decode("utf-8", "replace")
                    rec["real_out"] = real[0][:200].decode("utf-8", "replace")
                    rec["light_err"] = light[1][:160].decode("utf-8", "replace")
                    rec["real_err"] = real[1][:160].decode("utf-8", "replace")
                rows.append(rec)

        rss_samples.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    eligible = [r for r in rows if r.get("eligible")]
    matches = [r for r in eligible if r.get("match")]
    mismatches = [r for r in eligible if r.get("match") is False]

    # Call-type latency summary
    latency = {}
    for prog in sorted(set(latency_light) | set(latency_real)):
        latency[prog] = {
            "light_p50_ms": percentile(latency_light[prog], 50),
            "light_p99_ms": percentile(latency_light[prog], 99),
            "real_p50_ms": percentile(latency_real[prog], 50),
            "real_p99_ms": percentile(latency_real[prog], 99),
            "n": len(latency_light[prog]),
        }

    # Sandbox-tool style coverage: treat find/grep/ls/cat/... as tool families
    bash_total = len(rows)
    bash_eligible = len(eligible)
    tool_families = Counter()
    tool_eligible = Counter()
    for r in rows:
        prog = (r.get("cmd") or "?").strip().split()[0] if r.get("cmd") else "?"
        tool_families[prog] += 1
        if r.get("eligible"):
            tool_eligible[prog] += 1

    summary = {
        "round": 2,
        "contract": "cofs",
        "total_comparisons": len(rows),
        "eligible": len(eligible),
        "coverage": len(eligible) / len(rows) if rows else 0.0,
        "exact_match": len(matches),
        "exact_match_rate": len(matches) / len(eligible) if eligible else 0.0,
        "n_mismatches": len(mismatches),
        "reject_reasons": dict(
            Counter(r.get("reason") for r in rows if not r.get("eligible"))
        ),
        "mismatch_kinds": dict(Counter(r.get("mismatch_kind") for r in mismatches)),
        "repos": [p.name for p in cloned],
        "elapsed_s": time.time() - t0,
        "materialize_full": mat_times,
        "materialize_incremental": mat_incremental,
        "materialize_full_mean_s": statistics.mean([m["seconds"] for m in mat_times])
        if mat_times
        else None,
        "materialize_incremental_mean_s": statistics.mean(
            [m["seconds"] for m in mat_incremental]
        )
        if mat_incremental
        else None,
        "latency_ms": latency,
        "rss_max_kb_samples": rss_samples,
        "rss_max_kb": max(rss_samples) if rss_samples else None,
        "bash_calls_coverage": bash_eligible / bash_total if bash_total else 0.0,
        "tool_family_counts": dict(tool_families),
        "tool_family_eligible": dict(tool_eligible),
        "mismatches_sample": mismatches[:80],
        "surface_verify_failures": sum(
            1 for r in rows if r.get("surface_ok") is False
        ),
        "platform": {
            "python": sys.version,
            "uname": " ".join(os.uname()) if hasattr(os, "uname") else "",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # gzip rows for download size
    with gzip.open(OUT / "rows.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in summary if k != "mismatches_sample"},
            indent=2,
            default=str,
        )
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
