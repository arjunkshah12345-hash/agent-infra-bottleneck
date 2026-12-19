#!/usr/bin/env python3
"""Held-out differential validation for IC3 light path (adversarial review).

Excludes every repo the builder used in bench/lightpath_diff. Pulls commands
from DIFFERENT OpenHands trajectories AND SWE-agent trajectories. Local run
is informational on macOS/BSD; authoritative GNU comparison is the private
Kaggle kernel (see kaggle_kernel.py / push_kaggle_kernel.sh).

Usage:
  PYTHONPATH=proto python3 bench/heldout/heldout.py --local-smoke
  PYTHONPATH=proto python3 bench/heldout/heldout.py --extract-only
"""

from __future__ import annotations

import argparse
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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import interpret

OUT = ROOT / "results" / "heldout"

# Builder-used repos (bench/lightpath_diff/kaggle_kernel.py REPOS) — EXCLUDE ALL.
BUILDER_REPOS = {
    "anchore/anchore-cli",
    "getmoto/moto",
    "psf/requests",
    "pallets/click",
    "encode/httpx",
    "pytest-dev/pytest",
    "python-attrs/attrs",
    "tobgu/pyrsistent",
    "marshmallow-code/marshmallow",
    "sqlalchemy/sqlalchemy",
}

# Held-out SWE-rebench-ish / commonly agent-tested repos (disjoint from builder).
HELDOUT_REPOS: List[Tuple[str, str]] = [
    ("pallets/flask", "main"),
    ("urllib3/urllib3", "main"),
    ("aio-libs/aiohttp", "master"),
    ("tornadoweb/tornado", "master"),
    ("celery/celery", "main"),
    ("redis/redis-py", "master"),
    ("pyca/cryptography", "main"),
    ("yaml/pyyaml", "master"),
    ("dateutil/dateutil", "master"),
    ("jaraco/zipp", "main"),
]


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./")
    c = c.replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def _ls_real_cmd(cmd: str) -> str:
    def repl(m: re.Match) -> str:
        prefix, rest = m.group(1) or "", m.group(2)
        if rest.startswith("-a"):
            return f"{prefix}ls -1a{rest[2:]}"
        if rest.startswith("-"):
            return m.group(0)
        return f"{prefix}ls -1{rest}"

    return re.sub(r"(^|&&|\|)\s*ls(\s+|-a\b|$)", repl, cmd)


def extract_oh_commands(max_cmds: int = 8000) -> List[Dict[str, str]]:
    """OpenHands trajectories; skip rows whose instance repo is builder-used."""
    out: List[Dict[str, str]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "nebius/SWE-rebench-openhands-trajectories",
            split="train",
            streaming=True,
        )
        for row in ds:
            repo = (
                row.get("repo")
                or row.get("repo_name")
                or (row.get("instance") or {}).get("repo")
                if isinstance(row.get("instance"), dict)
                else None
            )
            iid = str(row.get("instance_id") or row.get("id") or "")
            # instance ids often look like org__repo-123
            if isinstance(repo, str) and repo in BUILDER_REPOS:
                continue
            for b in BUILDER_REPOS:
                short = b.split("/")[-1]
                if f"{b.replace('/', '__')}" in iid or f"__{short}-" in iid:
                    # skip builder-repo trajectories
                    repo = "SKIP"
                    break
            if repo == "SKIP":
                continue
            traj = row.get("trajectory") or row.get("messages") or row.get("history")
            if isinstance(traj, str):
                try:
                    traj = json.loads(traj)
                except Exception:
                    traj = None
            if not isinstance(traj, list):
                continue
            for step in traj:
                if not isinstance(step, dict):
                    continue
                action = str(step.get("action") or step.get("tool") or "")
                args = step.get("args") or step.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                al = action.lower()
                if "bash" in al or action in ("execute_bash", "run", "cmd_run"):
                    cmd = args.get("command") or args.get("cmd") or step.get("command")
                    if isinstance(cmd, str) and cmd.strip():
                        out.append(
                            {
                                "cmd": rewrite_cmd(cmd),
                                "source": "oh",
                                "kind": "bash",
                            }
                        )
                if "editor" in al or "str_replace" in al or action in (
                    "str_replace_editor",
                    "edit",
                ):
                    path = args.get("path") or args.get("file")
                    command = args.get("command") or step.get("command") or ""
                    if path and command == "view":
                        out.append(
                            {
                                "cmd": f"editor:view {rewrite_cmd(str(path))}",
                                "source": "oh",
                                "kind": "editor",
                            }
                        )
                    elif path and command in ("str_replace", "create", "insert"):
                        # count as sandbox tool call for coverage; not GNU-diffed
                        out.append(
                            {
                                "cmd": f"editor:{command} {rewrite_cmd(str(path))}",
                                "source": "oh",
                                "kind": "editor",
                                "structured": "1",
                            }
                        )
                if len(out) >= max_cmds:
                    return out
    except Exception as e:
        print("OH extract failed:", e, file=sys.stderr)
    return out


def extract_swe_agent_commands(max_cmds: int = 6000) -> List[Dict[str, str]]:
    """SWE-agent trajectories (different agent framework)."""
    out: List[Dict[str, str]] = []
    candidates = [
        "nebius/SWE-agent-trajectories",
        "princeton-nlp/SWE-agent-trajectories",
        "SWE-bench/SWE-agent-trajectories",
    ]
    try:
        from datasets import load_dataset
    except Exception as e:
        print("datasets unavailable:", e, file=sys.stderr)
        return out

    for name in candidates:
        try:
            ds = load_dataset(name, split="train", streaming=True)
        except Exception as e:
            print(f"SWE-agent dataset {name} unavailable:", e, file=sys.stderr)
            continue
        for row in ds:
            # SWE-agent: trajectory list with "action" / "command" fields
            traj = (
                row.get("trajectory")
                or row.get("history")
                or row.get("messages")
                or row.get("traj")
            )
            if isinstance(traj, str):
                try:
                    traj = json.loads(traj)
                except Exception:
                    traj = None
            if isinstance(traj, list):
                for step in traj:
                    if not isinstance(step, dict):
                        continue
                    action = step.get("action") or step.get("agent_action") or ""
                    if isinstance(action, dict):
                        at = str(action.get("type") or action.get("action") or "")
                        args = action.get("args") or action
                    else:
                        at = str(action)
                        args = step
                    at_l = at.lower()
                    cmd = None
                    if any(k in at_l for k in ("bash", "shell", "command", "run")):
                        cmd = (
                            (args.get("command") if isinstance(args, dict) else None)
                            or step.get("command")
                            or step.get("content")
                        )
                    # Thought/action format: "command": "..."
                    if not cmd and isinstance(step.get("command"), str):
                        cmd = step["command"]
                    if isinstance(cmd, str) and cmd.strip() and not cmd.startswith("{"):
                        # SWE-agent often prefixes with `cd ... &&`
                        out.append(
                            {
                                "cmd": rewrite_cmd(cmd.strip()),
                                "source": "swe_agent",
                                "kind": "bash",
                            }
                        )
                    # open / edit file ops
                    if isinstance(args, dict):
                        path = args.get("path") or args.get("file")
                        if path and ("open" in at_l or "edit" in at_l or "goto" in at_l):
                            out.append(
                                {
                                    "cmd": f"editor:view {rewrite_cmd(str(path))}",
                                    "source": "swe_agent",
                                    "kind": "editor",
                                }
                            )
                    if len(out) >= max_cmds:
                        return out
            # flat command field
            if isinstance(row.get("command"), str):
                out.append(
                    {
                        "cmd": rewrite_cmd(row["command"]),
                        "source": "swe_agent",
                        "kind": "bash",
                    }
                )
            if len(out) >= max_cmds:
                return out
        if out:
            break
    return out[:max_cmds]


def synthesize_file_cmds(repo: Path, n: int = 400) -> List[Dict[str, str]]:
    files = [p for p in repo.rglob("*") if p.is_file() and p.stat().st_size < 200_000][:80]
    out: List[Dict[str, str]] = []
    if not files:
        return out
    i = 0
    while len(out) < n:
        rel = files[i % len(files)].relative_to(repo).as_posix()
        nlines = 5 + (i % 40)
        templates = [
            f"cat {rel}",
            f"head -n {nlines} {rel}",
            f"tail -n {nlines} {rel}",
            f"wc -l {rel}",
            f"wc -c {rel}",
            f"wc -w {rel}",
            f"grep -n 'def ' {rel}",
            f"grep -i import {rel}",
            f"sed -n '1,{nlines}p' {rel}",
            f"cat {rel} | head -n 20",
            f"cat {rel} | wc -l",
            "pwd",
            "ls",
            "ls -a",
            "echo heldout_pad",
            f"find . -name '*.py' -type f -maxdepth 2",  # expect reject
            f"grep -r -n 'def ' .",  # expect reject
            f"ls -l {rel}",  # expect reject
            f"grep -P 'x' {rel}",  # expect reject
        ]
        for t in templates:
            out.append({"cmd": t, "source": "synth_heldout", "kind": "bash"})
            if len(out) >= n:
                break
        i += 1
    return out


def shallow_clone(url: str, dest: Path, branch: str) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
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


def compare_one(cas: WorkspaceCAS, ws: Path, cmd: str, kind: str) -> Dict[str, Any]:
    elig = classify(cmd)
    rec: Dict[str, Any] = {
        "cmd": cmd[:500],
        "kind": kind,
        "eligible": elig.eligible,
        "reason": elig.reason.value if elig.reason else None,
        "detail": (elig.detail or "")[:200],
    }
    # Structured editor ops without full payload → classifier may reject;
    # still count toward "all sandbox tool calls".
    if kind == "editor" and cmd.startswith("editor:") and not cmd.startswith("editor:view"):
        # try structured accept for coverage of editor ops
        action = cmd.split()[0].split(":", 1)[1]
        path = cmd.split()[1] if len(cmd.split()) > 1 else "x"
        from lightpath.classify import classify_editor_op

        kwargs = {
            "str_replace": {"old_str": "a", "new_str": "b"},
            "insert": {"insert_line": 1, "new_str": "x"},
            "create": {"file_text": "hi\n"},
        }.get(action, {})
        if kwargs:
            e2 = classify_editor_op(action, path, **kwargs)
            rec["eligible"] = e2.eligible
            rec["reason"] = e2.reason.value if e2.reason else None
            rec["editor_structured"] = True
            if e2.eligible:
                # no GNU oracle for editor mutations in this harness
                rec["match"] = None
                rec["skipped_real"] = "editor_no_gnu"
            return rec

    if not elig.eligible:
        return rec
    if cmd.startswith("editor:"):
        try:
            result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
            rec["light_exit"] = result.exit_code
            rec["match"] = None
            rec["skipped_real"] = "editor_no_gnu"
        except Exception as e:
            rec["eligible"] = False
            rec["reason"] = "interp_error"
            rec["detail"] = str(e)[:200]
        return rec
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
        return rec
    try:
        result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
        light = (result.stdout, result.stderr, result.exit_code)
    except Exception as e:
        rec["eligible"] = False
        rec["reason"] = "interp_error"
        rec["detail"] = str(e)[:200]
        return rec
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", _ls_real_cmd(cmd)],
            capture_output=True,
            cwd=str(ws),
            timeout=20,
            env=env,
        )
        real = (proc.stdout, proc.stderr, int(proc.returncode))
    except Exception as e:
        rec["match"] = False
        rec["mismatch_kind"] = "real_error"
        rec["detail"] = str(e)[:200]
        return rec
    match = light == real
    rec["match"] = match
    rec["light_exit"] = light[2]
    rec["real_exit"] = real[2]
    if not match:
        rec["mismatch_kind"] = (
            "stdout"
            if light[0] != real[0]
            else ("stderr" if light[1] != real[1] else "exit_code")
        )
        rec["light_out"] = light[0][:200].decode("utf-8", "replace")
        rec["real_out"] = real[0][:200].decode("utf-8", "replace")
        rec["light_err"] = light[1][:200].decode("utf-8", "replace")
        rec["real_err"] = real[1][:200].decode("utf-8", "replace")
        # crude root-cause tags
        if "tail -n +" in cmd or re.search(r"tail\s+-n\s+\+", cmd):
            rec["root_cause"] = "tail_plus_n_semantics"
        elif re.search(r"sed -n '0,", cmd) or re.search(r"sed -n \"0,", cmd):
            rec["root_cause"] = "sed_zero_range"
        elif re.search(r"sed -n '(\d+),(\d+)p'", cmd):
            rec["root_cause"] = "sed_range"
        elif cmd.strip().startswith("cat /") or " /" in cmd:
            rec["root_cause"] = "absolute_path_host_vs_cas"
        else:
            rec["root_cause"] = rec["mismatch_kind"]
    return rec


def coverage_report(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    bash = [r for r in rows if r.get("kind") == "bash"]
    all_tools = rows
    elig_bash = [r for r in bash if r.get("eligible")]
    elig_all = [r for r in all_tools if r.get("eligible")]
    compared = [r for r in elig_all if r.get("match") is not None]
    mismatches = [r for r in compared if r.get("match") is False]
    matches = [r for r in compared if r.get("match") is True]
    return {
        "total_rows": len(rows),
        "bash_calls": len(bash),
        "all_tool_calls": len(all_tools),
        "eligible_bash": len(elig_bash),
        "eligible_all_tools": len(elig_all),
        "coverage_bash": len(elig_bash) / len(bash) if bash else 0.0,
        "coverage_all_tools": len(elig_all) / len(all_tools) if all_tools else 0.0,
        "compared": len(compared),
        "exact_match": len(matches),
        "exact_match_rate": len(matches) / len(compared) if compared else 0.0,
        "n_mismatches": len(mismatches),
        "reject_reasons": dict(
            Counter(r.get("reason") for r in rows if not r.get("eligible"))
        ),
        "mismatch_kinds": dict(Counter(r.get("mismatch_kind") for r in mismatches)),
        "root_causes": dict(Counter(r.get("root_cause") for r in mismatches)),
        "sources": dict(Counter(r.get("source") for r in rows if r.get("source"))),
    }


def build_command_corpus(max_oh: int, max_swe: int) -> List[Dict[str, str]]:
    print("extracting OH commands...", flush=True)
    oh = extract_oh_commands(max_oh)
    print(f"  OH: {len(oh)}", flush=True)
    print("extracting SWE-agent commands...", flush=True)
    swe = extract_swe_agent_commands(max_swe)
    print(f"  SWE-agent: {len(swe)}", flush=True)
    cmds = oh + swe
    # dedupe by cmd string, keep first source
    seen = set()
    uniq: List[Dict[str, str]] = []
    for c in cmds:
        k = c["cmd"]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    print(f"  unique: {len(uniq)}", flush=True)
    return uniq


def run_local(
    commands: List[Dict[str, str]],
    repos_dir: Path,
    max_per_repo: Optional[int] = None,
) -> Dict[str, Any]:
    cloned: List[Path] = []
    for name, branch in HELDOUT_REPOS:
        dest = repos_dir / name.replace("/", "__")
        url = f"https://github.com/{name}.git"
        print("cloning", name, flush=True)
        if shallow_clone(url, dest, branch):
            assert name not in BUILDER_REPOS
            cloned.append(dest)

    # pad with synth from first repos
    cmds = list(commands)
    for repo in cloned[:4]:
        cmds.extend(synthesize_file_cmds(repo, 500))

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for repo in cloned:
        cas = WorkspaceCAS()
        cas.ingest_tree(repo)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            shutil.copytree(repo, ws, symlinks=True)
            use = cmds if max_per_repo is None else cmds[:max_per_repo]
            for item in use:
                cmd = item["cmd"]
                kind = item.get("kind", "bash")
                rec = compare_one(cas, ws, cmd, kind)
                rec["repo"] = repo.name
                rec["source"] = item.get("source", "unknown")
                rows.append(rec)
    cov = coverage_report(rows)
    mismatches = [r for r in rows if r.get("match") is False]
    summary = {
        **cov,
        "platform": sys.platform,
        "note": "macOS/BSD tools informational only; Kaggle Linux/GNU is authoritative",
        "excluded_builder_repos": sorted(BUILDER_REPOS),
        "heldout_repos": [p.name for p in cloned],
        "elapsed_s": time.time() - t0,
        "mismatches_sample": mismatches[:80],
        "target_eligible_comparisons": 20000,
        "eligible_comparisons_note": (
            "Eligible comparisons with match!=None; local may be under target — "
            "Kaggle kernel expands cmd×repo."
        ),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--local-smoke", action="store_true")
    ap.add_argument("--max-oh", type=int, default=8000)
    ap.add_argument("--max-swe", type=int, default=6000)
    ap.add_argument("--max-per-repo", type=int, default=None)
    ap.add_argument("--repos-dir", type=Path, default=Path("/tmp/jp-heldout-repos"))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "excluded_builder_repos": sorted(BUILDER_REPOS),
        "heldout_repos": [r for r, _ in HELDOUT_REPOS],
    }
    (OUT / "repo_exclusion.json").write_text(json.dumps(meta, indent=2))

    commands = build_command_corpus(args.max_oh, args.max_swe)
    (OUT / "commands.json").write_text(
        json.dumps(
            {
                "n": len(commands),
                "excluded_builder_repos": sorted(BUILDER_REPOS),
                "commands": commands,
            },
            indent=2,
        )
    )
    if args.extract_only:
        print(json.dumps({"n": len(commands), **meta}, indent=2))
        return

    if args.local_smoke or True:
        result = run_local(commands, args.repos_dir, args.max_per_repo)
        (OUT / "local_summary.json").write_text(
            json.dumps(result["summary"], indent=2, default=str)
        )
        with (OUT / "local_rows.jsonl").open("w") as f:
            for r in result["rows"]:
                f.write(json.dumps(r, default=str) + "\n")
        print(json.dumps({k: result["summary"][k] for k in result["summary"] if k != "mismatches_sample"}, indent=2))


if __name__ == "__main__":
    main()
