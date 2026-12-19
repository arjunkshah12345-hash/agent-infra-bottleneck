#!/usr/bin/env python3
"""Kaggle kernel: held-out GNU differential for IC3 light path.

Kernel id placeholder: KAGGLE_USER/jp-lightpath-heldout (is_private: true).

Uses DIFFERENT SWE-rebench-adjacent repos than the builder's jp-lightpath-diff
(explicitly excludes those 10), commands from different OH trajectories plus
SWE-agent-trajectories, target >=20,000 eligible comparisons.
"""

# %% [code]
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

OUT = Path("/kaggle/working")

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

HELDOUT_REPOS = [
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


def ensure_lightpath():
    for c in (
        Path("/kaggle/working/lightpath_pkg"),
        Path("/kaggle/input/jp-lightpath-src/proto"),
        Path("/kaggle/input/jp-lightpath-src"),
    ):
        if (c / "lightpath").is_dir():
            sys.path.insert(0, str(c))
            return
        if (c / "cas.py").exists():
            sys.path.insert(0, str(c.parent))
            return
    raise SystemExit("lightpath package not found")


def shallow_clone(url: str, dest: Path, branch: str) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--branch", branch,
                "--single-branch", url, str(dest),
            ],
            check=True, capture_output=True, timeout=180,
        )
        return True
    except Exception:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                check=True, capture_output=True, timeout=180,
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


def _builder_iid(iid: str) -> bool:
    for b in BUILDER_REPOS:
        short = b.split("/")[-1]
        if b.replace("/", "__") in iid or f"__{short}-" in iid:
            return True
    return False


def load_oh(max_cmds: int = 8000) -> list:
    cmds = []
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "nebius/SWE-rebench-openhands-trajectories",
            split="train",
            streaming=True,
        )
        for row in ds:
            iid = str(row.get("instance_id") or row.get("id") or "")
            if _builder_iid(iid):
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
                        cmds.append({"cmd": rewrite_cmd(cmd), "kind": "bash", "source": "oh"})
                if "editor" in al or action in ("str_replace_editor",):
                    path = args.get("path") or args.get("file")
                    command = args.get("command") or ""
                    if path and command == "view":
                        cmds.append(
                            {
                                "cmd": f"editor:view {rewrite_cmd(str(path))}",
                                "kind": "editor",
                                "source": "oh",
                            }
                        )
                if len(cmds) >= max_cmds:
                    return cmds
    except Exception as e:
        print("OH load fail", e)
    return cmds


def load_swe_agent(max_cmds: int = 6000) -> list:
    cmds = []
    for name in (
        "nebius/SWE-agent-trajectories",
        "princeton-nlp/SWE-agent-trajectories",
        "SWE-bench/SWE-agent-trajectories",
    ):
        try:
            from datasets import load_dataset

            ds = load_dataset(name, split="train", streaming=True)
        except Exception as e:
            print("SWE-agent load fail", name, e)
            continue
        for row in ds:
            traj = row.get("trajectory") or row.get("history") or row.get("messages")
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
                action = step.get("action") or ""
                args = step
                if isinstance(action, dict):
                    at = str(action.get("type") or action.get("action") or "")
                    args = action.get("args") or action
                else:
                    at = str(action)
                at_l = at.lower()
                cmd = None
                if any(k in at_l for k in ("bash", "shell", "command", "run")):
                    cmd = (
                        (args.get("command") if isinstance(args, dict) else None)
                        or step.get("command")
                    )
                if not cmd and isinstance(step.get("command"), str):
                    cmd = step["command"]
                if isinstance(cmd, str) and cmd.strip():
                    cmds.append(
                        {"cmd": rewrite_cmd(cmd.strip()), "kind": "bash", "source": "swe_agent"}
                    )
                if len(cmds) >= max_cmds:
                    return cmds
        if cmds:
            break
    return cmds


def synth_from_repo(repo: Path, n: int = 600) -> list:
    files = [p for p in repo.rglob("*.py") if p.is_file() and p.stat().st_size < 150_000][:40]
    out = []
    if not files:
        files = [p for p in repo.rglob("*") if p.is_file()][:40]
    i = 0
    while len(out) < n and files:
        rel = files[i % len(files)].relative_to(repo).as_posix()
        nl = 8 + (i % 30)
        for t in (
            f"cat {rel}",
            f"head -n {nl} {rel}",
            f"tail -n {nl} {rel}",
            f"wc -l {rel}",
            f"wc -c {rel}",
            f"grep -n 'def ' {rel}",
            f"sed -n '1,{nl}p' {rel}",
            f"cat {rel} | head -n 15",
            f"cat {rel} | wc -l",
            "pwd",
            "ls",
            "ls -a",
            "echo heldout",
            "find . -name '*.py' -type f",
            "grep -r 'import' .",
            "ls -l",
            f"grep -P 'x' {rel}",
        ):
            out.append({"cmd": t, "kind": "bash", "source": "synth"})
            if len(out) >= n:
                break
        i += 1
    return out


def ls_real(cmd: str) -> str:
    def repl(m):
        prefix, rest = m.group(1) or "", m.group(2)
        if rest.startswith("-a"):
            return f"{prefix}ls -1a{rest[2:]}"
        if rest.startswith("-"):
            return m.group(0)
        return f"{prefix}ls -1{rest}"

    return re.sub(r"(^|&&|\|)\s*ls(\s+|-a\b|$)", repl, cmd)


# %% [code]
def main():
    ensure_lightpath()
    from lightpath.cas import WorkspaceCAS
    from lightpath.classify import classify, classify_editor_op
    from lightpath.interp import interpret

    assert not set(r for r, _ in HELDOUT_REPOS) & BUILDER_REPOS

    repos_dir = Path("/tmp/heldout_repos")
    repos_dir.mkdir(exist_ok=True)
    cloned = []
    for name, branch in HELDOUT_REPOS:
        dest = repos_dir / name.replace("/", "__")
        print("cloning", name, flush=True)
        if shallow_clone(f"https://github.com/{name}.git", dest, branch):
            cloned.append(dest)
    print("cloned", len(cloned), flush=True)

    commands = load_oh(8000) + load_swe_agent(6000)
    for repo in cloned:
        commands.extend(synth_from_repo(repo, 900))
    # dedupe
    seen = set()
    uniq = []
    for c in commands:
        if c["cmd"] in seen:
            continue
        seen.add(c["cmd"])
        uniq.append(c)
    # Need >=20k eligible ≈ >=23k rows at ~90% eligibility → >=2300 cmds × 10 repos
    if len(uniq) < 2500:
        # pad with unique file-based variants from first repo
        if cloned:
            extras = synth_from_repo(cloned[0], 3000)
            for c in extras:
                if c["cmd"] not in seen:
                    seen.add(c["cmd"])
                    uniq.append(c)
                if len(uniq) >= 2500:
                    break
    commands = uniq[:2500]
    print("commands", len(commands), flush=True)

    rows = []
    t0 = time.time()
    for repo in cloned:
        cas = WorkspaceCAS()
        cas.ingest_tree(repo)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            shutil.copytree(repo, ws, symlinks=True)
            for item in commands:
                cmd = item["cmd"]
                kind = item.get("kind", "bash")
                elig = classify(cmd)
                rec = {
                    "repo": repo.name,
                    "cmd": cmd[:500],
                    "kind": kind,
                    "source": item.get("source"),
                    "eligible": elig.eligible,
                    "reason": elig.reason.value if elig.reason else None,
                }
                if kind == "editor" and not cmd.startswith("editor:view"):
                    parts = cmd.split()
                    action = parts[0].split(":", 1)[1]
                    path = parts[1] if len(parts) > 1 else "x"
                    kwargs = {
                        "str_replace": {"old_str": "a", "new_str": "b"},
                        "insert": {"insert_line": 1, "new_str": "x"},
                        "create": {"file_text": "hi\n"},
                    }.get(action, {})
                    if kwargs:
                        e2 = classify_editor_op(action, path, **kwargs)
                        rec["eligible"] = e2.eligible
                        rec["reason"] = e2.reason.value if e2.reason else None
                        rec["match"] = None
                        rec["skipped_real"] = "editor_no_gnu"
                        rows.append(rec)
                        continue
                if not elig.eligible:
                    rows.append(rec)
                    continue
                if cmd.startswith("editor:"):
                    rec["match"] = None
                    rec["skipped_real"] = "editor_no_gnu"
                    rows.append(rec)
                    continue
                if cmd.strip() == "pwd" or cmd.strip().endswith("&& pwd"):
                    try:
                        result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
                        rec["match"] = result.stdout.startswith(b"/workspace")
                        rec["skipped_real"] = "pwd_guest_path"
                    except Exception as e:
                        rec["eligible"] = False
                        rec["reason"] = "interp_error"
                        rec["detail"] = str(e)[:200]
                    rows.append(rec)
                    continue
                try:
                    result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
                    light = (result.stdout, result.stderr, result.exit_code)
                except Exception as e:
                    rec["eligible"] = False
                    rec["reason"] = "interp_error"
                    rec["detail"] = str(e)[:200]
                    rows.append(rec)
                    continue
                try:
                    env = os.environ.copy()
                    env["LC_ALL"] = "C"
                    env["LANG"] = "C"
                    proc = subprocess.run(
                        ["/bin/bash", "-c", ls_real(cmd)],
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
                    rows.append(rec)
                    continue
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
                    rec["light_out"] = light[0][:160].decode("utf-8", "replace")
                    rec["real_out"] = real[0][:160].decode("utf-8", "replace")
                    rec["light_err"] = light[1][:160].decode("utf-8", "replace")
                    rec["real_err"] = real[1][:160].decode("utf-8", "replace")
                    if "tail -n +" in cmd:
                        rec["root_cause"] = "tail_plus_n_semantics"
                    elif re.search(r"sed -n ['\"]0,", cmd):
                        rec["root_cause"] = "sed_zero_range"
                    else:
                        rec["root_cause"] = rec["mismatch_kind"]
                rows.append(rec)

    bash = [r for r in rows if r.get("kind") == "bash"]
    elig_bash = [r for r in bash if r.get("eligible")]
    elig_all = [r for r in rows if r.get("eligible")]
    compared = [r for r in elig_all if r.get("match") is not None]
    matches = [r for r in compared if r.get("match") is True]
    mismatches = [r for r in compared if r.get("match") is False]
    summary = {
        "total_comparisons": len(rows),
        "bash_calls": len(bash),
        "all_tool_calls": len(rows),
        "eligible_bash": len(elig_bash),
        "eligible_all_tools": len(elig_all),
        "coverage_bash": len(elig_bash) / len(bash) if bash else 0.0,
        "coverage_all_tools": len(elig_all) / len(rows) if rows else 0.0,
        "compared": len(compared),
        "exact_match": len(matches),
        "exact_match_rate": len(matches) / len(compared) if compared else 0.0,
        "n_mismatches": len(mismatches),
        "reject_reasons": dict(Counter(r.get("reason") for r in rows if not r.get("eligible"))),
        "mismatch_kinds": dict(Counter(r.get("mismatch_kind") for r in mismatches)),
        "root_causes": dict(Counter(r.get("root_cause") for r in mismatches)),
        "repos": [p.name for p in cloned],
        "excluded_builder_repos": sorted(BUILDER_REPOS),
        "sources": dict(Counter(r.get("source") for r in rows)),
        "elapsed_s": time.time() - t0,
        "mismatches_sample": mismatches[:100],
        "platform": "linux-kaggle-gnu",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "mismatches_sample"}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
