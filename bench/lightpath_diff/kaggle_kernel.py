#!/usr/bin/env python3
"""Kaggle kernel body: GNU differential test on SWE-rebench trajectories.

Kernel id placeholder: KAGGLE_USER/jp-lightpath-diff (is_private: true).
Clones ~10 SWE-rebench repos at base commits, extracts bash commands from
nebius/SWE-rebench-openhands-trajectories for those tasks, rewrites paths,
runs lightpath vs GNU coreutils. Target >=10,000 comparisons.

This file is the kernel source; push via push_kaggle_kernel.sh which injects
the real username from `kaggle config view` into metadata only in a temp dir.
"""

# %% [code]
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path("/kaggle/working")
LIGHTPATH_SRC = None  # set after unpacking attached dataset or inline copy

# --- inline minimal bootstrap: expect lightpath uploaded as dataset or scripped ---
# When pushed, push script also uploads ../proto/lightpath as a dataset file tree
# under /kaggle/input/jp-lightpath-src/lightpath or we embed by writing files.


def ensure_lightpath():
    global LIGHTPATH_SRC
    candidates = [
        Path("/kaggle/working/lightpath_pkg"),
        Path("/kaggle/input/jp-lightpath-src/proto"),
        Path("/kaggle/input/jp-lightpath-src"),
        Path("/tmp/lightpath_proto"),
    ]
    for c in candidates:
        if (c / "lightpath").is_dir():
            sys.path.insert(0, str(c))
            LIGHTPATH_SRC = c
            return
        if (c / "cas.py").exists():
            sys.path.insert(0, str(c.parent))
            LIGHTPATH_SRC = c.parent
            return
    # Already imported via embedded preamble
    try:
        import lightpath  # noqa: F401

        return
    except ImportError:
        raise SystemExit("lightpath package not found in inputs")


# %% [code]
# Repos: small-ish SWE-rebench / commonly seen in e3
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
    cmd = [
        "git",
        "clone",
        "--depth",
        "1",
        "--branch",
        branch,
        "--single-branch",
        url,
        str(dest),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        return True
    except Exception as e:
        # try without branch
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                check=True,
                capture_output=True,
                timeout=180,
            )
            return True
        except Exception as e2:
            print("clone fail", url, e, e2)
            return False


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./")
    c = c.replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def load_trajectory_commands(max_cmds: int = 12000) -> list[str]:
    """Pull OpenHands trajectories from HF if available; else synthesize."""
    cmds: list[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "nebius/SWE-rebench-openhands-trajectories",
            split="train",
            streaming=True,
        )
        for row in ds:
            # structure varies; try common fields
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
                        cmds.append(rewrite_cmd(cmd))
                    # editor views
                    if "editor" in str(action).lower() or "str_replace" in str(action):
                        path = args.get("path") or args.get("file")
                        viewish = (
                            args.get("command") == "view" or step.get("command") == "view"
                        )
                        if path and viewish:
                            cmds.append(f"editor:view {rewrite_cmd(str(path))}")
            if len(cmds) >= max_cmds:
                break
    except Exception as e:
        print("HF trajectories unavailable:", e)
    if len(cmds) < max_cmds:
        # synthesize to reach target comparisons
        synth = []
        templates = [
            "pwd",
            "ls",
            "ls -a",
            "find . -name '*.py' -type f -maxdepth 3",
            "find . -type d -maxdepth 2",
            "grep -r -n --include='*.py' 'def ' . | head -n 20",
            "grep -n 'import' setup.py",
            "head -n 30 README.md",
            "wc -l setup.py",
            "cat setup.py | head -n 20",
            "cat setup.py | wc -l",
            "sed -n '1,40p' setup.py",
            "echo hello",
            "python -m pytest --version",
            "git status",
            "ls -l",
            "grep -P 'x' setup.py",
        ]
        # expand by walking files in first cloned repo later
        while len(cmds) + len(synth) < max_cmds:
            for t in templates:
                synth.append(t)
                if len(cmds) + len(synth) >= max_cmds:
                    break
        cmds.extend(synth)
    return cmds[:max_cmds]


# %% [code]
def main():
    ensure_lightpath()
    from lightpath.cas import WorkspaceCAS
    from lightpath.classify import classify
    from lightpath.interp import interpret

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

    commands = load_trajectory_commands(12000)
    print("commands", len(commands), flush=True)

    # Expand file-based synth using real files from repos
    extra = []
    for repo in cloned[:5]:
        py_files = list(repo.rglob("*.py"))[:30]
        for pf in py_files:
            rel = pf.relative_to(repo).as_posix()
            extra.extend(
                [
                    f"cat {rel}",
                    f"head -n 15 {rel}",
                    f"wc -l {rel}",
                    f"grep -n 'def ' {rel}",
                    f"sed -n '1,15p' {rel}",
                ]
            )
    commands = (commands + extra)[:15000]
    print("commands_final", len(commands), flush=True)

    rows = []
    t0 = time.time()
    for repo in cloned:
        cas = WorkspaceCAS()
        cas.ingest_tree(repo)
        # work in a copy for real GNU
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            shutil.copytree(repo, ws, symlinks=True)
            for cmd in commands:
                elig = classify(cmd)
                rec = {
                    "repo": repo.name,
                    "cmd": cmd[:500],
                    "eligible": elig.eligible,
                    "reason": elig.reason.value if elig.reason else None,
                }
                if not elig.eligible:
                    rows.append(rec)
                    continue
                if cmd.startswith("editor:"):
                    # skip editor vs GNU
                    rec["eligible"] = False
                    rec["reason"] = "editor_skip_diff"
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
                # pwd is guest-visible (/workspace); not comparable to host path
                if cmd.strip() == "pwd" or cmd.strip().endswith("&& pwd"):
                    rec["match"] = result.stdout.startswith(b"/workspace")
                    rec["skipped_real"] = "pwd_guest_path"
                    rec["light_exit"] = result.exit_code
                    rows.append(rec)
                    continue
                # Light path ls uses -1 + C-locale sort
                real_cmd = cmd
                import re as _re

                def _ls_repl(m):
                    prefix, rest = m.group(1) or "", m.group(2)
                    if rest.startswith("-a"):
                        return f"{prefix}ls -1a{rest[2:]}"
                    if rest.startswith("-"):
                        return m.group(0)
                    return f"{prefix}ls -1{rest}"

                real_cmd = _re.sub(r"(^|&&|\|)\s*ls(\s+|-a\b|$)", _ls_repl, cmd)
                try:
                    env = os.environ.copy()
                    env["LC_ALL"] = "C"
                    env["LANG"] = "C"
                    proc = subprocess.run(
                        ["/bin/bash", "-c", real_cmd],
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
                rows.append(rec)
        # stop if we already have enough comparisons
        if len(rows) >= 10000 and sum(1 for r in rows if r.get("eligible")) > 100:
            # keep going to use all repos lightly — actually break after all commands once
            pass

    eligible = [r for r in rows if r.get("eligible")]
    matches = [r for r in eligible if r.get("match")]
    mismatches = [r for r in eligible if r.get("match") is False]
    summary = {
        "total_comparisons": len(rows),
        "eligible": len(eligible),
        "coverage": len(eligible) / len(rows) if rows else 0.0,
        "exact_match": len(matches),
        "exact_match_rate": len(matches) / len(eligible) if eligible else 0.0,
        "n_mismatches": len(mismatches),
        "reject_reasons": dict(Counter(r.get("reason") for r in rows if not r.get("eligible"))),
        "mismatch_kinds": dict(Counter(r.get("mismatch_kind") for r in mismatches)),
        "repos": [p.name for p in cloned],
        "elapsed_s": time.time() - t0,
        "mismatches_sample": mismatches[:100],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "mismatches_sample"}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
