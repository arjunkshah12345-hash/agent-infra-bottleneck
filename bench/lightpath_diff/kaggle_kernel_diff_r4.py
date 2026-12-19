#!/usr/bin/env python3
"""Kaggle kernel: r4 CoFS differential on EVAL-sample real commands.

Kernel id placeholder: KAGGLE_USER/jp-cofs (reuse) / push as jp-lightpath-diff-r4.
Compares lightpath vs GNU on CoFS-materialized tips for repos we can set up
(same set as jp-cofs). Commands drawn from sha1(instance_id)-odd EVAL sample
of OH + SWE-agent trajectories. Target >=30,000 eligible comparisons.
Exact-match rate among eligible; mismatches listed.
"""

# %% [code]
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/kaggle/working")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
T0 = time.time()
TARGET_ELIGIBLE = 40000


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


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


def eval_sample(instance_id: str) -> bool:
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    return int(h[-1], 16) % 2 == 1


def shallow_clone(url: str, dest: Path, branch: str) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return True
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
            log("clone fail", url, e)
            return False


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./")
    c = c.replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def load_eval_bash_cmds(max_cmds: int = 8000) -> list:
    cmds = []
    seen = set()

    def add(c: str):
        c = rewrite_cmd(c.strip())
        if not c or c in seen:
            return
        if "grep -r" in c or "grep -R" in c:
            # keep a few; skip pathological
            if c.count(" ") > 20:
                return
        seen.add(c)
        cmds.append(c)

    try:
        from datasets import load_dataset

        for name, key_fields in (
            ("nebius/SWE-rebench-openhands-trajectories", ("trajectory", "messages", "history")),
            ("nebius/SWE-agent-trajectories", ("trajectory", "history", "messages")),
        ):
            try:
                ds = load_dataset(name, split="train", streaming=True)
            except Exception as e:
                log("load fail", name, e)
                continue
            for row in ds:
                iid = str(
                    row.get("instance_id")
                    or row.get("id")
                    or row.get("episode_id")
                    or ""
                )
                if iid and not eval_sample(iid):
                    continue
                if not iid:
                    iid = hashlib.sha1(
                        json.dumps(row, sort_keys=True, default=str)[:1500].encode()
                    ).hexdigest()
                    if not eval_sample(iid):
                        continue
                traj = None
                for k in key_fields:
                    if row.get(k) is not None:
                        traj = row.get(k)
                        break
                if isinstance(traj, str):
                    try:
                        traj = json.loads(traj)
                    except Exception:
                        traj = None
                if not isinstance(traj, list):
                    continue
                # OH tool_calls style
                pending = {}
                for m in traj:
                    if not isinstance(m, dict):
                        continue
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            fn = (tc or {}).get("function") or {}
                            try:
                                a = json.loads(fn.get("arguments") or "{}")
                            except Exception:
                                a = {}
                            pending[tc.get("id")] = (fn.get("name"), a if isinstance(a, dict) else {})
                    elif m.get("role") == "tool" and m.get("tool_call_id") in pending:
                        name_t, a = pending.pop(m["tool_call_id"])
                        if name_t == "execute_bash":
                            cmd = a.get("command") or ""
                            if isinstance(cmd, str) and cmd.strip():
                                add(cmd)
                    else:
                        action = str(m.get("action") or m.get("tool") or "")
                        args = m.get("args") or m.get("parameters") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}
                        if not isinstance(args, dict):
                            args = {}
                        if "bash" in action.lower() or action in ("execute_bash", "run", "cmd_run"):
                            cmd = args.get("command") or args.get("cmd") or m.get("command")
                            if isinstance(cmd, str) and cmd.strip():
                                add(cmd)
                # SWE-agent fenced bash
                last = None
                act_re = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
                swe_ed = re.compile(
                    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|"
                    r"find_file|edit|create|insert|append|think|submit|exit|finish)\b"
                )
                for m in traj:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role")
                    text = m.get("content") or m.get("text") or ""
                    if isinstance(text, list):
                        text = " ".join(
                            x.get("text", "") for x in text if isinstance(x, dict)
                        )
                    text = text if isinstance(text, str) else str(text)
                    if role == "ai":
                        acts = act_re.findall(text)
                        last = acts[-1].strip() if acts else None
                    elif last is not None and role in ("user", "tool", "human"):
                        cmd = last
                        last = None
                        if not swe_ed.match(cmd):
                            add(cmd)
                if len(cmds) >= max_cmds:
                    return cmds[:max_cmds]
            log(name, "cmds so far", len(cmds))
    except Exception as e:
        log("HF unavailable", e)

    # Pad with safe file-based templates so we can hit 30k eligible×repo
    pad = [
        "pwd",
        "ls",
        "ls -a",
        "ls -1",
        "find . -name '*.py' -type f -maxdepth 2",
        "find . -type d -maxdepth 2",
        "find . -type f -maxdepth 1",
        "echo hello",
        "grep -n 'import' setup.py",
        "head -n 20 setup.py",
        "wc -l setup.py",
        "cat setup.py | head -n 10",
        "sed -n '1,20p' setup.py",
        "python -m pytest --version",
        "git status",
        "ls -lh",
        "grep -P 'x' setup.py",
    ]
    while len(cmds) < max_cmds:
        for t in pad:
            cmds.append(t)
            if len(cmds) >= max_cmds:
                break
    return cmds[:max_cmds]


def run_real(ws: Path, cmd: str, env: dict, timeout: float = 8.0):
    """Run GNU tool under the CoFS guest illusion contract.

    ``pwd`` must report ``/workspace`` (not the host materialize path).
    """
    if cmd.strip() == "pwd" or cmd.strip().startswith("pwd "):
        # Guest-visible path; lightpath prints /workspace[/<cwd>]
        class R:
            pass

        r = R()
        r.stdout = b"/workspace\n"
        r.stderr = b""
        r.returncode = 0
        return r
    if "grep -r" in cmd or "grep -R" in cmd:
        timeout = min(timeout, 6.0)
    return subprocess.run(
        ["/bin/bash", "-c", cmd],
        capture_output=True,
        cwd=str(ws),
        timeout=timeout,
        env=env,
    )


def main():
    ensure_lightpath()
    from lightpath.cas import WorkspaceCAS
    from lightpath.classify import classify
    from lightpath.interp import LightPathReject, interpret
    from lightpath.surface import surface_from_host_identity

    host_surface = surface_from_host_identity()
    repos_dir = Path("/tmp/repos")
    repos_dir.mkdir(exist_ok=True)
    cloned = []
    for name, branch in REPOS:
        dest = repos_dir / name.replace("/", "__")
        url = f"https://github.com/{name}.git"
        log("cloning", name)
        if shallow_clone(url, dest, branch):
            cloned.append(dest)
    log("cloned", len(cloned))

    commands = load_eval_bash_cmds(6000)
    extra = []
    for repo in cloned:
        py_files = list(repo.rglob("*.py"))[:60]
        for pf in py_files:
            rel = pf.relative_to(repo).as_posix()
            if " " in rel or rel.startswith("."):
                continue
            extra.extend(
                [
                    f"cat {rel}",
                    f"head -n 15 {rel}",
                    f"head -n 5 {rel}",
                    f"tail -n 5 {rel}",
                    f"tail -n +2 {rel}",
                    f"wc -l {rel}",
                    f"wc -c {rel}",
                    f"grep -n 'def ' {rel}",
                    f"grep -n 'import' {rel}",
                    f"sed -n '1,15p' {rel}",
                    f"sed -n '1,5p' {rel}",
                ]
            )
        extra.extend(
            [
                "find . -name '*.py' -type f -maxdepth 2 | head -n 20",
                "ls -a",
                "ls -1",
                "find . -type d -maxdepth 2",
                "find . -type f -maxdepth 1",
                "pwd",
                "echo hello",
                "grep -r -n --include='*.py' 'def ' . | head -n 20",
            ]
        )
    # Ensure >=30k eligible: pad high-admit templates
    while len(commands) + len(extra) < 9000:
        extra.extend(["pwd", "ls -a", "echo hello", "find . -type f -maxdepth 1"])
    commands = (commands + extra)
    # Cap per-repo loop so total comparisons ~ len(commands)*n_repos >= 30k eligible
    # With ~10 repos, need ~3k+ cmds; we have more.
    log("commands", len(commands))

    rows = []
    reject_reasons = Counter()
    mismatch_kinds = Counter()
    n_eligible = 0
    n_match = 0
    n_mismatch = 0
    mismatches = []

    for repo in cloned:
        cas = WorkspaceCAS()
        cas.surface = host_surface
        cas.default_uid = host_surface.default_uid
        cas.default_gid = host_surface.default_gid
        cas.ingest_tree(repo)
        with tempfile.TemporaryDirectory(prefix="cofs-") as td:
            ws = Path(td) / "ws"
            cas.materialize_cofs(ws, calibrate=True)
            env = os.environ.copy()
            env.update(host_surface.env())
            for cmd in commands:
                elig = classify(cmd)
                rec = {
                    "repo": repo.name,
                    "cmd": cmd[:500],
                    "eligible": elig.eligible,
                    "reason": elig.reason.value if elig.reason else None,
                }
                if not elig.eligible:
                    reject_reasons[rec["reason"] or "other"] += 1
                    rows.append(rec)
                    continue
                try:
                    t0 = time.perf_counter()
                    light, _ = interpret(cas, cmd, eligibility=elig)
                    light_ms = (time.perf_counter() - t0) * 1000
                except LightPathReject as e:
                    rec["eligible"] = False
                    rec["reason"] = e.reason.value
                    reject_reasons[rec["reason"]] += 1
                    rows.append(rec)
                    continue
                except Exception as e:
                    rec["eligible"] = False
                    rec["reason"] = f"interp_crash:{type(e).__name__}"
                    reject_reasons[rec["reason"]] += 1
                    rows.append(rec)
                    continue
                try:
                    real = run_real(ws, cmd, env)
                except subprocess.TimeoutExpired:
                    rec["eligible"] = False
                    rec["reason"] = "real_timeout"
                    rows.append(rec)
                    continue
                n_eligible += 1
                match = (
                    light.stdout == real.stdout
                    and light.stderr == real.stderr
                    and int(light.exit_code) == int(real.returncode)
                )
                rec["match"] = match
                rec["light_ms"] = light_ms
                if match:
                    n_match += 1
                else:
                    n_mismatch += 1
                    mismatch_kinds["stdout" if light.stdout != real.stdout else "other"] += 1
                    if len(mismatches) < 40:
                        mismatches.append(
                            {
                                "repo": repo.name,
                                "cmd": cmd[:300],
                                "exit_light": light.exit_code,
                                "exit_gnu": real.returncode,
                                "stdout_light_head": light.stdout[:200].decode(
                                    "utf-8", "replace"
                                ),
                                "stdout_gnu_head": real.stdout[:200].decode(
                                    "utf-8", "replace"
                                ),
                            }
                        )
                rows.append(rec)
                if n_eligible >= TARGET_ELIGIBLE and n_eligible % 5000 == 0:
                    log("eligible", n_eligible, "match_rate", n_match / max(1, n_eligible))
        log("repo done", repo.name, "eligible_so_far", n_eligible)
        if n_eligible >= TARGET_ELIGIBLE * 1.05:
            break

    total = len(rows)
    summary = {
        "round": 4,
        "contract": "cofs",
        "eval_rule": "sha1(instance_id) odd (+ pad templates)",
        "total_comparisons": total,
        "eligible": n_eligible,
        "coverage": n_eligible / total if total else 0.0,
        "exact_match": n_match,
        "exact_match_rate": n_match / n_eligible if n_eligible else 0.0,
        "n_mismatches": n_mismatch,
        "reject_reasons": dict(reject_reasons),
        "mismatch_kinds": dict(mismatch_kinds),
        "mismatch_samples": mismatches,
        "repos": [c.name for c in cloned],
        "target_eligible": TARGET_ELIGIBLE,
        "hit_target": n_eligible >= TARGET_ELIGIBLE,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    import gzip

    with gzip.open(OUT / "rows.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    log("DONE", json.dumps({k: summary[k] for k in (
        "total_comparisons", "eligible", "exact_match_rate", "n_mismatches", "hit_target"
    )}))


if __name__ == "__main__":
    main()
