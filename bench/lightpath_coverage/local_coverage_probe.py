#!/usr/bin/env python3
"""Local HF probe of authoritative coverage (same EVAL rule as Kaggle kernel)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))

from lightpath.classify import classify, classify_editor_op  # noqa: E402

MIN_RUNS = int(os.environ.get("MIN_RUNS", "300"))
BOOT_B = 2000
SEED = 0
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def eval_sample(instance_id: str) -> bool:
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    return int(h[-1], 16) % 2 == 1


def rewrite_path(path: str) -> str:
    p = str(path)
    p = re.sub(r"^/workspace/[^\s/]+/", "", p)
    p = p.replace("/workspace/repo/", "").replace("/workspace/", "")
    return p or "."


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./").replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    return c


_FILEISH = {
    "Dockerfile", "Makefile", "LICENSE", "README", "CHANGELOG", "AUTHORS", "NOTICE",
}


def _looks_like_file(path: str) -> bool:
    if not path or path in (".", "/workspace", "/") or path.endswith("/"):
        return False
    base = path.rstrip("/").split("/")[-1]
    return ("." in base) or (base in _FILEISH)


def is_light_bash(cmd: str) -> bool:
    return bool(classify(rewrite_cmd(cmd)).eligible)


def is_light_editor_oh(args: dict) -> bool:
    sub = str(args.get("command") or "")
    path = rewrite_path(str(args.get("path") or args.get("file") or ""))
    if sub == "view":
        if not _looks_like_file(path):
            return False
        return classify_editor_op("view", path).eligible
    if sub == "create":
        return classify_editor_op(
            "create", path or "x.py",
            file_text=str(args.get("file_text") or args.get("content") or ""),
        ).eligible
    if sub in ("str_replace", "edit"):
        return classify_editor_op(
            "str_replace", path or "x.py",
            old_str=str(args.get("old_str") or ""),
            new_str=str(args.get("new_str") or ""),
        ).eligible
    if sub == "insert":
        return classify_editor_op(
            "insert", path or "x.py",
            insert_line=int(args.get("insert_line") or 1),
            new_str=str(args.get("new_str") or ""),
        ).eligible
    return False


def parse_oh_run(row: dict) -> list:
    calls = []
    traj = row.get("trajectory") or row.get("messages") or row.get("history")
    if isinstance(traj, str):
        try:
            traj = json.loads(traj)
        except Exception:
            return calls
    if not isinstance(traj, list):
        return calls
    pending = {}
    for m in traj:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    a = {}
                pending[tc.get("id")] = (fn.get("name") or "", a if isinstance(a, dict) else {})
        elif m.get("role") == "tool" and m.get("tool_call_id") in pending:
            name, a = pending.pop(m["tool_call_id"])
            if name in ("think", "finish", "submit"):
                continue
            if name == "str_replace_editor":
                calls.append({"kind": "editor", "light": is_light_editor_oh(a)})
            elif name == "execute_bash":
                cmd = a.get("command") or ""
                light = False if str(a.get("is_input", "")).lower() == "true" else is_light_bash(cmd)
                calls.append({"kind": "bash", "light": light})
    if calls:
        return calls
    for step in traj:
        if not isinstance(step, dict):
            continue
        action = str(step.get("action") or step.get("tool") or "")
        if action in ("think", "finish"):
            continue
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
            cmd = args.get("command") or args.get("cmd") or step.get("command") or ""
            if isinstance(cmd, str) and cmd.strip():
                calls.append({"kind": "bash", "light": is_light_bash(cmd)})
        if "editor" in al or action == "str_replace_editor":
            calls.append({"kind": "editor", "light": is_light_editor_oh(args)})
    return calls


_ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
_SWE_ED = re.compile(
    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file|"
    r"edit|create|insert|append)\b"
)
_SWE_META = re.compile(r"^\s*(think|submit|exit|finish)\b")


def parse_swe_run(row: dict) -> list:
    calls = []
    traj = row.get("trajectory") or row.get("history") or row.get("messages")
    if isinstance(traj, str):
        try:
            traj = json.loads(traj)
        except Exception:
            return calls
    if not isinstance(traj, list):
        return calls
    last = None
    for m in traj:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = m.get("content") or m.get("text") or ""
        if isinstance(text, list):
            text = " ".join(x.get("text", "") for x in text if isinstance(x, dict))
        text = text if isinstance(text, str) else str(text)
        if role == "ai":
            acts = _ACT.findall(text)
            last = acts[-1].strip() if acts else None
        elif last is not None and role in ("user", "tool", "human"):
            cmd = last
            last = None
            if _SWE_META.match(cmd):
                continue
            if _SWE_ED.match(cmd):
                calls.append({"kind": "editor", "light": False})
            else:
                calls.append({"kind": "bash", "light": is_light_bash(cmd)})
    return calls


def _run_stats(iid: str, calls: list) -> dict:
    n = len(calls)
    n_ed = sum(1 for c in calls if c["kind"] == "editor")
    n_ba = sum(1 for c in calls if c["kind"] == "bash")
    l_ed = sum(1 for c in calls if c["kind"] == "editor" and c["light"])
    l_ba = sum(1 for c in calls if c["kind"] == "bash" and c["light"])
    return {
        "instance_id": iid,
        "n": n,
        "n_editor": n_ed,
        "n_bash": n_ba,
        "light_editor": l_ed,
        "light_bash": l_ba,
        "light_all": l_ed + l_ba,
        "frac_all": (l_ed + l_ba) / n if n else 0.0,
        "frac_editor": l_ed / n_ed if n_ed else None,
        "frac_bash": l_ba / n_ba if n_ba else None,
    }


def stream_framework(name: str, parser, min_runs: int) -> list:
    runs = []
    try:
        from datasets import load_dataset
        ds = load_dataset(name, split="train", streaming=True)
    except Exception as e:
        log("load fail", name, e)
        return runs
    for row in ds:
        iid = str(row.get("instance_id") or row.get("id") or row.get("episode_id") or "")
        if not iid:
            iid = hashlib.sha1(
                json.dumps(row, sort_keys=True, default=str)[:2000].encode()
            ).hexdigest()
        if not eval_sample(iid):
            continue
        calls = parser(row)
        if not calls:
            continue
        runs.append(_run_stats(iid, calls))
        if len(runs) % 100 == 0:
            log(name, "runs", len(runs))
        if len(runs) >= min_runs:
            break
    return runs


def bootstrap_mean(values: list) -> dict:
    if not values:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = random.Random(SEED)
    n = len(values)
    means = []
    for _ in range(BOOT_B):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return {
        "mean": sum(values) / n,
        "ci95": [means[int(0.025 * BOOT_B)], means[int(0.975 * BOOT_B)]],
        "n": n,
    }


def summarize(runs: list, framework: str) -> dict:
    frac_all = [r["frac_all"] for r in runs]
    frac_bash = [r["frac_bash"] for r in runs if r["frac_bash"] is not None]
    frac_editor = [r["frac_editor"] for r in runs if r["frac_editor"] is not None]
    tot = sum(r["n"] for r in runs)
    tot_l = sum(r["light_all"] for r in runs)
    tot_b = sum(r["n_bash"] for r in runs)
    tot_bl = sum(r["light_bash"] for r in runs)
    tot_e = sum(r["n_editor"] for r in runs)
    tot_el = sum(r["light_editor"] for r in runs)
    return {
        "framework": framework,
        "n_runs": len(runs),
        "sandbox_calls": tot,
        "bash_calls": tot_b,
        "editor_calls": tot_e,
        "coverage_all_tools": tot_l / tot if tot else 0.0,
        "coverage_bash": tot_bl / tot_b if tot_b else 0.0,
        "coverage_editor": tot_el / tot_e if tot_e else 0.0,
        "light_all_per_run": bootstrap_mean(frac_all),
        "light_bash_per_run": bootstrap_mean(frac_bash),
        "light_editor_per_run": bootstrap_mean(frac_editor),
    }


def main():
    log("local coverage probe min_runs", MIN_RUNS)
    oh = stream_framework(
        "nebius/SWE-rebench-openhands-trajectories", parse_oh_run, MIN_RUNS
    )
    swe = stream_framework(
        "nebius/SWE-agent-trajectories", parse_swe_run, MIN_RUNS
    )
    oh_sum = summarize(oh, "openhands")
    swe_sum = summarize(swe, "swe-agent")
    pooled = summarize(oh + swe, "pooled")
    out = {
        "source": "local_probe",
        "eval_rule": "sha1(instance_id) odd",
        "min_runs": MIN_RUNS,
        "openhands": oh_sum,
        "swe_agent": swe_sum,
        "pooled": pooled,
        "coverage_all_tools": pooled["coverage_all_tools"],
        "coverage_bash": pooled["coverage_bash"],
        "coverage_editor": pooled["coverage_editor"],
        "all_tool_calls": pooled["sandbox_calls"],
        "bash_calls": pooled["bash_calls"],
        "editor_calls": pooled["editor_calls"],
        "eligible_all_tools": int(round(pooled["coverage_all_tools"] * pooled["sandbox_calls"]))
        if pooled["sandbox_calls"]
        else 0,
    }
    dest = ROOT / "results" / "lightpath_coverage_r3" / "local_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "oh_runs": oh_sum["n_runs"],
        "swe_runs": swe_sum["n_runs"],
        "coverage_all": pooled["coverage_all_tools"],
        "coverage_bash": pooled["coverage_bash"],
        "coverage_editor": pooled["coverage_editor"],
        "oh_ci": oh_sum["light_all_per_run"],
        "swe_ci": swe_sum["light_all_per_run"],
        "pooled_ci": pooled["light_all_per_run"],
        "out": str(dest),
    }, indent=2))


if __name__ == "__main__":
    main()
