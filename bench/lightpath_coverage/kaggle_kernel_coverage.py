#!/usr/bin/env python3
"""Kaggle kernel: authoritative light-path coverage on REAL agent calls.

Kernel id placeholder: KAGGLE_USER/jp-lightpath-coverage (is_private: true).

Streams a deterministic EVAL sample (sha1(instance_id) odd) of:
  - nebius/SWE-rebench-openhands-trajectories
  - nebius/SWE-agent-trajectories
requiring >=5,000 runs each. Reports share of ALL sandbox tool calls
(editor ops + bash; exclude think/finish) that the light path admits,
separately for editor ops and bash, per framework, with 95% bootstrap CIs
over runs.

OpenHands editor ops count as light only when exact view-format fidelity is
achievable (file view with ``     N|line``). Directory views are unproven →
not counted as light.
"""

# %% [code]
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

OUT = Path("/kaggle/working")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
T0 = time.time()
MIN_RUNS = 5000
SEED = 0
BOOT_B = 2000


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


ensure_lightpath()
from lightpath.classify import classify, classify_editor_op  # noqa: E402
from lightpath.cas import WorkspaceCAS  # noqa: E402
from lightpath.interp import LightPathReject, interpret  # noqa: E402


def eval_sample(instance_id: str) -> bool:
    """Deterministic EVAL split: sha1(instance_id) odd → keep."""
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    return int(h[-1], 16) % 2 == 1


def rewrite_path(path: str) -> str:
    p = str(path)
    p = re.sub(r"^/workspace/[^\s/]+/", "", p)
    p = p.replace("/workspace/repo/", "")
    p = p.replace("/workspace/", "")
    return p or "."


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./")
    c = c.replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def is_light_bash(cmd: str) -> bool:
    elig = classify(rewrite_cmd(cmd))
    return bool(elig.eligible)


_FILEISH = {
    "Dockerfile", "Makefile", "LICENSE", "README", "CHANGELOG", "AUTHORS", "NOTICE",
}


def _looks_like_file(path: str) -> bool:
    if not path or path in (".", "/workspace", "/") or path.endswith("/"):
        return False
    base = path.rstrip("/").split("/")[-1]
    if "." in base:
        return True
    return base in _FILEISH


def is_light_editor_oh(action: str, args: dict) -> bool:
    """OH str_replace_editor: file view/edit light; directory view NOT light."""
    sub = str(args.get("command") or action or "")
    path = args.get("path") or args.get("file") or ""
    path = rewrite_path(str(path)) if path else ""
    if sub == "view":
        if not _looks_like_file(path):
            return False  # dir / ambiguous → fail closed (format unproven)
        return classify_editor_op("view", path).eligible
    if sub == "create":
        return classify_editor_op(
            "create",
            path or "x.py",
            file_text=str(args.get("file_text") or args.get("content") or ""),
        ).eligible
    if sub in ("str_replace", "edit"):
        return classify_editor_op(
            "str_replace",
            path or "x.py",
            old_str=str(args.get("old_str") or ""),
            new_str=str(args.get("new_str") or ""),
        ).eligible
    if sub == "insert":
        return classify_editor_op(
            "insert",
            path or "x.py",
            insert_line=int(args.get("insert_line") or 1),
            new_str=str(args.get("new_str") or ""),
        ).eligible
    return False


def parse_oh_run(row: dict) -> list:
    """Return list of {kind: editor|bash, light: bool} sandbox calls."""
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
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    a = {}
                if not isinstance(a, dict):
                    a = {}
                pending[tc.get("id")] = (name, a)
        elif role == "tool" and m.get("tool_call_id") in pending:
            name, a = pending.pop(m["tool_call_id"])
            if name in ("think", "finish", "submit"):
                continue
            if name == "str_replace_editor":
                calls.append(
                    {
                        "kind": "editor",
                        "light": is_light_editor_oh(a.get("command", ""), a),
                        "cmd": f"editor:{a.get('command')}",
                    }
                )
            elif name == "execute_bash":
                cmd = a.get("command") or ""
                if str(a.get("is_input", "")).lower() == "true":
                    calls.append({"kind": "bash", "light": False, "cmd": cmd})
                else:
                    calls.append(
                        {"kind": "bash", "light": is_light_bash(cmd), "cmd": cmd[:200]}
                    )
            # other tools ignored (not sandbox editor/bash)
    # Fallback: action/args style trajectories
    if not calls:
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
            if action in ("think", "finish") or al in ("think", "finish"):
                continue
            if "bash" in al or action in ("execute_bash", "run", "cmd_run"):
                cmd = args.get("command") or args.get("cmd") or step.get("command") or ""
                if isinstance(cmd, str) and cmd.strip():
                    calls.append(
                        {"kind": "bash", "light": is_light_bash(cmd), "cmd": cmd[:200]}
                    )
            if "editor" in al or action == "str_replace_editor":
                calls.append(
                    {
                        "kind": "editor",
                        "light": is_light_editor_oh(args.get("command", "view"), args),
                        "cmd": f"editor:{args.get('command')}",
                    }
                )
    return calls


_ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
_SWE_R = re.compile(
    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file)\b"
)
_SWE_W = re.compile(r"^\s*(edit|create|insert|append)\b")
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
            text = " ".join(
                x.get("text", "") for x in text if isinstance(x, dict)
            )
        text = text if isinstance(text, str) else str(text)
        if role == "ai":
            acts = _ACT.findall(text)
            last = acts[-1].strip() if acts else None
        elif last is not None and role in ("user", "tool", "human"):
            cmd = last
            last = None
            if _SWE_META.match(cmd):
                continue
            if _SWE_R.match(cmd) or _SWE_W.match(cmd):
                # SWE-agent v0.7.0 windowed editor — count light only when
                # classify admits a proven-exact verb (open/goto/scroll/create/
                # search_file/search_dir; find_file and edit-on-.py fail closed).
                from lightpath.swe_editor import classify_swe_editor

                ok, _detail = classify_swe_editor(cmd)
                calls.append({"kind": "editor", "light": bool(ok), "cmd": cmd[:200]})
            else:
                calls.append(
                    {"kind": "bash", "light": is_light_bash(cmd), "cmd": cmd[:200]}
                )
    return calls


def stream_framework(name: str, parser, min_runs: int) -> list:
    """Return list of per-run dicts with call stats. Prefer HF datasets streaming."""
    runs = []
    try:
        from datasets import load_dataset

        ds = load_dataset(name, split="train", streaming=True)
    except Exception as e:
        log("datasets load fail", name, e)
        # parquet fallback via huggingface_hub
        try:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq

            path = hf_hub_download(name, "trajectories.parquet", repo_type="dataset")
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    iid = str(
                        row.get("instance_id")
                        or row.get("id")
                        or row.get("episode_id")
                        or ""
                    )
                    if not iid or not eval_sample(iid):
                        continue
                    calls = parser(row)
                    if not calls:
                        continue
                    runs.append(_run_stats(iid, calls))
                    if len(runs) >= min_runs:
                        return runs
            return runs
        except Exception as e2:
            log("parquet fallback fail", name, e2)
            return runs

    for row in ds:
        iid = str(
            row.get("instance_id")
            or row.get("id")
            or row.get("episode_id")
            or row.get("traj_id")
            or ""
        )
        if not iid:
            # synthesize stable id from row hash
            iid = hashlib.sha1(json.dumps(row, sort_keys=True, default=str)[:2000].encode()).hexdigest()
        if not eval_sample(iid):
            continue
        calls = parser(row)
        if not calls:
            continue
        runs.append(_run_stats(iid, calls))
        if len(runs) % 500 == 0:
            log(name, "runs", len(runs))
        if len(runs) >= min_runs:
            break
    return runs


def _run_stats(iid: str, calls: list) -> dict:
    n = len(calls)
    n_ed = sum(1 for c in calls if c["kind"] == "editor")
    n_ba = sum(1 for c in calls if c["kind"] == "bash")
    l_ed = sum(1 for c in calls if c["kind"] == "editor" and c["light"])
    l_ba = sum(1 for c in calls if c["kind"] == "bash" and c["light"])
    l_all = l_ed + l_ba
    return {
        "instance_id": iid,
        "n": n,
        "n_editor": n_ed,
        "n_bash": n_ba,
        "light_editor": l_ed,
        "light_bash": l_ba,
        "light_all": l_all,
        "frac_all": l_all / n if n else 0.0,
        "frac_editor": l_ed / n_ed if n_ed else None,
        "frac_bash": l_ba / n_ba if n_ba else None,
    }


def bootstrap_mean(values: list, b: int = BOOT_B, seed: int = SEED) -> dict:
    if not values:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(b):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * b)]
    hi = means[int(0.975 * b)]
    return {"mean": sum(values) / n, "ci95": [lo, hi], "n": n}


def summarize(runs: list, framework: str) -> dict:
    # Per-run fractions (unit of resampling = run)
    frac_all = [r["frac_all"] for r in runs]
    frac_bash = [r["frac_bash"] for r in runs if r["frac_bash"] is not None]
    frac_editor = [r["frac_editor"] for r in runs if r["frac_editor"] is not None]
    # Also micro-average (call-weighted)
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
        "light_all_micro": tot_l / tot if tot else 0.0,
        "light_bash_micro": tot_bl / tot_b if tot_b else 0.0,
        "light_editor_micro": tot_el / tot_e if tot_e else 0.0,
        "light_all_per_run": bootstrap_mean(frac_all),
        "light_bash_per_run": bootstrap_mean(frac_bash),
        "light_editor_per_run": bootstrap_mean(frac_editor),
        # Primary coverage number: micro share of ALL sandbox tool calls
        "coverage_all_tools": tot_l / tot if tot else 0.0,
        "coverage_bash": tot_bl / tot_b if tot_b else 0.0,
        "coverage_editor": tot_el / tot_e if tot_e else 0.0,
    }


def main():
    log("start coverage kernel")
    # Smoke: classifier
    assert not classify("cat /etc/passwd").eligible
    assert not classify("ls -l").eligible
    assert classify("cat a.txt").eligible
    assert not classify("grep -E '(a+)+$' t").eligible
    log("classifier smoke ok")

    oh_runs = stream_framework(
        "nebius/SWE-rebench-openhands-trajectories", parse_oh_run, MIN_RUNS
    )
    log("OH runs", len(oh_runs))
    swe_runs = stream_framework(
        "nebius/SWE-agent-trajectories", parse_swe_run, MIN_RUNS
    )
    log("SWE runs", len(swe_runs))

    oh_sum = summarize(oh_runs, "openhands")
    swe_sum = summarize(swe_runs, "swe-agent")
    pooled = summarize(oh_runs + swe_runs, "pooled")

    # Also emit a command sample for differential (bash only, light-eligible preferred)
    sample_cmds = []
    for rlist, src in ((oh_runs, "oh"), (swe_runs, "swe")):
        # We don't retain cmds in run stats — re-extract briefly is heavy;
        # store placeholders count only. Differential kernel reloads EVAL sample.
        pass

    summary = {
        "kernel": "jp-lightpath-coverage",
        "round": 4,
        "eval_rule": "sha1(instance_id) odd",
        "min_runs_target": MIN_RUNS,
        "openhands": oh_sum,
        "swe_agent": swe_sum,
        "pooled": pooled,
        # Fields consumed by economics remapper
        "coverage_all_tools": pooled["coverage_all_tools"],
        "coverage_bash": pooled["coverage_bash"],
        "coverage_editor": pooled["coverage_editor"],
        "eligible_all_tools": pooled["sandbox_calls"]
        and int(round(pooled["coverage_all_tools"] * pooled["sandbox_calls"])),
        "all_tool_calls": pooled["sandbox_calls"],
        "bash_calls": pooled["bash_calls"],
        "editor_calls": pooled["editor_calls"],
        "notes": {
            "editor_oh_dir_view": "not counted as light (format unproven)",
            "editor_swe": "v0.7.0 open/goto/scroll/create/search_* counted when proven; find_file and edit-on-.py fail closed",
            "ls_long": "rejected fail-closed",
            "bootstrap": f"B={BOOT_B} over runs, 95% CI",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2))
    # Compact per-run fractions for external bootstrap audit
    with (OUT / "coverage_runs.jsonl").open("w") as f:
        for r in oh_runs:
            f.write(json.dumps({"fw": "oh", **r}) + "\n")
        for r in swe_runs:
            f.write(json.dumps({"fw": "swe", **r}) + "\n")
    log("DONE", json.dumps({
        "oh_runs": oh_sum["n_runs"],
        "swe_runs": swe_sum["n_runs"],
        "pooled_coverage_all": pooled["coverage_all_tools"],
        "pooled_coverage_bash": pooled["coverage_bash"],
        "pooled_coverage_editor": pooled["coverage_editor"],
        "oh_all": oh_sum["coverage_all_tools"],
        "swe_all": swe_sum["coverage_all_tools"],
    }))


if __name__ == "__main__":
    main()
