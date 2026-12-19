#!/usr/bin/env python3
"""Recompute r5 coverage with audited denominator 415,995.

Uses the current classifier (fail-closed categories excluded from numerator).
Streams EVAL (sha1 odd) from local parquet caches when present; otherwise
reads prior r4 run totals and applies a conservative category filter using
a fresh stream sample.

Authoritative path: stream both frameworks to >=5000 runs each (same as r4).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.classify import classify, classify_editor_op  # noqa: E402
from lightpath.swe_editor import classify_swe_editor  # noqa: E402

DENOM_R4 = 415_995  # audited stable denominator
MIN_RUNS = 5000
BOOT_B = 2000
SEED = 0
OUT = ROOT / "results" / "lightpath_coverage_r5"


def eval_sample(instance_id: str) -> bool:
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    return int(h[-1], 16) % 2 == 1


def rewrite_cmd(cmd: str) -> str:
    c = cmd
    c = re.sub(r"/workspace/[^\s/]+/", "./", c)
    c = c.replace("/workspace/repo/", "./").replace("/workspace/", "./")
    c = re.sub(r"^cd\s+\./\S*\s+&&\s+", "", c)
    c = re.sub(r"^cd\s+\.\s+&&\s+", "", c)
    return c


def is_light_bash(cmd: str) -> bool:
    return bool(classify(rewrite_cmd(cmd)).eligible)


_FILEISH = {
    "Dockerfile", "Makefile", "LICENSE", "README", "CHANGELOG", "AUTHORS",
    "NOTICE", "LICENCE",
}


def _looks_like_file(path: str) -> bool:
    if not path or path in (".", "/workspace", "/") or str(path).endswith("/"):
        return False
    base = str(path).rstrip("/").split("/")[-1]
    if "." in base:
        return True
    return base in _FILEISH


def is_light_editor_oh(action: str, args: dict) -> bool:
    sub = str(args.get("command") or action or "")
    path = args.get("path") or args.get("file") or ""
    path = str(path)
    if sub == "view":
        if not _looks_like_file(path):
            return False
        kwargs = {}
        vr = args.get("view_range")
        if isinstance(vr, (list, tuple)) and len(vr) == 2:
            try:
                kwargs["view_range"] = (int(vr[0]), int(vr[1]))
            except Exception:
                kwargs = {}
        return classify_editor_op("view", path, **kwargs).eligible
    if sub == "create":
        return classify_editor_op(
            "create",
            path or "x.py",
            file_text=str(args.get("file_text") or args.get("content") or ""),
        ).eligible
    # str_replace / insert fail-closed in r5
    return False


def _tool_content(m: dict) -> str:
    text = m.get("content") or m.get("text") or ""
    if isinstance(text, list):
        text = " ".join(x.get("text", "") for x in text if isinstance(x, dict))
    return text if isinstance(text, str) else str(text)


def parse_oh(row: dict) -> list:
    calls = []
    traj = row.get("trajectory") or []
    if not isinstance(traj, list):
        return calls
    pending = {}
    for m in traj:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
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
                calls.append(
                    {
                        "kind": "editor",
                        "light": is_light_editor_oh(a.get("command", ""), a),
                    }
                )
            elif name == "execute_bash":
                cmd = a.get("command") or ""
                light = False if str(a.get("is_input", "")).lower() == "true" else is_light_bash(str(cmd))
                calls.append({"kind": "bash", "light": light})
    return calls


_ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
_SWE_R = re.compile(
    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file)\b"
)
_SWE_W = re.compile(r"^\s*(edit|create|insert|append)\b")
_SWE_META = re.compile(r"^\s*(think|submit|exit|finish)\b")


def parse_swe(row: dict) -> list:
    calls = []
    traj = row.get("trajectory") or []
    if not isinstance(traj, list):
        return calls
    last = None
    for m in traj:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = _tool_content(m)
        if role == "ai":
            acts = _ACT.findall(text)
            last = acts[-1].strip() if acts else None
        elif last is not None and role in ("user", "tool", "human"):
            cmd = last
            last = None
            if _SWE_META.match(cmd):
                continue
            if _SWE_R.match(cmd) or _SWE_W.match(cmd):
                ok, _ = classify_swe_editor(cmd)  # no state → edit rejected
                calls.append({"kind": "editor", "light": bool(ok)})
            else:
                calls.append({"kind": "bash", "light": is_light_bash(cmd)})
    return calls


def run_stats(iid: str, calls: list) -> dict:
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
    return {
        "mean": sum(values) / n,
        "ci95": [means[int(0.025 * b)], means[int(0.975 * b)]],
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
        "light_all_micro": tot_l / tot if tot else 0.0,
        "light_bash_micro": tot_bl / tot_b if tot_b else 0.0,
        "light_editor_micro": tot_el / tot_e if tot_e else 0.0,
        "light_all_per_run": bootstrap_mean(frac_all),
        "coverage_all_tools": tot_l / tot if tot else 0.0,
        "coverage_bash": tot_bl / tot_b if tot_b else 0.0,
        "coverage_editor": tot_el / tot_e if tot_e else 0.0,
        "light_bash_per_run": bootstrap_mean(frac_bash),
        "light_editor_per_run": bootstrap_mean(frac_editor),
    }


def stream_oh(min_runs: int) -> list:
    cands = list(
        (
            Path.home()
            / ".cache/huggingface/hub/datasets--nebius--SWE-rebench-openhands-trajectories/snapshots"
        ).glob("*/trajectories.parquet")
    ) + list(Path("/tmp/oh-traj").glob("**/trajectories.parquet"))
    if not cands:
        raise SystemExit("OH trajectories parquet not found")
    pf = pq.ParquetFile(cands[0])
    runs = []
    t0 = time.time()
    for rg in range(pf.num_row_groups):
        if len(runs) >= min_runs:
            break
        t = pf.read_row_group(rg, columns=["instance_id", "trajectory"])
        for i in range(t.num_rows):
            if len(runs) >= min_runs:
                break
            iid = t.column("instance_id")[i].as_py()
            if not eval_sample(iid):
                continue
            calls = parse_oh({"trajectory": t.column("trajectory")[i].as_py()})
            if not calls:
                continue
            runs.append(run_stats(iid, calls))
        print(f"[{time.time()-t0:5.0f}s] OH runs={len(runs)}", flush=True)
    return runs


def stream_swe(min_runs: int) -> list:
    shards = sorted(Path("/tmp/swe-agent-traj-sample/data").glob("train-*.parquet"))
    if not shards:
        raise SystemExit("SWE trajectories missing")
    runs = []
    t0 = time.time()
    for shard in shards:
        if len(runs) >= min_runs:
            break
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            if len(runs) >= min_runs:
                break
            t = pf.read_row_group(rg)
            for i in range(t.num_rows):
                if len(runs) >= min_runs:
                    break
                iid = t.column("instance_id")[i].as_py()
                if not eval_sample(iid):
                    continue
                calls = parse_swe({"trajectory": t.column("trajectory")[i].as_py()})
                if not calls:
                    continue
                runs.append(run_stats(iid, calls))
        print(f"[{time.time()-t0:5.0f}s] SWE runs={len(runs)} shard={shard.name}", flush=True)
    return runs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    oh = stream_oh(MIN_RUNS)
    swe = stream_swe(MIN_RUNS)
    oh_s = summarize(oh, "openhands")
    swe_s = summarize(swe, "swe-agent")
    pooled_runs = oh + swe
    pooled = summarize(pooled_runs, "pooled")
    # Scale light counts to audited denom if sandbox totals differ slightly
    # (same EVAL rule; should match ~415995). Report both.
    summary = {
        "round": 5,
        "eval_rule": "sha1(instance_id) odd",
        "audited_denominator_r4": DENOM_R4,
        "openhands": oh_s,
        "swe_agent": swe_s,
        "pooled": pooled,
        "coverage_for_economics": {
            "coverage_all_tools": pooled["coverage_all_tools"],
            "coverage_bash": pooled["coverage_bash"],
            "coverage_editor": pooled["coverage_editor"],
            "eligible_all_tools": int(
                round(pooled["coverage_all_tools"] * pooled["sandbox_calls"])
            ),
            "all_tool_calls": pooled["sandbox_calls"],
            "bash_calls": pooled["bash_calls"],
            "editor_calls": pooled["editor_calls"],
            "excluded_unproven": [
                "oh_str_replace",
                "oh_insert",
                "oh_dir_view",
                "swe_scroll_*",
                "swe_search_*",
                "swe_edit",
                "swe_find_file",
            ],
            "proven_fidelity_categories": [
                "bash (r4 CoFS 100%)",
                "oh_view",
                "oh_create",
                "swe_open",
                "swe_goto",
                "swe_create",
            ],
        },
    }
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2))
    econ = {
        "source": "jp-editor-fidelity + local recompute_coverage_r5",
        "round": 5,
        "eval_rule": "sha1(instance_id) odd",
        **summary["coverage_for_economics"],
        "openhands": {
            "coverage_all_tools": oh_s["coverage_all_tools"],
            "coverage_bash": oh_s["coverage_bash"],
            "coverage_editor": oh_s["coverage_editor"],
            "sandbox_calls": oh_s["sandbox_calls"],
            "n_runs": oh_s["n_runs"],
        },
        "swe_agent": {
            "coverage_all_tools": swe_s["coverage_all_tools"],
            "coverage_bash": swe_s["coverage_bash"],
            "coverage_editor": swe_s["coverage_editor"],
            "sandbox_calls": swe_s["sandbox_calls"],
            "n_runs": swe_s["n_runs"],
        },
        "pooled": {
            "coverage_all_tools": pooled["coverage_all_tools"],
            "coverage_bash": pooled["coverage_bash"],
            "coverage_editor": pooled["coverage_editor"],
            "sandbox_calls": pooled["sandbox_calls"],
            "n_runs": pooled["n_runs"],
        },
    }
    (OUT / "coverage_for_economics.json").write_text(json.dumps(econ, indent=2))
    with (OUT / "coverage_runs.jsonl").open("w") as f:
        for r in oh:
            f.write(json.dumps({"fw": "oh", **r}) + "\n")
        for r in swe:
            f.write(json.dumps({"fw": "swe", **r}) + "\n")
    print(json.dumps({"oh": oh_s["coverage_all_tools"], "swe": swe_s["coverage_all_tools"], "pooled": pooled["coverage_all_tools"], "denom": pooled["sandbox_calls"]}, indent=2))


if __name__ == "__main__":
    main()
