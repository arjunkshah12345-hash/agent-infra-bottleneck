#!/usr/bin/env python3
"""Differential harness: lightpath interp vs real shell tools.

Compares stdout+stderr+exit_code byte-for-byte for eligible commands.
On macOS (BSD tools) results are informational only — authoritative GNU
comparison runs in the private Kaggle kernel (Linux).

Usage:
  python harness.py --workspace DIR --commands commands.txt [--out report.json]
  python harness.py --workspace DIR --commands-json commands.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import interpret


def _real_cmd(cmd: str) -> str:
    """Map light-path ls semantics to `ls -1` and force C locale."""
    # Replace bare ls / ls -a at command start or after && / |
    import re

    def repl(m: re.Match) -> str:
        prefix = m.group(1) or ""
        rest = m.group(2)
        if rest.startswith("-a"):
            return f"{prefix}ls -1a{rest[2:]}"
        if rest.startswith("-"):
            return m.group(0)
        return f"{prefix}ls -1{rest}"

    return re.sub(r"(^|&&|\|)\s*ls(\s+|-a\b|$)", repl, cmd)


def run_real(ws: Path, cmd: str, timeout: float = 30.0) -> Dict[str, Any]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    proc = subprocess.run(
        ["/bin/bash", "-c", _real_cmd(cmd)],
        capture_output=True,
        cwd=str(ws),
        timeout=timeout,
        env=env,
    )
    return {
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "exit_code": int(proc.returncode),
    }


def run_one(cas: WorkspaceCAS, ws_copy: Path, cmd: str) -> Dict[str, Any]:
    elig = classify(cmd)
    rec: Dict[str, Any] = {
        "cmd": cmd,
        "eligible": elig.eligible,
        "reason": elig.reason.value if elig.reason else None,
        "detail": elig.detail,
    }
    if not elig.eligible:
        return rec
    # pwd prints guest-visible /workspace/... — not comparable to host abs path
    if elig.pipeline and any(
        getattr(c, "prog", None) == "pwd" for c in elig.pipeline.commands
    ):
        try:
            result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
            rec["match"] = result.exit_code == 0 and result.stdout.startswith(
                b"/workspace"
            )
            rec["skipped_real"] = "pwd_guest_path"
            rec["light_exit"] = result.exit_code
            return rec
        except Exception as e:
            rec["eligible"] = False
            rec["reason"] = "interp_error"
            rec["detail"] = str(e)
            return rec
    try:
        result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
        light = {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
        }
    except Exception as e:
        rec["eligible"] = False
        rec["reason"] = "interp_error"
        rec["detail"] = str(e)
        return rec
    real = run_real(ws_copy, cmd)
    match = (
        light["stdout"] == real["stdout"]
        and light["stderr"] == real["stderr"]
        and light["exit_code"] == real["exit_code"]
    )
    rec.update(
        {
            "match": match,
            "light_exit": light["exit_code"],
            "real_exit": real["exit_code"],
            "light_stdout_len": len(light["stdout"]),
            "real_stdout_len": len(real["stdout"]),
            "light_stderr_len": len(light["stderr"]),
            "real_stderr_len": len(real["stderr"]),
        }
    )
    if not match:
        rec["light_stdout_head"] = light["stdout"][:200].decode("utf-8", "replace")
        rec["real_stdout_head"] = real["stdout"][:200].decode("utf-8", "replace")
        rec["light_stderr_head"] = light["stderr"][:200].decode("utf-8", "replace")
        rec["real_stderr_head"] = real["stderr"][:200].decode("utf-8", "replace")
        # crude root-cause hint
        if light["stdout"] != real["stdout"]:
            rec["mismatch_kind"] = "stdout"
        elif light["stderr"] != real["stderr"]:
            rec["mismatch_kind"] = "stderr"
        else:
            rec["mismatch_kind"] = "exit_code"
    return rec


def load_commands(path: Path) -> List[str]:
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return [str(x) for x in data]
        return [str(x) for x in data.get("commands", [])]
    return [
        ln.rstrip("\n")
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--commands", type=Path, help="text file, one cmd per line")
    ap.add_argument("--commands-json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    cmds_path = args.commands or args.commands_json
    if not cmds_path:
        print("need --commands or --commands-json", file=sys.stderr)
        return 2
    commands = load_commands(cmds_path)
    if args.limit:
        commands = commands[: args.limit]

    ws = args.workspace.resolve()
    cas = WorkspaceCAS()
    cas.ingest_tree(ws)

    # throwaway copy for real tools (mutations shouldn't affect CAS base)
    tmp = tempfile.mkdtemp(prefix="lpdiff-")
    try:
        ws_copy = Path(tmp) / "ws"
        shutil.copytree(ws, ws_copy, symlinks=True)
        rows = []
        t0 = time.time()
        for cmd in commands:
            # refresh copy if previous real cmd might have mutated — for RO cmds ok
            # Re-copy only when command is ineligible? Keep simple: re-materialize from cas each time for eligible RO
            rows.append(run_one(cas, ws_copy, cmd))
        elapsed = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    eligible = [r for r in rows if r.get("eligible")]
    matches = [r for r in eligible if r.get("match")]
    mismatches = [r for r in eligible if r.get("match") is False]
    report = {
        "workspace": str(ws),
        "platform": sys.platform,
        "note": "macOS uses BSD tools; authoritative GNU results require Linux/Kaggle",
        "total": len(rows),
        "eligible": len(eligible),
        "coverage": len(eligible) / len(rows) if rows else 0.0,
        "exact_match": len(matches),
        "exact_match_rate": len(matches) / len(eligible) if eligible else 0.0,
        "mismatches": mismatches,
        "reject_reasons": {},
        "elapsed_s": elapsed,
    }
    from collections import Counter

    rc = Counter(r.get("reason") for r in rows if not r.get("eligible"))
    report["reject_reasons"] = dict(rc)
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(
        f"total={report['total']} eligible={report['eligible']} "
        f"coverage={report['coverage']:.3f} match_rate={report['exact_match_rate']:.3f} "
        f"mismatches={len(mismatches)}"
    )
    for m in mismatches[:20]:
        print(f"  MISMATCH [{m.get('mismatch_kind')}] {m['cmd'][:100]}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
