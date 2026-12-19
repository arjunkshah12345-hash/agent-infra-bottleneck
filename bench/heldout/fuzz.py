#!/usr/bin/env python3
"""Adversarial / grammar-based fuzzing of the IC3 light path (>=50k cases).

Every case must be either rejected by the classifier OR byte-identical to GNU
tools on a synthetic workspace. Accepted-but-different → correctness counterexample.
"""

from __future__ import annotations

import json
import os
import random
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

OUT = ROOT / "results" / "fuzz"
SEED = 20261213
TARGET = 50_000


def build_synth_workspace(root: Path) -> None:
    (root / "sub" / "deep").mkdir(parents=True)
    (root / "with space").mkdir()
    (root / "a.txt").write_text("line1\nline2\nline3\nline4\nline5\n")
    (root / "b.txt").write_bytes(b"hello\nworld\n")
    (root / "empty.txt").write_bytes(b"")
    (root / "no_nl.txt").write_bytes(b"no trailing newline")
    (root / "crlf.txt").write_bytes(b"a\r\nb\r\nc\r\n")
    (root / "bin.dat").write_bytes(bytes(range(256)) + b"\n")
    (root / "with space" / "x y.txt").write_text("spaced\n")
    # newline in filename (where FS allows)
    try:
        (root / "weird\nname.txt").write_text("nlname\n")
    except OSError:
        pass
    # unicode / non-utf8 name via surrogate or latin1
    try:
        p = root / ("café.txt")
        p.write_text("cafe\n")
    except OSError:
        pass
    try:
        bad = root / ("bad\udcff.txt")
        # may fail on some FS; ignore
        bad.write_bytes(b"x\n")
    except (OSError, ValueError, UnicodeEncodeError):
        pass
    (root / "sub" / "c.txt").write_text("subc\n" * 20)
    (root / "sub" / "deep" / "d.txt").write_text("deep\n")
    # symlink escaping workspace
    try:
        os.symlink("/etc/passwd", root / "escape_abs")
        os.symlink("../../../../../../etc/passwd", root / "escape_rel")
        os.symlink("a.txt", root / "ok_link")
        os.symlink("escape_abs", root / "escape_ Indirect".replace(" ", "") or "escape_chain")
        # cycle
        os.symlink("cycle_b", root / "cycle_a")
        os.symlink("cycle_a", root / "cycle_b")
    except OSError:
        pass
    # unreadable file (chmod after CAS ingest — see main())
    ur = root / "noread.txt"
    ur.write_text("secret\n")
    # long line file
    (root / "longline.txt").write_text("x" * 20000 + "\n" + "y\n")
    # directory used as file target
    (root / "adir").mkdir(exist_ok=True)


SEED_CMDS = [
    "cat a.txt",
    "head -n 3 a.txt",
    "tail -n 2 a.txt",
    "wc -l a.txt",
    "wc -c a.txt",
    "wc -w a.txt",
    "ls",
    "ls -a",
    "grep -n line a.txt",
    "grep -i LINE a.txt",
    "sed -n '1,3p' a.txt",
    "pwd",
    "echo hello",
    "cd sub && pwd",
    "cd sub && cat c.txt",
    "cat a.txt | head -n 2",
    "cat a.txt | wc -l",
]


def mutate(cmd: str, rng: random.Random) -> str:
    """Grammar-ish mutations of a real-ish command."""
    op = rng.randrange(28)
    files = [
        "a.txt",
        "b.txt",
        "empty.txt",
        "no_nl.txt",
        "crlf.txt",
        "bin.dat",
        "sub/c.txt",
        "ok_link",
        "escape_abs",
        "escape_rel",
        "cycle_a",
        "noread.txt",
        "longline.txt",
        "adir",
        "with space/x y.txt",
        "café.txt",
        "missing.txt",
        "--",
        "-",
        "../a.txt",
        "/etc/passwd",
        "/workspace/a.txt",
        "sub/../a.txt",
    ]
    f = rng.choice(files)
    n = rng.choice([-10, -5, -1, 0, 1, 2, 5, 10, 100, 9999])
    if op == 0:
        return f"cat {f}"
    if op == 1:
        return f"head -n {n} {f}"
    if op == 2:
        return f"head -n+{abs(n) or 1} {f}"
    if op == 3:
        return f"tail -n {n} {f}"
    if op == 4:
        return f"tail -n +{abs(n) or 1} {f}"
    if op == 5:
        return f"wc -l {f}"
    if op == 6:
        return f"wc -c {f}"
    if op == 7:
        return f"wc -w {f}"
    if op == 8:
        return f"wc -lwc {f}"
    if op == 9:
        return f"ls {f}" if rng.random() < 0.5 else "ls"
    if op == 10:
        return "ls -a"
    if op == 11:
        return f"ls -la {f}"  # should reject
    if op == 12:
        return f"grep -n 'line' {f}"
    if op == 13:
        return f"grep -i 'LINE' {f}"
    if op == 14:
        return f"grep -ni 'line' {f}"  # combined short flags
    if op == 15:
        return f"grep -E '(a+)+$' {f}"  # ReDoS-ish pattern
    if op == 16:
        return f"grep -P 'x+' {f}"
    if op == 17:
        a, b = rng.choice([(1, 3), (5, 3), (0, 3), (2, 2), (10, 1), (0, 0)])
        return f"sed -n '{a},{b}p' {f}"
    if op == 18:
        return f"echo {rng.choice(['hi', '-n', '-e', '--', 'a b', 'x'])}"
    if op == 19:
        return f"cd sub && cat {Path(f).name if '/' not in f else '../' + f}"
    if op == 20:
        return f"cat {f} | head -n {abs(n) or 1}"
    if op == 21:
        return f"cat {f} | wc -l"
    if op == 22:
        # odd flags / quoting
        return rng.choice(
            [
                f"cat -- {f}",
                f"head -n {n} -- {f}",
                f"grep -n -- 'line' {f}",
                f"cat '{f}'",
                f'cat "{f}"',
                f"head -n{n} {f}",
                f"cat {f}; rm -rf /",
                f"cat $(echo {f})",
                f"FOO=1 cat {f}",
                f"cat {f} > out.txt",
                f"find . -name '*.txt'",
                f"grep -r x .",
                "pwd; ls",
                f"cat {f} &",
            ]
        )
    if op == 23:
        # very long argv / line
        return "echo " + ("A" * rng.randint(100, 5000))
    if op == 24:
        return f"cat {'../' * rng.randint(1, 8)}{f}"
    if op == 25:
        return rng.choice(SEED_CMDS)
    if op == 26:
        return f"head -ni {f}"  # combined bogus
    if op == 27:
        return f"grep -F 'line' {f}"
    return cmd


def ls_real(cmd: str) -> str:
    def repl(m: re.Match) -> str:
        prefix, rest = m.group(1) or "", m.group(2)
        if rest.startswith("-a"):
            return f"{prefix}ls -1a{rest[2:]}"
        if rest.startswith("-"):
            return m.group(0)
        return f"{prefix}ls -1{rest}"

    return re.sub(r"(^|&&|\|)\s*ls(\s+|-a\b|$)", repl, cmd)


def run_case(cas: WorkspaceCAS, ws: Path, cmd: str) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"cmd": cmd[:800]}
    try:
        elig = classify(cmd)
    except Exception as e:
        rec.update(eligible=False, reason="classify_crash", detail=str(e)[:200], ok=True)
        return rec
    rec["eligible"] = elig.eligible
    rec["reason"] = elig.reason.value if elig.reason else None
    if not elig.eligible:
        rec["ok"] = True  # rejected is success for fuzz contract
        return rec
    try:
        result, _ = interpret(cas, cmd, cwd="", eligibility=elig)
        light = (result.stdout, result.stderr, result.exit_code)
    except Exception as e:
        # accepted but crashed → counterexample (fail-open / incomplete)
        rec.update(ok=False, counterexample=True, kind="interp_crash", detail=str(e)[:300])
        return rec
    if cmd.strip() == "pwd" or cmd.strip().endswith("&& pwd"):
        rec["ok"] = light[0].startswith(b"/workspace")
        if not rec["ok"]:
            rec["counterexample"] = True
            rec["kind"] = "pwd"
        return rec
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", ls_real(cmd)],
            capture_output=True,
            cwd=str(ws),
            timeout=5,
            env=env,
        )
        real = (proc.stdout, proc.stderr, int(proc.returncode))
    except subprocess.TimeoutExpired:
        rec.update(ok=False, counterexample=True, kind="real_timeout")
        return rec
    except Exception as e:
        rec.update(ok=False, counterexample=True, kind="real_error", detail=str(e)[:200])
        return rec
    if light == real:
        rec["ok"] = True
        return rec
    rec.update(
        ok=False,
        counterexample=True,
        kind=(
            "stdout"
            if light[0] != real[0]
            else ("stderr" if light[1] != real[1] else "exit_code")
        ),
        light_exit=light[2],
        real_exit=real[2],
        light_out=light[0][:180].decode("utf-8", "replace"),
        real_out=real[0][:180].decode("utf-8", "replace"),
        light_err=light[1][:180].decode("utf-8", "replace"),
        real_err=real[1][:180].decode("utf-8", "replace"),
    )
    # root cause heuristics
    if "tail -n +" in cmd or re.search(r"tail\s+-n\s*\+", cmd):
        rec["root_cause"] = "tail_plus_n_misparsed_as_last_n"
    elif re.search(r"sed -n ['\"]0,", cmd):
        rec["root_cause"] = "sed_line_0"
    elif re.search(r"sed -n ['\"](\d+),(\d+)p['\"]", cmd):
        m = re.search(r"sed -n ['\"](\d+),(\d+)p['\"]", cmd)
        if m and int(m.group(1)) > int(m.group(2)):
            rec["root_cause"] = "sed_inverted_range"
    elif "/etc/" in cmd or cmd.startswith("cat /") or " /etc" in cmd:
        rec["root_cause"] = "absolute_host_path_vs_cas_strip"
    elif "escape_" in cmd or "cycle_" in cmd:
        rec["root_cause"] = "symlink_escape_or_cycle"
    elif "noread" in cmd:
        rec["root_cause"] = "permission_denied_semantics"
    elif "grep -E" in cmd and "(a+)" in cmd:
        rec["root_cause"] = "grep_ere_semantics_or_redos"
    else:
        rec["root_cause"] = rec["kind"]
    return rec


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        ws.mkdir()
        build_synth_workspace(ws)
        cas = WorkspaceCAS()
        cas.ingest_tree(ws)
        # host-side unreadable for GNU oracle; CAS already has readable bytes
        try:
            (ws / "noread.txt").chmod(0o000)
        except OSError:
            pass

        rows: List[Dict[str, Any]] = []
        counterexamples: List[Dict[str, Any]] = []
        for i in range(TARGET):
            base = rng.choice(SEED_CMDS)
            cmd = mutate(base, rng) if i >= len(SEED_CMDS) else SEED_CMDS[i % len(SEED_CMDS)]
            # re-ingest CAS each batch? RO commands mostly; but chmod/noread is host-side for GNU
            # Keep one CAS snapshot; noread may differ if CAS stored readable bytes at ingest.
            rec = run_case(cas, ws, cmd)
            rows.append(rec)
            if rec.get("counterexample"):
                counterexamples.append(rec)
            if (i + 1) % 10000 == 0:
                print(
                    f"fuzz {i+1}/{TARGET} cex={len(counterexamples)}",
                    flush=True,
                )

        # Extra targeted adversarial corpus (still count toward >=50k via TARGET)
        targeted = [
            "tail -n +2 a.txt",
            "tail -n +1 a.txt",
            "head -n -2 a.txt",
            "head -n +3 a.txt",
            "sed -n '5,3p' a.txt",
            "sed -n '0,3p' a.txt",
            "cat /etc/passwd",
            "cat escape_abs",
            "cat escape_rel",
            "cat cycle_a",
            "cat noread.txt",
            "cat adir",
            "grep -E '(a+)+$' longline.txt",
            "grep -ni line a.txt",
            "cat -- a.txt",
            "head -n 3 -- a.txt",
            "wc -l 'with space/x y.txt'",
            "cat 'with space/x y.txt'",
            "cat no_nl.txt",
            "cat crlf.txt",
            "cat empty.txt",
            "cat bin.dat",
            "ls adir",
            "cd sub && cat ../escape_abs",
        ]
        for cmd in targeted:
            rec = run_case(cas, ws, cmd)
            rec["targeted"] = True
            rows.append(rec)
            if rec.get("counterexample"):
                counterexamples.append(rec)

    rejected = sum(1 for r in rows if not r.get("eligible"))
    accepted_ok = sum(1 for r in rows if r.get("eligible") and r.get("ok"))
    summary = {
        "n": len(rows),
        "target": TARGET,
        "rejected": rejected,
        "accepted_match_or_pwd_ok": accepted_ok,
        "counterexamples": len(counterexamples),
        "counterexample_kinds": dict(Counter(r.get("kind") for r in counterexamples)),
        "root_causes": dict(Counter(r.get("root_cause") for r in counterexamples)),
        "reject_reasons": dict(
            Counter(r.get("reason") for r in rows if not r.get("eligible"))
        ),
        "elapsed_s": time.time() - t0,
        "platform": sys.platform,
        "note": "GNU oracle authoritative on Linux; macOS/BSD diffs still count as local cex pending Kaggle confirm",
        "counterexamples_sample": counterexamples[:120],
    }
    OUT.joinpath("summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with OUT.joinpath("counterexamples.jsonl").open("w") as f:
        for r in counterexamples:
            f.write(json.dumps(r, default=str) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in summary if k != "counterexamples_sample"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
