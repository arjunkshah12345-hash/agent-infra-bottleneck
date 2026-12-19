#!/usr/bin/env python3
"""Confirm platform-independent lightpath logic bugs (no GNU/BSD oracle needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import interpret

OUT = ROOT / "results" / "fuzz" / "logic_bugs.json"


def main():
    findings = []

    # 1) tail -n +N treated as last N
    cas = WorkspaceCAS()
    cas.write_file("a.txt", b"L1\nL2\nL3\nL4\nL5\n")
    cmd = "tail -n +3 a.txt"
    elig = classify(cmd)
    assert elig.eligible
    r, _ = interpret(cas, cmd, eligibility=elig)
    expected_gnu = b"L3\nL4\nL5\n"  # from line 3
    wrong_as_last3 = b"L3\nL4\nL5\n"  # coincident for +3 on 5 lines
    # Use +2 where last-2 != from-line-2
    cmd = "tail -n +2 a.txt"
    r, _ = interpret(cas, cmd, eligibility=classify(cmd))
    expected = b"L2\nL3\nL4\nL5\n"
    got = r.stdout
    findings.append({
        "id": "tail_plus_n",
        "severity": True,
        "cmd": cmd,
        "expected_gnu": expected.decode(),
        "got": got.decode(errors="replace"),
        "match": got == expected,
        "severity": "classifier accepts tail -n +N but _parse_n/int() drops '+'; treated as last N",
    })

    # 2) sed 0,Np and inverted ranges accepted
    for script in ("0,3p", "5,3p"):
        cmd = f"sed -n '{script}' a.txt"
        elig = classify(cmd)
        findings.append({
            "id": f"sed_{script}",
            "severity": True,
            "cmd": cmd,
            "eligible": elig.eligible,
            "severity": "sed script accepted; GNU semantics for 0-range / inverted range not validated",
        })

    # 3) symlink cycle → RecursionError
    cas2 = WorkspaceCAS()
    cas2.symlink("b", "a")
    cas2.symlink("a", "b")
    crash = None
    try:
        interpret(cas2, "cat a", eligibility=classify("cat a"))
    except Exception as e:
        crash = f"{type(e).__name__}: {e}"
    findings.append({
        "id": "symlink_cycle_dos",
        "severity": True,
        "cmd": "cat a  # a↔b cycle",
        "crash": crash,
        "confirmed": crash is not None and "Recursion" in crash,
        "severity": "symlink cycles crash interpreter (RecursionError) — availability DoS",
    })

    # 4) absolute path accepted
    elig = classify("cat /etc/passwd")
    findings.append({
        "id": "absolute_path_accepted",
        "severity": True,
        "cmd": "cat /etc/passwd",
        "eligible": elig.eligible,
        "severity": "absolute non-/workspace paths accepted; CAS strips to relative — mismatches GNU + confusing security boundary",
    })

    # 5) ReDoS pattern accepted
    elig = classify("grep -E '(a+)+$' t.txt")
    findings.append({
        "id": "grep_ere_redos_accepted",
        "severity": True,
        "cmd": "grep -E '(a+)+$' t.txt",
        "eligible": elig.eligible,
        "severity": "ERE compiled via Python re with no complexity budget",
    })

    # 6) huge file accepted
    cas3 = WorkspaceCAS()
    cas3.write_file("h.bin", b"x" * (1_000_000))
    elig = classify("cat h.bin")
    findings.append({
        "id": "huge_file_no_cap",
        "severity": True,
        "eligible": elig.eligible,
        "severity": "no BINARY_OR_HUGE reject despite enum existing",
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"findings": findings}, indent=2))
    print(json.dumps({"findings": findings}, indent=2))


if __name__ == "__main__":
    main()
