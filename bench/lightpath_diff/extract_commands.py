#!/usr/bin/env python3
"""Extract ~2k commands from agentvm-research e3 + synthesize from q1 patterns.

Writes commands.json (no secrets, no kaggle username).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

AGENTVM = Path.home() / "src" / "agentvm-research"
OUT = Path(__file__).resolve().parent / "commands.json"


def from_e3(limit: int = 2000) -> list[str]:
    path = AGENTVM / "results" / "e3.jsonl"
    cmds: list[str] = []
    if not path.exists():
        return cmds
    with path.open() as f:
        for line in f:
            o = json.loads(line)
            for call in o.get("calls", []):
                cmd = call.get("cmd") or ""
                tool = call.get("tool") or ""
                if tool == "execute_bash" and cmd:
                    # Strip leading cd /workspace/repo && for local fixtures
                    c = re.sub(r"^cd\s+/workspace/\S+\s+&&\s+", "cd . && ", cmd)
                    c = c.replace("/workspace/repo", ".")
                    c = c.replace("/workspace", ".")
                    cmds.append(c)
                elif tool == "str_replace_editor" and cmd.startswith("editor:view"):
                    c = cmd.replace("/workspace/repo", ".")
                    c = c.replace("/workspace", ".")
                    cmds.append(c)
            if len(cmds) >= limit:
                break
    return cmds[:limit]


def synthesize(n: int = 500) -> list[str]:
    """Realistic light/heavy patterns when e3 truncated cmds are insufficient."""
    files = [
        "README.md",
        "setup.py",
        "src/main.py",
        "tests/test_foo.py",
        "pkg/__init__.py",
        "a.txt",
        "sub/b.txt",
        "lib/util.py",
        "docs/index.md",
        "Makefile",
    ]
    out: list[str] = []
    for i in range(n):
        f = files[i % len(files)]
        nlines = 5 + (i % 40)
        patterns = [
            "pwd",
            "ls",
            "ls -a",
            f"cat {f}",
            f"head -n {nlines} {f}",
            f"tail -n {nlines} {f}",
            f"wc -l {f}",
            f"wc -c {f}",
            f"grep -n 'def ' {f}",
            f"grep -i TODO {f}",
            f"grep -n pattern{i % 17} {f}",
            "grep -r -n --include='*.py' 'import' .",
            "find . -name '*.py' -type f",
            f"find . -name '*{i % 9}*' -type f -maxdepth 3",
            "find . -type d -maxdepth 2",
            f"sed -n '1,{nlines}p' {f}",
            f"echo hello_{i}",
            "cd sub && pwd",
            "cd sub && cat b.txt",
            f"cat {f} | head -n 5",
            f"cat {f} | wc -l",
            "find . -name '*.py' | head -n 20",
            "python -m pytest -q",
            "git status",
            "rm -rf /tmp/x",
            f"grep -P 'a++' {f}",
            f"cat {f}; rm -rf /",
            "echo $(whoami)",
            "ls -l",
            "find . -exec echo {} +",
            "cat *.py",
            f"FOO=1 cat {f}",
            f"cat {f} > out.txt",
            f"editor:view {f}",
        ]
        out.append(patterns[i % len(patterns)])
    return out


def main() -> None:
    cmds = from_e3(5000)
    source = "e3.jsonl"
    # Always pad with synthesized q1-pattern commands to reach ~2000 unique
    seen = set()
    uniq = []
    for c in cmds:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    if len(uniq) < 2000:
        for c in synthesize(3000):
            if c not in seen:
                seen.add(c)
                uniq.append(c)
            if len(uniq) >= 2000:
                break
        source = "e3.jsonl+synthesized_q1_patterns"
    payload = {
        "source": source,
        "n": len(uniq[:2000]),
        "note": "Paths rewritten from /workspace to . for local fixtures; "
        "synthesized commands follow q1 light/heavy taxonomy patterns when e3 "
        "unique cmds are under 2000. find/grep -r are ineligible (readdir order).",
        "commands": uniq[:2000],
    }
    OUT.write_text(json.dumps(payload, indent=2))
    # coverage preview
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "proto"))
    from lightpath.classify import classify

    elig = sum(1 for c in payload["commands"] if classify(c).eligible)
    print(f"wrote {OUT} n={payload['n']} eligible_preview={elig} source={source}")


if __name__ == "__main__":
    main()
