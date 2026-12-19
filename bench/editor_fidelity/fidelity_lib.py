"""Editor fidelity: replay admitted editor ops vs trajectory ground truth.

GROUND TRUTH = logged tool outputs in trajectories.
See wrappers.md for outside-sandbox stripping rules.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from lightpath.cas import WorkspaceCAS, _norm_path
from lightpath.classify import EditorOp, classify, classify_editor_op
from lightpath.interp import LightPathReject, run_editor
from lightpath.swe_editor import SweEditorState, classify_swe_editor, run_swe_editor

SWE_FOOTER = re.compile(
    r"\n\(Open file: [^\n]*\)\n\(Current directory: [^\n]*\)\nbash-\$\s*$"
)
SWE_EMPTY_TMPL = "Your command ran successfully and did not produce any output."

# Bash heads that do not mutate workspace files (cwd-only changes allowed).
READ_BASH_HEADS = {
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "find",
    "ls",
    "pwd",
    "echo",
    "sed",  # only if no -i; checked below
}


def eval_sample(instance_id: str) -> bool:
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    return int(h[-1], 16) % 2 == 1


def slice_bucket(instance_id: str) -> str:
    """Deterministic debug vs fresh held-out within EVAL (sha1 odd).

    debug: sha1 second-nibble even; fresh: odd. Disjoint.
    """
    h = hashlib.sha1(str(instance_id).encode("utf-8")).hexdigest()
    if int(h[-1], 16) % 2 != 1:
        return "train"  # not EVAL
    return "debug" if int(h[-2], 16) % 2 == 0 else "fresh"


def strip_swe_footer(obs: str) -> str:
    """Remove SWE-agent next_step_template footer (outside sandbox)."""
    m = SWE_FOOTER.search(obs)
    if not m:
        return obs
    return obs[: m.start()]


def strip_oh_wrappers(obs: str) -> str:
    """OH tool content is already sandbox stdout — no strip."""
    return obs


def _tool_content(m: dict) -> str:
    text = m.get("content") or m.get("text") or ""
    if isinstance(text, list):
        text = " ".join(x.get("text", "") for x in text if isinstance(x, dict))
    return text if isinstance(text, str) else str(text)


def bash_may_mutate(cmd: str) -> bool:
    s = cmd.strip()
    if not s:
        return False
    # Pure `cd` / `cd PATH` only — compounds (`cd x && …`) may mutate or
    # leave cwd unreconstructable if we naively take the whole tail as PATH.
    if s == "cd" or re.fullmatch(r"cd\s+[^\s;&|<>]+", s):
        return False
    if s.startswith("cd ") or s == "cd":
        # `cd PATH && read-only…` — treat as unverifiable (stop) unless we
        # can prove the remainder is read-only; still fail-closed on doubt.
        if re.search(r"[;&|<>]", s):
            # Allow `cd PATH && <read-only>` by checking remainder heads.
            m = re.match(r"^cd\s+([^\s;&|<>]+)\s*&&\s*(.+)$", s)
            if m:
                rest = m.group(2).strip()
                # Recurse on remainder only (not starting with cd)
                if rest and not bash_may_mutate(rest):
                    return False
            return True
        return False
    if re.search(r"(^|[\s;&|])(>|>>|<)", s):
        return True
    if "sed" in s.split()[0:1] or s.startswith("sed "):
        if re.search(r"\s-i\b", s):
            return True
        # sed -n print-only OK
        if re.search(r"\s-n\b", s) or re.search(r"sed\s+-n\b", s):
            return False
        return True
    head = s.split(None, 1)[0]
    if head in READ_BASH_HEADS:
        return False
    # pipelines of read-only
    if "|" in s:
        parts = [p.strip() for p in s.split("|")]
        for p in parts:
            if not p:
                return True
            h = p.split(None, 1)[0]
            if h not in READ_BASH_HEADS:
                return True
            if h == "sed" and re.search(r"\s-i\b", p):
                return True
        return False
    return True


def parse_cd(cmd: str) -> Optional[str]:
    """Extract cd target from pure `cd` or `cd PATH` / `cd PATH && …`.

    Never returns a path that still contains shell operators.
    """
    s = cmd.strip()
    if s == "cd":
        return ""
    m = re.match(r"^cd\s+([^\s;&|<>]+)(?:\s*&&\s*.+)?$", s)
    if not m:
        return None
    arg = m.group(1).strip().strip("'\"")
    if not arg or any(c in arg for c in ";|&<>"):
        return None
    return arg


@dataclass
class CompareResult:
    status: str  # match|mismatch|skip_not_admitted|unverifiable|error
    fw: str
    category: str
    detail: str = ""


@dataclass
class RunStats:
    fw: str
    instance_id: str
    slice: str
    compared: int = 0
    match: int = 0
    mismatch: int = 0
    unverifiable_stop: int = 0
    mismatches: List[Dict[str, Any]] = field(default_factory=list)


def ensure_repo(cache: Path, repo: str, base_commit: str) -> Path:
    dest = cache / repo.replace("/", "__")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        # Bound clone time/size so one huge repo cannot fill the disk.
        env = {**dict(**{k: v for k, v in __import__("os").environ.items()}),
               "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
               "GIT_HTTP_LOW_SPEED_TIME": "60"}
        subprocess.check_call(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--single-branch",
                f"https://github.com/{repo}.git",
                str(dest),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=180,
        )
    # fetch commit if needed
    r = subprocess.run(
        ["git", "-C", str(dest), "cat-file", "-e", f"{base_commit}^{{commit}}"],
        capture_output=True,
    )
    if r.returncode != 0:
        subprocess.run(
            ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", base_commit],
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "fetch", "--unshallow"],
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "fetch", "origin", base_commit],
            capture_output=True,
        )
    try:
        subprocess.check_call(
            ["git", "-C", str(dest), "checkout", "-f", base_commit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    except Exception:
        # Corrupt/incomplete clone — wipe and reclone once.
        import shutil
        shutil.rmtree(dest, ignore_errors=True)
        subprocess.check_call(
            [
                "git", "clone", "--filter=blob:none", "--single-branch",
                f"https://github.com/{repo}.git", str(dest),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        subprocess.check_call(
            ["git", "-C", str(dest), "checkout", "-f", base_commit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    return dest


def ingest_with_guest_prefix(cas: WorkspaceCAS, repo_dir: Path, guest_prefix: str) -> None:
    """Ingest repo at relative paths and under guest_prefix/ for OH abs paths."""
    cas.ingest_tree(repo_dir)
    # Also mirror under guest_prefix so /workspace/<prefix>/rel resolves
    # via _editor_ws_rel strip of /workspace only.
    if not guest_prefix:
        return
    # Walk ingested files by reading from disk again under prefix keys
    for p in repo_dir.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        try:
            data = p.read_bytes()
        except OSError:
            continue
        cas.write_file(f"{guest_prefix}/{rel}", data)


def detect_oh_guest_prefix(traj: list) -> str:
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
                pending[tc.get("id")] = a
        elif m.get("role") == "tool" and m.get("tool_call_id") in pending:
            a = pending.pop(m["tool_call_id"])
            path = str(a.get("path") or "")
            m2 = re.match(r"^/workspace/([^/]+)/", path)
            if m2:
                return m2.group(1)
    return ""


def oh_rel_from_guest(path: str, guest_prefix: str) -> str:
    if path.startswith(f"/workspace/{guest_prefix}/"):
        return path[len(f"/workspace/{guest_prefix}/") :]
    if path.startswith("/workspace/"):
        rest = path[len("/workspace/") :]
        if guest_prefix and rest.startswith(guest_prefix + "/"):
            return rest[len(guest_prefix) + 1 :]
        return rest
    return path.lstrip("/")


def replay_oh_run(
    traj: list,
    cas: WorkspaceCAS,
    guest_prefix: str,
    max_compares: Optional[int] = None,
) -> Tuple[List[CompareResult], bool]:
    """Replay OH editor ops. Returns (results, stopped_unverifiable)."""
    results: List[CompareResult] = []
    pending: Dict[Any, Tuple[str, dict]] = {}
    state_known = True
    for m in traj:
        if not state_known:
            break
        if max_compares is not None and sum(1 for r in results if r.status in ("match", "mismatch")) >= max_compares:
            break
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
            obs = strip_oh_wrappers(_tool_content(m))
            if name in ("think", "finish", "submit"):
                continue
            if name == "execute_bash":
                cmd = str(a.get("command") or "")
                if bash_may_mutate(cmd):
                    state_known = False
                    results.append(
                        CompareResult("unverifiable", "oh", "bash_mutate", cmd[:120])
                    )
                    break
                continue
            if name != "str_replace_editor":
                continue
            sub = str(a.get("command") or "")
            path = str(a.get("path") or "")
            cat = f"oh_{sub}"
            if sub == "view":
                vr = a.get("view_range")
                kwargs = {}
                if isinstance(vr, (list, tuple)) and len(vr) == 2:
                    try:
                        kwargs["view_range"] = (int(vr[0]), int(vr[1]))
                    except Exception:
                        kwargs = {}
                elig = classify_editor_op("view", path, **kwargs)
                if not elig.eligible:
                    results.append(CompareResult("skip_not_admitted", "oh", cat))
                    continue
                # Reconstructability: file must exist in CAS (base commit and/or
                # prior editor creates). Harness-only files (e.g. issue.md) are
                # not at base → unverifiable, not a content mismatch.
                rel = oh_rel_from_guest(path, guest_prefix)
                gkey = (
                    path[len("/workspace/") :]
                    if path.startswith("/workspace/")
                    else path
                )
                in_cas = any(cas.get_meta(k) is not None for k in {rel, gkey} if k)
                try:
                    r = run_editor(cas, EditorOp("view", path, kwargs))
                    got = r.stdout.decode("utf-8", "surrogateescape")
                except LightPathReject as e:
                    # Dir-like path that looked like a file to the heuristic —
                    # fail closed: not a light admit for fidelity/coverage.
                    results.append(
                        CompareResult(
                            "skip_not_admitted", "oh", cat, f"runtime_reject:{e}"
                        )
                    )
                    continue
                except Exception as e:
                    results.append(CompareResult("error", "oh", cat, repr(e)))
                    continue
                if got == obs:
                    results.append(CompareResult("match", "oh", cat))
                elif not in_cas:
                    results.append(
                        CompareResult(
                            "unverifiable",
                            "oh",
                            cat,
                            "file_absent_from_base_cas",
                        )
                    )
                else:
                    results.append(
                        CompareResult(
                            "mismatch",
                            "oh",
                            cat,
                            f"len_got={len(got)} len_obs={len(obs)}",
                        )
                    )
            elif sub == "create":
                text = str(a.get("file_text") or a.get("content") or "")
                elig = classify_editor_op("create", path, file_text=text)
                # Apply to CAS for state even if not admitted
                rel = oh_rel_from_guest(path, guest_prefix)
                gkey = path[len("/workspace/") :] if path.startswith("/workspace/") else path
                if elig.eligible:
                    try:
                        # create must not pre-exist
                        for k in {rel, gkey}:
                            if cas.get_meta(k) is not None:
                                # already exists — still apply overwrite for state? ACI errors
                                pass
                        r = run_editor(
                            cas, EditorOp("create", path, {"file_text": text})
                        )
                        got = r.stdout.decode("utf-8", "surrogateescape")
                        # also mirror rel
                        if cas.get_meta(gkey) is not None:
                            cas.write_file(rel, cas.read_bytes(gkey))
                        if got == obs:
                            results.append(CompareResult("match", "oh", cat))
                        else:
                            results.append(
                                CompareResult(
                                    "mismatch",
                                    "oh",
                                    cat,
                                    f"got={got[:80]!r} obs={obs[:80]!r}",
                                )
                            )
                    except Exception as e:
                        results.append(CompareResult("error", "oh", cat, repr(e)))
                else:
                    cas.write_file(rel, text.encode("utf-8"))
                    cas.write_file(gkey, text.encode("utf-8"))
                    results.append(CompareResult("skip_not_admitted", "oh", cat))
            elif sub in ("str_replace", "insert"):
                if sub == "str_replace":
                    old = str(a.get("old_str") or "")
                    new = str(a.get("new_str") or "")
                    elig = classify_editor_op(
                        "str_replace", path, old_str=old, new_str=new
                    )
                    op = EditorOp(
                        "str_replace", path, {"old_str": old, "new_str": new}
                    )
                else:
                    il = int(a.get("insert_line") or 0)
                    new = str(a.get("new_str") or "")
                    elig = classify_editor_op(
                        "insert", path, insert_line=il, new_str=new
                    )
                    op = EditorOp(
                        "insert", path, {"insert_line": il, "new_str": new}
                    )
                if elig.eligible:
                    try:
                        r = run_editor(cas, op)
                        got = r.stdout.decode("utf-8", "surrogateescape")
                        rel = oh_rel_from_guest(path, guest_prefix)
                        gkey = (
                            path[len("/workspace/") :]
                            if path.startswith("/workspace/")
                            else path
                        )
                        if cas.get_meta(gkey) is not None:
                            cas.write_file(rel, cas.read_bytes(gkey))
                        if got == obs:
                            results.append(CompareResult("match", "oh", cat))
                        else:
                            results.append(
                                CompareResult(
                                    "mismatch",
                                    "oh",
                                    cat,
                                    f"len_got={len(got)} len_obs={len(obs)}",
                                )
                            )
                    except LightPathReject as e:
                        results.append(CompareResult("mismatch", "oh", cat, f"reject:{e}"))
                    except Exception as e:
                        results.append(CompareResult("error", "oh", cat, repr(e)))
                else:
                    # still try to apply mutation for state continuity
                    rel = oh_rel_from_guest(path, guest_prefix)
                    gkey = (
                        path[len("/workspace/") :]
                        if path.startswith("/workspace/")
                        else path
                    )
                    for key in {rel, gkey}:
                        if cas.get_meta(key) is None:
                            continue
                        txt = cas.read_bytes(key).decode("utf-8", "surrogateescape")
                        if sub == "str_replace":
                            old = str(a.get("old_str") or "")
                            new = str(a.get("new_str") or "")
                            if old in txt:
                                cas.write_file(
                                    key, txt.replace(old, new, 1).encode("utf-8")
                                )
                    results.append(CompareResult("skip_not_admitted", "oh", cat))
            else:
                results.append(CompareResult("skip_not_admitted", "oh", cat, sub))
    return results, not state_known


_ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
_SWE_R = re.compile(
    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file)\b"
)
_SWE_W = re.compile(r"^\s*(edit|create|insert|append)\b")
_SWE_META = re.compile(r"^\s*(think|submit|exit|finish)\b")


def detect_swe_root_display(traj: list) -> str:
    """Infer guest root from first [File: ...] header."""
    for m in traj:
        if not isinstance(m, dict):
            continue
        if m.get("role") not in ("user", "tool", "human"):
            continue
        text = _tool_content(m)
        mm = re.search(r"\[File: (/[^ ]+)/", text)
        if mm:
            # file abs path — root is first path component's parent? 
            # e.g. /lexicon/lexicon/providers/x.py → often cwd /lexicon
            pass
        mm = re.search(r"\(Current directory: ([^)]+)\)", text)
        if mm:
            return mm.group(1).rstrip("/")
    return "/workspace"


def replay_swe_run(
    traj: list,
    cas: WorkspaceCAS,
    root_display: str,
    max_compares: Optional[int] = None,
) -> Tuple[List[CompareResult], bool]:
    results: List[CompareResult] = []
    state = SweEditorState(root_display=root_display, cwd="")
    last_cmd: Optional[str] = None
    state_known = True
    for m in traj:
        if not state_known:
            break
        if max_compares is not None and sum(
            1 for r in results if r.status in ("match", "mismatch")
        ) >= max_compares:
            break
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = _tool_content(m)
        if role == "ai":
            acts = _ACT.findall(text)
            last_cmd = acts[-1].strip() if acts else None
            continue
        if last_cmd is None or role not in ("user", "tool", "human"):
            continue
        cmd = last_cmd
        last_cmd = None
        if _SWE_META.match(cmd):
            continue
        obs_raw = text
        obs = strip_swe_footer(obs_raw)
        if obs.strip() == SWE_EMPTY_TMPL:
            obs = ""

        if _SWE_R.match(cmd) or _SWE_W.match(cmd):
            head = cmd.strip().split(None, 1)[0]
            cat = f"swe_{head}"
            ok, detail = classify_swe_editor(cmd, state=state)
            if not ok:
                # Still apply create/edit for state if we can safely? 
                # edit on .py must not be applied via lightpath; but for state
                # continuity after reject, mark unverifiable if it would mutate.
                if head in ("edit", "create", "insert", "append"):
                    # mutation that we refuse to emulate → subsequent state unknown
                    if head == "edit" and state.current_file and state.current_file.endswith(".py"):
                        state_known = False
                        results.append(
                            CompareResult("unverifiable", "swe", cat, "py_edit_heavy")
                        )
                        break
                    if head == "create":
                        # try to apply create via runtime even... classify rejects?
                        # create is usually admitted
                        pass
                results.append(
                    CompareResult("skip_not_admitted", "swe", cat, detail)
                )
                # For create that somehow not admitted — stop if mutates
                if head in ("edit", "insert", "append"):
                    state_known = False
                    results.append(
                        CompareResult("unverifiable", "swe", cat, "mutator_not_admitted")
                    )
                    break
                continue
            try:
                r = run_swe_editor(cas, state, cmd)
                got = r.stdout.decode("utf-8", "surrogateescape")
            except LightPathReject as e:
                results.append(CompareResult("mismatch", "swe", cat, f"reject:{e}"))
                continue
            except Exception as e:
                results.append(CompareResult("error", "swe", cat, repr(e)))
                continue
            if got == obs:
                results.append(CompareResult("match", "swe", cat))
            elif (
                head in ("open", "create")
                and got.startswith("File ")
                and " not found" in got
                and obs.lstrip().startswith("[File:")
            ):
                # Path exists in sandbox GT but not in base-commit CAS /
                # reconstructed cwd — not a lightpath format bug.
                results.append(
                    CompareResult(
                        "unverifiable",
                        "swe",
                        cat,
                        "file_absent_from_reconstructed_cas",
                    )
                )
            else:
                results.append(
                    CompareResult(
                        "mismatch",
                        "swe",
                        cat,
                        f"len_got={len(got)} len_obs={len(obs)}",
                    )
                )
            continue

        # bash
        if bash_may_mutate(cmd):
            state_known = False
            results.append(
                CompareResult("unverifiable", "swe", "bash_mutate", cmd[:120])
            )
            break
        # reconstructable cd
        cd_arg = parse_cd(cmd)
        if cd_arg is not None:
            if cd_arg.startswith("/"):
                # absolute guest path — map to cwd relative to root_display
                if cd_arg == root_display or cd_arg == root_display + "/":
                    state.cwd = ""
                elif cd_arg.startswith(root_display + "/"):
                    state.cwd = cd_arg[len(root_display) + 1 :]
                else:
                    state.cwd = cd_arg.lstrip("/")
            else:
                # relative
                if cd_arg in (".", ""):
                    pass
                elif cd_arg == "..":
                    parts = state.cwd.split("/") if state.cwd else []
                    state.cwd = "/".join(parts[:-1]) if parts else ""
                else:
                    state.cwd = (
                        f"{state.cwd}/{cd_arg}".strip("/") if state.cwd else cd_arg
                    )
        continue

    return results, not state_known
