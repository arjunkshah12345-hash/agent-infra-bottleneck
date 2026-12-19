"""SWE-agent v0.7.0 windowed editor (bash ``defaults.sh`` / ``search.sh``).

Proven against ``SWE-agent/SWE-agent`` tag ``v0.7.0`` command scripts and
``nebius/SWE-agent-trajectories`` observations (CURRENT_LINE centers the
window; ``create`` writes a single newline; status line uses realpath).

Only commands whose stdout we can reproduce exactly are admitted. ``edit``
on ``*.py`` is fail-closed (flake8 / ``_split_string`` environment-dependent).
``find_file`` is fail-closed (``find`` readdir order is host-dependent).
"""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .cas import WorkspaceCAS, _norm_path
from .classify import RejectReason
from .interp import LightPathReject, RunResult, _resolve_ws


WINDOW_DEFAULT = 100
OVERLAP_DEFAULT = 2


@dataclass
class SweEditorState:
    """Mutable editor session (mirrors CURRENT_FILE / CURRENT_LINE / WINDOW)."""

    current_file: Optional[str] = None  # workspace-relative CAS path
    display_path: Optional[str] = None  # realpath-like guest path for status
    current_line: int = 0  # 1-based center line (bash CURRENT_LINE)
    window: int = WINDOW_DEFAULT
    overlap: int = OVERLAP_DEFAULT
    scroll_count: int = 0
    last_action: str = ""
    cwd: str = ""  # workspace-relative cwd for relative opens
    root_display: str = "/workspace"  # guest mount prefix for realpath


_SWE_HEAD = re.compile(
    r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file|"
    r"edit|create)\b"
)


def is_swe_editor_command(cmd: str) -> bool:
    return bool(_SWE_HEAD.match(cmd or ""))


def _guest_realpath(state: SweEditorState, rel: str) -> str:
    """Guest-visible absolute path (``realpath`` under the tip mount)."""
    rel = rel.lstrip("/")
    if not rel:
        return state.root_display
    return f"{state.root_display.rstrip('/')}/{rel}"


def _lines_of(data: bytes) -> List[str]:
    """Match ``awk 'END {print NR}'`` / ``mapfile`` line array.

    Empty file → []. A file that is only ``\\n`` → ``['']`` (1 line).
    Trailing incomplete line without ``\\n`` still counts (awk NR).
    """
    if not data:
        return []
    text = data.decode("utf-8", errors="surrogateescape")
    if text.endswith("\n"):
        return text[:-1].split("\n")
    return text.split("\n")


def _print_window(state: SweEditorState, cas: WorkspaceCAS) -> str:
    """Reproduce ``_print`` from v0.7.0 ``defaults.sh``."""
    assert state.current_file is not None
    data = cas.read_bytes(state.current_file)
    lines = _lines_of(data)
    total = len(lines)
    disp = state.display_path or _guest_realpath(state, state.current_file)
    out: List[str] = [f"[File: {disp} ({total} lines total)]"]
    if total == 0:
        return "\n".join(out) + "\n"
    cur = state.current_line
    win = state.window
    half = win / 2.0
    lines_above = max(0, math.floor(cur - half))
    lines_below = max(0, int(round(total - cur - half)))
    if lines_above > 0:
        out.append(f"({lines_above} more lines above)")
    # head -n max(CURRENT_LINE + WINDOW/2, WINDOW/2); tail -n WINDOW
    head_n = max(math.floor(cur + half), math.floor(half))
    # 1-based line numbers like ``grep -n``
    numbered = [f"{i + 1}:{lines[i]}" for i in range(total)]
    chunk = numbered[:head_n][-win:]
    out.extend(chunk)
    if lines_below > 0:
        out.append(f"({lines_below} more lines below)")
    return "\n".join(out) + "\n"


def _constrain_line(state: SweEditorState, total: int) -> None:
    """Reproduce ``_constrain_line``."""
    if total <= 0:
        state.current_line = 0
        return
    half = math.floor(state.window / 2)
    state.current_line = min(state.current_line, total - half)
    state.current_line = max(state.current_line, half)
    # bash then floors via integer exports; keep int
    state.current_line = int(state.current_line)


def _scroll_warning(state: SweEditorState) -> str:
    if state.last_action not in ("scroll_up", "scroll_down"):
        state.scroll_count = 0
    state.scroll_count += 1
    if state.scroll_count >= 3:
        return (
            "\nWARNING: Scrolling many times in a row is very inefficient.\n"
            "If you know what you are looking for, use `search_file` instead.\n\n"
        )
    return ""


def _parse_swe_argv(cmd: str) -> List[str]:
    """Tokenize a SWE editor invocation; keep multiline ``edit`` body intact."""
    s = cmd.strip("\n")
    if s.startswith("edit"):
        # edit START:END\nbody...  (optional end_of_edit terminator)
        first, _, rest = s.partition("\n")
        toks = shlex.split(first, posix=True)
        if rest:
            body = rest
            if body.endswith("\nend_of_edit"):
                body = body[: -len("\nend_of_edit")]
            elif body.endswith("end_of_edit"):
                body = body[: -len("end_of_edit")]
            if body.endswith("\n"):
                # mapfile-style: final newline does not add an extra empty elem
                # when reading lines for replacement — keep as text with newlines
                pass
            toks.append(body)
        return toks
    return shlex.split(s, posix=True)


def classify_swe_editor(
    cmd: str,
    state: Optional[SweEditorState] = None,
) -> Tuple[bool, str]:
    """Return (admitted, detail). Fail closed on unproven verbs.

    Admission must equal runtime acceptance: ``edit`` on ``*.py`` is rejected
    because flake8 linting is environment-dependent. Without session state we
    cannot know the open file, so ``edit`` is fail-closed (any doubt → heavy).
    """
    if not is_swe_editor_command(cmd):
        return False, "not swe editor"
    try:
        argv = _parse_swe_argv(cmd)
    except ValueError as e:
        return False, f"parse: {e}"
    if not argv:
        return False, "empty"
    head = argv[0]
    if head == "find_file":
        return False, "find_file readdir order unproven"
    if head == "edit":
        # r5 trajectory GT: even non-py edits diverge at scale (linting scripts,
        # CURRENT_LINE quirks). Fail closed entirely — admission == runtime.
        return False, "edit fidelity unproven vs trajectory GT (flake8/lint)"
    if head in ("open", "create"):
        if len(argv) < 2:
            return False, f"{head} needs path"
        return True, head
    if head in ("goto",):
        if len(argv) != 2 or not argv[1].isdigit():
            return False, "goto needs one line"
        return True, head
    if head in ("scroll_up", "scroll_down"):
        # r5 fidelity vs trajectory GT: scroll windows diverge under real
        # CURRENT_LINE drift / jq float paths — fail closed until proven.
        return False, "scroll fidelity unproven vs trajectory GT"
    if head == "search_file":
        # r5: metacharacters reject at runtime; dir order / -H format also
        # unproven at scale vs trajectory GT — fail closed.
        return False, "search_file fidelity unproven vs trajectory GT"
    if head == "search_dir":
        return False, "search_dir fidelity unproven vs trajectory GT"
    return False, f"unsupported {head}"


def run_swe_editor(
    cas: WorkspaceCAS,
    state: SweEditorState,
    cmd: str,
) -> RunResult:
    """Execute one SWE-agent editor command against CAS + session state."""
    ok, detail = classify_swe_editor(cmd, state=state)
    if not ok:
        raise LightPathReject(RejectReason.EDITOR_UNSUPPORTED, detail)
    argv = _parse_swe_argv(cmd)
    head = argv[0]

    if head == "open":
        return _cmd_open(cas, state, argv)
    if head == "goto":
        return _cmd_goto(cas, state, argv)
    if head == "scroll_up":
        return _cmd_scroll(cas, state, -1)
    if head == "scroll_down":
        return _cmd_scroll(cas, state, +1)
    if head == "create":
        return _cmd_create(cas, state, argv)
    if head == "search_file":
        return _cmd_search_file(cas, state, argv)
    if head == "search_dir":
        return _cmd_search_dir(cas, state, argv)
    if head == "edit":
        return _cmd_edit(cas, state, argv)
    raise LightPathReject(RejectReason.EDITOR_UNSUPPORTED, head)


def _resolve_open_path(cas: WorkspaceCAS, state: SweEditorState, path: str) -> Tuple[str, Optional[str]]:
    """Return (cas_rel, error_message)."""
    try:
        rel = _resolve_ws(cas, state.cwd, path)
    except ValueError:
        return "", f"File {path} not found\n"
    meta = cas.get_meta(rel)
    if meta is None:
        return "", f"File {path} not found\n"
    if meta.is_dir:
        return "", (
            f"Error: {path} is a directory. You can only open files. "
            f"Use cd or ls to navigate directories.\n"
        )
    return rel, None


def _cmd_open(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if len(argv) < 2:
        return RunResult(b'Usage: open "<file>"\n', b"", 0)
    path = argv[1]
    line_arg = argv[2] if len(argv) > 2 else None
    rel, err = _resolve_open_path(cas, state, path)
    if err:
        return RunResult(err.encode(), b"", 0)
    data = cas.read_bytes(rel)
    lines = _lines_of(data)
    total = len(lines)
    win = state.window
    if line_arg is not None:
        if not re.fullmatch(r"[0-9]+", line_arg):
            return RunResult(
                b'Usage: open "<file>" [<line_number>]\nError: <line_number> must be a number\n',
                b"",
                0,
            )
        n = int(line_arg)
        warn = ""
        if total > 0 and n > total:
            warn = (
                f"Warning: <line_number> ({n}) is greater than the number of lines "
                f"in the file ({total})\n"
                f"Warning: Setting <line_number> to {total}\n"
            )
            line_number = total
        elif n < 1:
            warn = (
                f"Warning: <line_number> ({n}) is less than 1\n"
                "Warning: Setting <line_number> to 1\n"
            )
            line_number = 1
        else:
            offset = math.floor(win / 6)
            line_number = max(math.floor(n + win / 2 - offset), 1)
        state.current_file = rel
        state.display_path = _guest_realpath(state, rel)
        state.current_line = int(line_number)
        _constrain_line(state, total)
        state.last_action = "open"
        state.scroll_count = 0
        return RunResult((warn + _print_window(state, cas)).encode(), b"", 0)
    # default: CURRENT_LINE = WINDOW/2
    state.current_file = rel
    state.display_path = _guest_realpath(state, rel)
    state.current_line = math.floor(win / 2) if total else 0
    _constrain_line(state, total)
    state.last_action = "open"
    state.scroll_count = 0
    return RunResult(_print_window(state, cas).encode(), b"", 0)


def _cmd_goto(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if state.current_file is None:
        return RunResult(b"No file open. Use the open command first.\n", b"", 0)
    if len(argv) > 2:
        return RunResult(b"goto allows only one line number at a time.\n", b"", 0)
    if len(argv) < 2:
        return RunResult(b"Usage: goto <line>\n", b"", 0)
    if not re.fullmatch(r"[0-9]+", argv[1]):
        return RunResult(
            b"Usage: goto <line>\nError: <line> must be a number\n", b"", 0
        )
    n = int(argv[1])
    data = cas.read_bytes(state.current_file)
    total = len(_lines_of(data))
    if n > total:
        return RunResult(
            f"Error: <line> must be less than or equal to {total}\n".encode(), b"", 0
        )
    offset = math.floor(state.window / 6)
    state.current_line = max(math.floor(n + state.window / 2 - offset), 1)
    _constrain_line(state, total)
    state.last_action = "goto"
    state.scroll_count = 0
    return RunResult(_print_window(state, cas).encode(), b"", 0)


def _cmd_scroll(cas: WorkspaceCAS, state: SweEditorState, direction: int) -> RunResult:
    if state.current_file is None:
        return RunResult(b"No file open. Use the open command first.\n", b"", 0)
    data = cas.read_bytes(state.current_file)
    total = len(_lines_of(data))
    delta = state.window - state.overlap
    if direction > 0:
        state.current_line = state.current_line + delta
        action = "scroll_down"
    else:
        state.current_line = state.current_line - delta
        action = "scroll_up"
    _constrain_line(state, total)
    warn = _scroll_warning(state)
    state.last_action = action
    return RunResult((_print_window(state, cas) + warn).encode(), b"", 0)


def _cmd_create(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if len(argv) < 2:
        return RunResult(b"Usage: create <filename>\n", b"", 0)
    path = argv[1]
    try:
        rel = _resolve_ws(cas, state.cwd, path)
    except ValueError:
        return RunResult(f"Error: File '{path}' already exists.\n".encode(), b"", 0)
    if cas.get_meta(rel) is not None:
        # exists → print error then open (bash create)
        msg = f"Error: File '{path}' already exists.\n"
        open_res = _cmd_open(cas, state, ["open", path])
        return RunResult(msg.encode() + open_res.stdout, open_res.stderr, open_res.exit_code)
    # printf "\n" > file  → single empty line
    parent = "/".join(rel.split("/")[:-1])
    if parent:
        # ensure parent dirs exist in CAS
        parts = parent.split("/")
        acc = []
        for p in parts:
            acc.append(p)
            d = "/".join(acc)
            if cas.get_meta(d) is None:
                cas.mkdir(d)
    cas.write_file(rel, b"\n")
    return _cmd_open(cas, state, ["open", path])


def _cmd_search_file(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if len(argv) < 2:
        return RunResult(b"Usage: search_file <search_term> [<file>]\n", b"", 0)
    term = argv[1]
    if len(argv) >= 3:
        path = argv[2]
        try:
            rel = _resolve_ws(cas, state.cwd, path)
        except ValueError:
            return RunResult(
                (
                    "Usage: search_file <search_term> [<file>]\n"
                    f"Error: File name {path} not found. Please provide a valid file name.\n"
                ).encode(),
                b"",
                0,
            )
        meta = cas.get_meta(rel)
        if meta is None or meta.is_dir:
            return RunResult(
                (
                    "Usage: search_file <search_term> [<file>]\n"
                    f"Error: File name {path} not found. Please provide a valid file name.\n"
                ).encode(),
                b"",
                0,
            )
    else:
        if state.current_file is None:
            return RunResult(b"No file open. Use the open command first.\n", b"", 0)
        rel = state.current_file
    disp = _guest_realpath(state, rel)
    data = cas.read_bytes(rel)
    lines = _lines_of(data)
    # grep -nH -- fixed-string style (basic BRE; treat as fixed for safety if
    # metacharacters present → fail closed)
    if re.search(r"[.\\[^$*]", term):
        raise LightPathReject(
            RejectReason.EDITOR_UNSUPPORTED,
            "search_file pattern metacharacters unproven",
        )
    hits: List[int] = []
    for i, line in enumerate(lines, 1):
        if term in line:
            hits.append(i)
    if not hits:
        return RunResult(
            f'No matches found for "{term}" in {disp}\n'.encode(), b"", 0
        )
    # unique line numbers sorted
    uniq = sorted(set(hits))
    out = [f'Found {len(hits)} matches for "{term}" in {disp}:']
    for ln in uniq:
        out.append(f"Line {ln}:{lines[ln - 1]}")
    out.append(f'End of matches for "{term}" in {disp}')
    return RunResult(("\n".join(out) + "\n").encode(), b"", 0)


def _cmd_search_dir(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if len(argv) == 2:
        term, dir_arg = argv[1], "."
    elif len(argv) == 3:
        term, dir_arg = argv[1], argv[2]
    else:
        return RunResult(b"Usage: search_dir <search_term> [<dir>]\n", b"", 0)
    if re.search(r"[.\\[^$*]", term):
        raise LightPathReject(
            RejectReason.EDITOR_UNSUPPORTED,
            "search_dir pattern metacharacters unproven",
        )
    try:
        root = _resolve_ws(cas, state.cwd, dir_arg)
    except ValueError:
        return RunResult(f"Directory {dir_arg} not found\n".encode(), b"", 0)
    meta = cas.get_meta(root) if root else type("M", (), {"is_dir": True})()
    if meta is None or not getattr(meta, "is_dir", False):
        # root "" is workspace root dir
        if root != "":
            return RunResult(f"Directory {dir_arg} not found\n".encode(), b"", 0)
    disp_root = _guest_realpath(state, root) if root else state.root_display
    # Count matches per file; sort by path (matches bash sort | uniq -c order
    # after counting — we aggregate then sort paths).
    per_file: dict = {}
    prefix = root + "/" if root else ""
    for fpath, fmeta in cas.walk_files_cofs():
        if fmeta.symlink_target is not None:
            continue
        if root and not (fpath == root or fpath.startswith(prefix)):
            continue
        # ! -path '*/.*' — skip any path component starting with .
        if any(part.startswith(".") for part in fpath.split("/")):
            continue
        try:
            data = cas.read_bytes(fpath)
        except Exception:
            continue
        if b"\x00" in data:
            continue  # grep -I skips binary
        n = 0
        for line in _lines_of(data):
            if term in line:
                n += 1
        if n:
            per_file[fpath] = n
    if not per_file:
        return RunResult(
            f'No matches found for "{term}" in {disp_root}\n'.encode(), b"", 0
        )
    if len(per_file) > 100:
        return RunResult(
            (
                f'More than {len(per_file)} files matched for "{term}" in '
                f"{disp_root}. Please narrow your search.\n"
            ).encode(),
            b"",
            0,
        )
    total_matches = sum(per_file.values())
    out = [f'Found {total_matches} matches for "{term}" in {disp_root}:']
    for fpath in sorted(per_file.keys()):
        g = _guest_realpath(state, fpath)
        out.append(f"{g} ({per_file[fpath]} matches)")
    out.append(f'End of matches for "{term}" in {disp_root}')
    return RunResult(("\n".join(out) + "\n").encode(), b"", 0)


def _cmd_edit(cas: WorkspaceCAS, state: SweEditorState, argv: Sequence[str]) -> RunResult:
    if state.current_file is None:
        return RunResult(
            b"No file open. Use the `open` command first.\n", b"", 0
        )
    if state.current_file.endswith(".py"):
        raise LightPathReject(
            RejectReason.EDITOR_UNSUPPORTED,
            "edit on .py depends on flake8; fail-closed",
        )
    if len(argv) < 2 or not re.fullmatch(r"\d+:\d+", argv[1]):
        return RunResult(b"Usage: edit <start_line>:<end_line>\n", b"", 0)
    a, b = argv[1].split(":")
    start_line = int(a)  # 1-based inclusive
    end_line = int(b)
    body = argv[2] if len(argv) > 2 else ""
    # replacement lines as mapfile would read from stdin until EOF
    if body == "":
        replacement: List[str] = []
    else:
        # bash `while read` drops the final incomplete line's missing newline
        # but keeps empty lines; use splitlines which drops trailing empty after \n
        if body.endswith("\n"):
            replacement = body[:-1].split("\n") if body != "\n" else [""]
        else:
            replacement = body.split("\n")
    data = cas.read_bytes(state.current_file)
    lines = _lines_of(data)
    # bash: start_line=$((start_line - 1)); end_line stays 1-based exclusive end
    # new_lines = lines[0:start) + replacement + lines[end:]
    start0 = start_line - 1
    new_lines = lines[:start0] + replacement + lines[end_line:]
    new_text = "\n".join(new_lines) + ("\n" if new_lines else "")
    cas.write_file(state.current_file, new_text.encode("utf-8", errors="surrogateescape"))
    state.current_line = start0  # export CURRENT_LINE=$start_line (0-based? bash sets to start0)
    # In edit_linting.sh success path: export CURRENT_LINE=$start_line  (already 0-based adjusted!)
    # then _constrain_line; _print; success message
    # Wait: start_line was decremented to 0-based, then CURRENT_LINE=$start_line (0-based value!).
    # But CURRENT_LINE is normally 1-based center! This looks like a bash bug that still "works"
    # because _constrain_line clamps to half_window minimum (50).
    # Match the script literally:
    state.current_line = start0
    total = len(_lines_of(cas.read_bytes(state.current_file)))
    _constrain_line(state, total)
    state.last_action = "edit"
    msg = _print_window(state, cas)
    msg += (
        "File updated. Please review the changes and make sure they are correct "
        "(correct indentation, no duplicate lines, etc). Edit the file again if necessary.\n"
    )
    return RunResult(msg.encode(), b"", 0)
