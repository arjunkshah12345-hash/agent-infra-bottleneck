"""Host-side interpreter for eligible light commands over a WorkspaceCAS view.

No subprocess, no host binaries. Aims for GNU coreutils output formats.
Under the CoFS contract (notes/ic3_cofs_design.md), find/grep -r walk the
CAS canonical readdir order; ls -l formats from CAS metadata + SurfaceContract.
"""

from __future__ import annotations

import fnmatch
import os
import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from .cas import WorkspaceCAS, _norm_path
from .classify import (
    ArgvCmd,
    EditorOp,
    Eligibility,
    MAX_LIGHT_READ_BYTES,
    Pipeline,
    RejectReason,
    _grep_pattern_to_re,
    classify,
    classify_editor_op,
    parse_grep_argv,
)
from .surface import (
    DEFAULT_SURFACE,
    SurfaceContract,
    format_ls_long_line,
)


class LightPathReject(Exception):
    """Runtime fail-closed: promote to heavy path; do not return a guess."""

    def __init__(self, reason: RejectReason, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


@dataclass
class RunResult:
    stdout: bytes
    stderr: bytes
    exit_code: int


def _err_msg(prog: str, path: str, msg: str = "No such file or directory") -> bytes:
    """GNU coreutils-ish diagnostics (exact strings matter for differentials)."""
    if prog in ("head", "tail"):
        if msg == "No such file or directory":
            return f"{prog}: cannot open '{path}' for reading: No such file or directory\n".encode()
        if msg == "Is a directory":
            return f"{prog}: error reading '{path}': Is a directory\n".encode()
    if prog == "sed" and msg == "No such file or directory":
        return f"sed: can't read {path}: No such file or directory\n".encode()
    if prog == "ls" and msg == "No such file or directory":
        return f"ls: cannot access '{path}': No such file or directory\n".encode()
    # cat, grep, wc, ...
    return f"{prog}: {path}: {msg}\n".encode()


def _resolve_ws(cas: WorkspaceCAS, cwd: str, path: str) -> str:
    """Resolve path relative to cwd within workspace; raise ValueError on escape.

    Absolute paths are admitted only under ``/workspace``. Anything else fails
    closed (no host-relative strip that could diverge from GNU or confuse the
    trust boundary).
    """
    if path == "-":
        return "-"
    if path.startswith("/"):
        if path == "/workspace" or path.startswith("/workspace/"):
            rel = path[len("/workspace") :].lstrip("/")
            return _norm_path(rel) if rel else ""
        raise ValueError(f"absolute path outside workspace: {path!r}")
    base = cwd if cwd not in ("", ".") else ""
    joined = str(PurePosixPath(base) / path) if base else path
    return _norm_path(joined)


def _read_text_file(
    cas: WorkspaceCAS,
    path: str,
    prog: str,
    display: Optional[str] = None,
) -> Tuple[Optional[bytes], Optional[bytes], int]:
    """Read a CAS file. ``display`` is the argv path used in diagnostics."""
    dpath = display if display is not None else path
    try:
        meta = cas.get_meta(path)
    except ValueError:
        return None, _err_msg(prog, dpath, "No such file or directory"), 1
    if meta is None:
        return None, _err_msg(prog, dpath, "No such file or directory"), 1
    if meta.is_dir:
        return None, _err_msg(prog, dpath, "Is a directory"), 1
    # Size budget before loading blob into host memory (symlink size is the
    # target string; follow and re-check via read path).
    if meta.symlink_target is None and meta.size > MAX_LIGHT_READ_BYTES:
        raise LightPathReject(
            RejectReason.BINARY_OR_HUGE,
            f"{path} size {meta.size} > {MAX_LIGHT_READ_BYTES}",
        )
    try:
        data = cas.read_bytes(path)
    except PermissionError:
        return None, _err_msg(prog, dpath, "Permission denied"), 1
    except FileNotFoundError:
        return None, _err_msg(prog, dpath, "No such file or directory"), 1
    except IsADirectoryError:
        return None, _err_msg(prog, dpath, "Is a directory"), 1
    except OSError as e:
        # Symlink cycle / too many levels — GNU-like diagnostic, nonzero.
        return None, f"{prog}: {dpath}: {e}\n".encode(), 1
    if len(data) > MAX_LIGHT_READ_BYTES:
        raise LightPathReject(
            RejectReason.BINARY_OR_HUGE,
            f"{path} read {len(data)} > {MAX_LIGHT_READ_BYTES}",
        )
    return data, None, 0


# ----- individual commands ------------------------------------------------


def _cmd_cat(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    files = list(argv[1:]) or ["-"]
    out = bytearray()
    err = bytearray()
    code = 0
    for f in files:
        if f == "-":
            out.extend(stdin)
            continue
        try:
            p = _resolve_ws(cas, cwd, f)
        except ValueError:
            err.extend(_err_msg("cat", f, "No such file or directory"))
            code = 1
            continue
        data, e, c = _read_text_file(cas, p, "cat")
        if e:
            err.extend(e)
            code = 1
            continue
        assert data is not None
        out.extend(data)
    return RunResult(bytes(out), bytes(err), code)


def _parse_n(argv: Sequence[str], default: int = 10) -> Tuple[int, bool, List[str]]:
    """Parse head/tail -n. Returns (n, from_start, files).

    GNU ``tail -n +K`` starts at line K (from_start=True, n=K).
    ``tail -n K`` / ``tail -n -K`` are last-K semantics (from_start=False).
    ``head -n +K`` is treated as first K (the leading + is just a sign).
    """
    n = default
    from_start = False
    files: List[str] = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "-n":
            raw = argv[i + 1]
            from_start = raw.startswith("+")
            n = int(raw)
            i += 2
            continue
        m = re.fullmatch(r"-n([+-]?\d+)", a)
        if m:
            raw = m.group(1)
            from_start = raw.startswith("+")
            n = int(raw)
            i += 1
            continue
        # GNU obsolete numeric options: head -10 ≡ head -n 10; tail +2 ≡ tail -n +2
        m2 = re.fullmatch(r"-([0-9]+)", a)
        if m2:
            from_start = False
            n = int(m2.group(1))
            i += 1
            continue
        m3 = re.fullmatch(r"\+([0-9]+)", a)
        if m3:
            from_start = True
            n = int(m3.group(1))
            i += 1
            continue
        files.append(a)
        i += 1
    return n, from_start, files


def _cmd_head(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    n, _from_start, files = _parse_n(argv)
    if not files:
        files = ["-"]
    out = bytearray()
    err = bytearray()
    code = 0
    multi = len(files) > 1
    for fi, f in enumerate(files):
        if f == "-":
            data = stdin
        else:
            try:
                p = _resolve_ws(cas, cwd, f)
            except ValueError:
                err.extend(_err_msg("head", f, "No such file or directory"))
                code = 1
                continue
            data, e, c = _read_text_file(cas, p, "head")
            if e:
                err.extend(e)
                code = 1
                continue
            assert data is not None
        if multi:
            if fi:
                out.extend(b"\n")
            out.extend(f"==> {f} <==\n".encode())
        lines = data.splitlines(keepends=True)
        # GNU head -n N: first N lines; negative N = all but last |N|
        # leading + is just a positive sign for head
        if n >= 0:
            chunk = b"".join(lines[:n])
        else:
            end = len(lines) + n
            chunk = b"".join(lines[:end] if end > 0 else [])
        out.extend(chunk)
    return RunResult(bytes(out), bytes(err), code)


def _cmd_tail(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    n, from_start, files = _parse_n(argv)
    if not files:
        files = ["-"]
    out = bytearray()
    err = bytearray()
    code = 0
    multi = len(files) > 1
    for fi, f in enumerate(files):
        if f == "-":
            data = stdin
        else:
            try:
                p = _resolve_ws(cas, cwd, f)
            except ValueError:
                err.extend(_err_msg("tail", f, "No such file or directory"))
                code = 1
                continue
            data, e, c = _read_text_file(cas, p, "tail")
            if e:
                err.extend(e)
                code = 1
                continue
            assert data is not None
        if multi:
            if fi:
                out.extend(b"\n")
            out.extend(f"==> {f} <==\n".encode())
        lines = data.splitlines(keepends=True)
        if from_start:
            # GNU tail -n +K: start at line K (1-based); +0 / +1 → from first line
            k = n  # int('+2') == 2; int('+0') == 0
            if k <= 0:
                start = 0
            else:
                start = k - 1
            chunk = b"".join(lines[start:])
        elif n >= 0:
            chunk = b"".join(lines[-n:] if n else b"")
        else:
            # tail -n -K ≡ last K
            chunk = b"".join(lines[n:] if n else b"")
        out.extend(chunk)
    return RunResult(bytes(out), bytes(err), code)


def _cmd_wc(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    flags = set()
    files: List[str] = []
    for a in argv[1:]:
        if a.startswith("-") and a != "-":
            for ch in a[1:]:
                if ch in "lcw":
                    flags.add(ch)
                else:
                    return RunResult(b"", f"wc: invalid option -- '{ch}'\n".encode(), 1)
        else:
            files.append(a)
    if not flags:
        flags = {"l", "w", "c"}
    if not files:
        files = ["-"]

    def count(data: bytes) -> Tuple[int, int, int]:
        lines = data.count(b"\n")
        # GNU wc words: whitespace-separated
        words = len(data.split())
        chars = len(data)
        return lines, words, chars

    out_lines: List[str] = []
    err = bytearray()
    code = 0
    totals = [0, 0, 0]
    show_name = len(files) > 1 or (files != ["-"] and len(files) >= 1 and files != ["-"])
    # GNU: single file shows name; stdin alone no name
    named = not (len(files) == 1 and files[0] == "-")

    results = []
    for f in files:
        if f == "-":
            data = stdin
            name = ""
        else:
            try:
                p = _resolve_ws(cas, cwd, f)
            except ValueError:
                err.extend(_err_msg("wc", f, "No such file or directory"))
                code = 1
                continue
            data, e, c = _read_text_file(cas, p, "wc", display=f)
            if e:
                err.extend(e)
                code = 1
                continue
            assert data is not None
            name = f
        l, w, c = count(data)
        totals[0] += l
        totals[1] += w
        totals[2] += c
        results.append((l, w, c, name))

    # GNU wc width = max digit length across printed columns (min 1).
    def vals_for(l, w, c):
        out = []
        if "l" in flags:
            out.append(l)
        if "w" in flags:
            out.append(w)
        if "c" in flags:
            out.append(c)
        return out

    width = 1
    for l, w, c, _name in results:
        for v in vals_for(l, w, c):
            width = max(width, len(str(v)))
    if len(results) > 1:
        for v in vals_for(*totals[:3]):
            width = max(width, len(str(v)))

    def fmt(l, w, c, name: str) -> str:
        parts = [f"{v:{width}d}" for v in vals_for(l, w, c)]
        s = " ".join(parts)
        if name:
            return f"{s} {name}"
        return s

    for l, w, c, name in results:
        out_lines.append(fmt(l, w, c, name if named else ""))
    if len(results) > 1:
        out_lines.append(fmt(totals[0], totals[1], totals[2], "total"))
    stdout = ("\n".join(out_lines) + ("\n" if out_lines else "")).encode()
    return RunResult(stdout, bytes(err), code)


def _parse_ls_flags(argv: Sequence[str]) -> Tuple[bool, bool, bool, bool, List[str]]:
    """Return (show_all, long, one_col, dir_order, paths)."""
    show_all = long = False
    one_col = True  # non-TTY contract: always single-column
    dir_order = False  # -U: do not sort
    paths: List[str] = []
    for a in argv[1:]:
        if a == "--":
            continue
        if a.startswith("-") and a != "-":
            chars = a[1:] if not a.startswith("--") else ""
            if a.startswith("--"):
                continue
            for c in chars:
                if c == "a":
                    show_all = True
                elif c == "l":
                    long = True
                elif c == "1":
                    one_col = True
                elif c == "U":
                    dir_order = True
            continue
        paths.append(a)
    return show_all, long, one_col, dir_order, paths


def _cmd_ls(
    cas: WorkspaceCAS,
    cwd: str,
    argv: Sequence[str],
    stdin: bytes,
    *,
    now_ns: Optional[int] = None,
) -> RunResult:
    contract = getattr(cas, "surface", None) or DEFAULT_SURFACE
    show_all, long, _one, dir_order, paths = _parse_ls_flags(argv)
    if not paths:
        paths = ["."]
    out = bytearray()
    err = bytearray()
    code = 0
    multi = len(paths) > 1
    if now_ns is None:
        now_ns = time.time_ns()

    def resolve_names(path_arg: str) -> Optional[Tuple[str, bool, List[str]]]:
        """Return (resolved_path, is_dir, names_or_single_file_label)."""
        try:
            p = _resolve_ws(cas, cwd, path_arg)
        except ValueError:
            err.extend(_err_msg("ls", path_arg, "No such file or directory"))
            return None
        if p == "":
            names = cas.listdir("") if dir_order else cas.listdir_sorted("")
            if show_all:
                names = [".", ".."] + [n for n in names if n not in (".", "..")]
            else:
                names = [n for n in names if not n.startswith(".")]
            return p, True, names
        meta = cas.get_meta(p)
        if meta is None:
            err.extend(_err_msg("ls", path_arg, "No such file or directory"))
            return None
        if meta.is_dir:
            names = cas.listdir(p) if dir_order else cas.listdir_sorted(p)
            if show_all:
                names = [".", ".."] + [n for n in names if n not in (".", "..")]
            else:
                names = [n for n in names if not n.startswith(".")]
            return p, True, names
        # GNU ls -l FILE prints the path operand as given (not basename).
        return p, False, [path_arg]

    def long_lines(dir_path: str, names: List[str], is_dir_listing: bool) -> List[str]:
        rows = []
        for n in names:
            if n == ".":
                if dir_path:
                    meta = cas.get_meta(dir_path)
                else:
                    meta = getattr(cas, "root_meta", None)
                if meta is None:
                    meta = type(
                        "M",
                        (),
                        {
                            "mode": 0o755,
                            "is_dir": True,
                            "symlink_target": None,
                            "nlink": 2,
                            "uid": cas.default_uid,
                            "gid": cas.default_gid,
                            "size": 0,
                            "mtime_ns": 0,
                            "blocks": 0,
                        },
                    )()
                child = dir_path
            elif n == "..":
                if dir_path:
                    parent = str(PurePosixPath(dir_path).parent)
                    if parent == ".":
                        parent = ""
                    meta = (
                        cas.get_meta(parent)
                        if parent
                        else getattr(cas, "root_meta", None)
                    )
                else:
                    meta = getattr(cas, "parent_meta", None)
                if meta is None:
                    meta = type(
                        "M",
                        (),
                        {
                            "mode": 0o755,
                            "is_dir": True,
                            "symlink_target": None,
                            "nlink": 2,
                            "uid": cas.default_uid,
                            "gid": cas.default_gid,
                            "size": 0,
                            "mtime_ns": 0,
                            "blocks": 0,
                        },
                    )()
                child = dir_path
            else:
                child = f"{dir_path}/{n}" if dir_path else n
                meta = cas.get_meta(child)
            if meta is None:
                continue
            rows.append((n, meta))
        # Column widths
        nlink_w = max((len(str(getattr(m, "nlink", 1))) for _, m in rows), default=1)
        size_w = max((len(str(getattr(m, "size", 0))) for _, m in rows), default=1)
        user_w = max(
            (len(contract.user_name(getattr(m, "uid", 1000))) for _, m in rows),
            default=1,
        )
        group_w = max(
            (len(contract.group_name(getattr(m, "gid", 1000))) for _, m in rows),
            default=1,
        )
        lines = []
        for n, m in rows:
            is_lnk = getattr(m, "symlink_target", None) is not None
            is_d = bool(getattr(m, "is_dir", False))
            lines.append(
                format_ls_long_line(
                    mode=int(getattr(m, "mode", 0o644)),
                    is_dir=is_d,
                    is_lnk=is_lnk,
                    nlink=int(getattr(m, "nlink", 1)),
                    uid=int(getattr(m, "uid", 1000)),
                    gid=int(getattr(m, "gid", 1000)),
                    size=int(getattr(m, "size", 0)),
                    mtime_ns=int(getattr(m, "mtime_ns", 0)),
                    name=n,
                    link_target=getattr(m, "symlink_target", None),
                    contract=contract,
                    now_ns=now_ns,
                    size_width=size_w,
                    nlink_width=nlink_w,
                    user_width=user_w,
                    group_width=group_w,
                )
            )
        return lines

    for i, pa in enumerate(paths):
        got = resolve_names(pa)
        if got is None:
            code = 2
            continue
        p, is_d, names = got
        if multi and is_d:
            if i and out and not out.endswith(b"\n"):
                out.extend(b"\n")
            out.extend(f"{pa}:\n".encode())
        if long and is_d:
            # GNU ls total: sum(st_blocks) first (512-byte units), then / 1024.
            # Must accumulate before dividing — per-entry //2 diverges on odds.
            # Include `.` / `..` when present (they contribute to GNU total).
            blocks_512 = 0
            for n in names:
                if n == ".":
                    m = cas.get_meta(p) if p else getattr(cas, "root_meta", None)
                elif n == "..":
                    if p:
                        parent = str(PurePosixPath(p).parent)
                        if parent == ".":
                            parent = ""
                        m = (
                            cas.get_meta(parent)
                            if parent
                            else getattr(cas, "root_meta", None)
                        )
                    else:
                        m = getattr(cas, "parent_meta", None)
                else:
                    child = f"{p}/{n}" if p else n
                    m = cas.get_meta(child)
                if m:
                    b = int(getattr(m, "blocks", 0) or 0)
                    if b:
                        blocks_512 += b
                    else:
                        blocks_512 += (int(getattr(m, "size", 0)) + 511) // 512
            total = blocks_512 // 2
            out.extend(f"total {total}\n".encode())
            for line in long_lines(p, names, True):
                out.extend((line + "\n").encode())
        elif long and not is_d:
            # Single-file long listing: `names` holds the user path operand;
            # format against the resolved CAS path `p`.
            meta = cas.get_meta(p)
            if meta is None:
                code = 2
            else:
                display = names[0] if names else p
                is_lnk = meta.symlink_target is not None
                line = format_ls_long_line(
                    mode=meta.mode,
                    is_dir=False,
                    is_lnk=is_lnk,
                    nlink=meta.nlink,
                    uid=meta.uid,
                    gid=meta.gid,
                    size=meta.size,
                    mtime_ns=meta.mtime_ns,
                    name=display,
                    link_target=meta.symlink_target,
                    contract=contract,
                    now_ns=now_ns,
                )
                out.extend((line + "\n").encode())
        else:
            for n in names:
                if not show_all and n.startswith("."):
                    continue
                out.extend((n + "\n").encode())
        if multi and i < len(paths) - 1:
            out.extend(b"\n")
    return RunResult(bytes(out), bytes(err), code)


def _find_walk(
    cas: WorkspaceCAS,
    root: str,
    *,
    maxdepth: Optional[int],
    predicates: List[Tuple[str, object]],
) -> List[str]:
    """CoFS find: depth-first, CAS canonical readdir order.

    ``predicates`` is an ordered list of (op, arg) where op in
    name|type|path|not_name|not_type|not_path. GNU ``-not PRIM`` only negates
    the next primary; subsequent primaries are ANDed.
    """
    results: List[str] = []

    def rel_depth(p: str) -> int:
        if p == root:
            return 0
        prefix = root + "/" if root else ""
        if root and not (p == root or p.startswith(prefix)):
            return 0
        rest = p[len(prefix) :] if prefix else p
        if not rest:
            return 0
        return rest.count("/") + 1

    def eval_pred(p: str, is_dir: bool, is_lnk: bool) -> bool:
        for op, arg in predicates:
            if op == "type":
                if arg == "f" and (is_dir or is_lnk):
                    return False
                if arg == "d" and not is_dir:
                    return False
                if arg == "l" and not is_lnk:
                    return False
            elif op == "not_type":
                hit = (
                    (arg == "f" and not is_dir and not is_lnk)
                    or (arg == "d" and is_dir)
                    or (arg == "l" and is_lnk)
                )
                if hit:
                    return False
            elif op == "name":
                base = p.split("/")[-1] if p else "."
                if not fnmatch.fnmatch(base, str(arg)):
                    return False
            elif op == "not_name":
                base = p.split("/")[-1] if p else "."
                if fnmatch.fnmatch(base, str(arg)):
                    return False
            elif op == "path":
                disp = p if p else "."
                if not (
                    fnmatch.fnmatch(disp, str(arg))
                    or fnmatch.fnmatch("./" + disp, str(arg))
                ):
                    return False
            elif op == "not_path":
                disp = p if p else "."
                if fnmatch.fnmatch(disp, str(arg)) or fnmatch.fnmatch(
                    "./" + disp, str(arg)
                ):
                    return False
        return True

    stack = [root]
    visited = set()
    while stack:
        p = stack.pop()
        if p in visited:
            continue
        visited.add(p)
        meta = (
            cas.get_meta(p)
            if p
            else type("M", (), {"is_dir": True, "symlink_target": None})()
        )
        if meta is None:
            continue
        is_dir = bool(getattr(meta, "is_dir", False))
        is_lnk = getattr(meta, "symlink_target", None) is not None
        d = rel_depth(p)
        if maxdepth is not None and d > maxdepth:
            continue
        display = p if p else "."
        if eval_pred(p, is_dir, is_lnk):
            results.append(display if display else ".")
        if is_dir and (maxdepth is None or d < maxdepth):
            try:
                kids = cas.listdir(p)  # CoFS order — NOT sorted
            except (FileNotFoundError, NotADirectoryError):
                kids = []
            for k in reversed(kids):
                child = f"{p}/{k}" if p else k
                stack.append(child)
    return results


def _cmd_find(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    paths: List[str] = []
    maxdepth = None
    predicates: List[Tuple[str, object]] = []
    i = 1
    while i < len(argv) and not argv[i].startswith("-"):
        paths.append(argv[i])
        i += 1
    while i < len(argv):
        a = argv[i]
        neg = False
        if a == "-not":
            neg = True
            i += 1
            if i >= len(argv):
                break
            a = argv[i]
        if a == "-name":
            predicates.append(("not_name" if neg else "name", argv[i + 1]))
            i += 2
        elif a == "-type":
            predicates.append(("not_type" if neg else "type", argv[i + 1]))
            i += 2
        elif a == "-maxdepth":
            maxdepth = int(argv[i + 1])
            i += 2
        elif a == "-path":
            predicates.append(("not_path" if neg else "path", argv[i + 1]))
            i += 2
        else:
            paths.append(a)
            i += 1
    if not paths:
        paths = ["."]
    out = bytearray()
    err = bytearray()
    code = 0
    for pa in paths:
        try:
            root = _resolve_ws(cas, cwd, pa)
        except ValueError:
            err.extend(_err_msg("find", pa, "No such file or directory"))
            code = 1
            continue
        if cas.get_meta(root) is None and root != "":
            err.extend(f"find: '{pa}': No such file or directory\n".encode())
            code = 1
            continue
        for p in _find_walk(
            cas,
            root,
            maxdepth=maxdepth,
            predicates=predicates,
        ):
            # GNU find with starting-point `.` prints `./foo` for all non-root hits,
            # including `./.git` (leading-dot names still get the `./` prefix).
            if pa in (".", "./"):
                if not p or p == ".":
                    disp = "."
                elif p.startswith("./"):
                    disp = p
                else:
                    disp = "./" + p
            elif pa.startswith("./") and not p.startswith("."):
                disp = "./" + p
            else:
                disp = p if p else pa
            out.extend((disp + "\n").encode())
    return RunResult(bytes(out), bytes(err), code)


def _cmd_grep(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    parsed, perr = parse_grep_argv(list(argv))
    if perr or parsed is None:
        return RunResult(b"", f"grep: {perr or 'parse error'}\n".encode(), 2)
    patterns = list(parsed.patterns)
    paths = list(parsed.paths)
    fixed = parsed.fixed
    extended = parsed.extended
    ignore = parsed.ignore
    invert = parsed.invert
    count_only = parsed.count_only
    files_with = parsed.files_with
    line_num = parsed.line_num
    recursive = parsed.recursive
    binary_skip = parsed.binary_skip
    includes = list(parsed.includes)
    excludes = list(parsed.excludes)

    flags = re.IGNORECASE if ignore else 0
    cres = []
    for pat in patterns:
        r = _grep_pattern_to_re(pat, fixed, extended)
        if r is None:
            return RunResult(b"", b"grep: invalid pattern\n", 2)
        cres.append(re.compile(r.pattern, r.flags | flags))

    def match_line(line: str) -> bool:
        hit = any(c.search(line) for c in cres)
        return (not hit) if invert else hit

    out = bytearray()
    err = bytearray()
    any_match = False
    had_error = False
    recursive_dir_walk = False

    def consider_file(display: str, data: bytes) -> None:
        nonlocal any_match
        # Detect binary: NUL byte (GNU heuristic)
        is_binary = b"\x00" in data
        if is_binary:
            if binary_skip:
                return
            # Binary-match messaging / which files count as binary still
            # diverged from GNU on r4 residuals — fail closed.
            if any(c.search(data.decode("latin-1", errors="ignore")) for c in cres):
                if not invert:
                    raise LightPathReject(
                        RejectReason.BINARY_OR_HUGE,
                        f"binary match in {display}",
                    )
            return
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            if binary_skip:
                return
            if any(c.search(data.decode("latin-1", errors="ignore")) for c in cres):
                if not invert:
                    raise LightPathReject(
                        RejectReason.BINARY_OR_HUGE,
                        f"binary match in {display}",
                    )
            return
        lines = text.splitlines(keepends=True)
        matched = 0
        # GNU: filename prefix when recursive *directory* walk or multiple paths.
        # ``grep -rn PAT file.py`` prints ``N:line`` without the filename.
        show_name = bool(recursive_dir_walk) or len([p for p in paths if p != "-"]) > 1
        for li, line in enumerate(lines, 1):
            core = line[:-1] if line.endswith("\n") else line
            if match_line(core):
                matched += 1
                any_match = True
                if files_with:
                    out.extend((display + "\n").encode())
                    return
                if count_only:
                    continue
                prefix = ""
                if show_name and display != "(standard input)":
                    prefix = f"{display}:"
                if line_num:
                    prefix += f"{li}:"
                out.extend((prefix + core + "\n").encode())
        if count_only:
            if show_name:
                out.extend(f"{display}:{matched}\n".encode())
            else:
                out.extend(f"{matched}\n".encode())

    def want_file(path: str) -> bool:
        base = path.split("/")[-1]
        if excludes and any(fnmatch.fnmatch(base, g) for g in excludes):
            return False
        if includes:
            return any(fnmatch.fnmatch(base, g) for g in includes)
        return True

    for pa in paths:
        if pa == "-":
            consider_file("(standard input)", stdin)
            continue
        try:
            root = _resolve_ws(cas, cwd, pa)
        except ValueError:
            err.extend(_err_msg("grep", pa, "No such file or directory"))
            had_error = True
            continue
        meta = cas.get_meta(root) if root else type("M", (), {"is_dir": True})()
        if meta is None:
            err.extend(_err_msg("grep", pa, "No such file or directory"))
            had_error = True
            continue
        if getattr(meta, "is_dir", False):
            if not recursive:
                err.extend(f"grep: {pa}: Is a directory\n".encode())
                had_error = True
                continue
            recursive_dir_walk = True
            # CoFS walk order
            for fpath, fmeta in cas.walk_files_cofs():
                prefix = root + "/" if root else ""
                if root and not (fpath == root or fpath.startswith(prefix)):
                    continue
                if fmeta.symlink_target is not None:
                    continue
                if not want_file(fpath):
                    continue
                try:
                    data = cas.read_bytes(fpath)
                except Exception:
                    continue
                # Display path: preserve ./ when searching .
                disp = fpath
                if pa in (".", "./") and fpath:
                    disp = "./" + fpath
                consider_file(disp, data)
        else:
            if not want_file(root):
                continue
            data, e, c = _read_text_file(cas, root, "grep", display=pa)
            if e:
                err.extend(e)
                had_error = True
                continue
            assert data is not None
            consider_file(pa, data)
    # GNU: 0 selected, 1 none, 2 error (error wins even if matches found)
    if had_error:
        code = 2
    elif any_match:
        code = 0
    else:
        code = 1
    return RunResult(bytes(out), bytes(err), code)


def _cmd_sed(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    # sed -n 'A,Bp' [FILE]
    # GNU sed exits 2 when a file operand cannot be read.
    script = argv[2]
    m = re.fullmatch(r"(\d+),(\d+)p", script)
    assert m
    a, b = int(m.group(1)), int(m.group(2))
    files = list(argv[3:]) or ["-"]
    out = bytearray()
    err = bytearray()
    code = 0
    for f in files:
        if f == "-":
            data = stdin
        else:
            try:
                p = _resolve_ws(cas, cwd, f)
            except ValueError:
                err.extend(_err_msg("sed", f, "No such file or directory"))
                code = 2
                continue
            data, e, c = _read_text_file(cas, p, "sed")
            if e:
                err.extend(e)
                code = 2
                continue
            assert data is not None
        lines = data.splitlines(keepends=True)
        for li in range(a, b + 1):
            if 1 <= li <= len(lines):
                out.extend(lines[li - 1])
    return RunResult(bytes(out), bytes(err), code)


def _cmd_pwd(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    # Present as /workspace/<cwd>
    path = "/workspace" if not cwd or cwd == "." else f"/workspace/{cwd}"
    return RunResult((path + "\n").encode(), b"", 0)


def _cmd_echo(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> RunResult:
    # echo args joined by space + newline; no -e
    args = []
    for a in argv[1:]:
        if a == "--":
            continue
        if a == "-E":
            continue
        args.append(a)
    return RunResult((" ".join(args) + "\n").encode(), b"", 0)


def _cmd_cd(cas: WorkspaceCAS, cwd: str, argv: Sequence[str], stdin: bytes) -> Tuple[RunResult, str]:
    target = argv[1]
    try:
        new = _resolve_ws(cas, cwd, target)
    except ValueError:
        return RunResult(b"", _err_msg("bash", target, "No such file or directory"), 1), cwd
    meta = cas.get_meta(new) if new else type("M", (), {"is_dir": True})()
    if new != "" and meta is None:
        return RunResult(b"", f"bash: cd: {target}: No such file or directory\n".encode(), 1), cwd
    if new != "" and not meta.is_dir:
        return RunResult(b"", f"bash: cd: {target}: Not a directory\n".encode(), 1), cwd
    return RunResult(b"", b"", 0), new


_ARGV_HANDLERS = {
    "cat": _cmd_cat,
    "head": _cmd_head,
    "tail": _cmd_tail,
    "wc": _cmd_wc,
    "ls": _cmd_ls,
    "find": _cmd_find,
    "grep": _cmd_grep,
    "sed": _cmd_sed,
    "pwd": _cmd_pwd,
    "echo": _cmd_echo,
}


# ----- editor ops (OpenHands-like) ----------------------------------------


# OpenHands ACI (openhands-aci) editor constants — match tool stdout exactly.
# Source: All-Hands-AI/openhands-aci openhands_aci/editor/{config,results,prompts,editor}.py
_OH_MAX_RESPONSE_LEN_CHAR = 16000
_OH_SNIPPET_CONTEXT_WINDOW = 4
_OH_TEXT_TRUNC_NOTICE = (
    "<response clipped><NOTE>Due to the max output limit, only part of this file "
    "has been shown to you. You should retry this tool after you have searched "
    "inside the file with `grep -n` in order to find the line numbers of what "
    "you are looking for.</NOTE>"
)


def _oh_display_path(path: str) -> str:
    """Guest-visible path string as OHEditor prints it (Path.__str__)."""
    return path


def _oh_maybe_truncate(content: str) -> str:
    if len(content) <= _OH_MAX_RESPONSE_LEN_CHAR:
        return content
    return content[:_OH_MAX_RESPONSE_LEN_CHAR] + _OH_TEXT_TRUNC_NOTICE


def _oh_make_output(snippet_content: str, snippet_description: str, start_line: int = 1) -> str:
    """Match openhands_aci.editor.editor.OHEditor._make_output (text files)."""
    snippet_content = _oh_maybe_truncate(snippet_content)
    numbered = "\n".join(
        f"{i + start_line:6}\t{line}"
        for i, line in enumerate(snippet_content.split("\n"))
    )
    return (
        f"Here's the result of running `cat -n` on {snippet_description}:\n"
        + numbered
        + "\n"
    )


def _editor_ws_rel(path: str) -> str:
    if path.startswith("/workspace"):
        return _norm_path(path[len("/workspace") :].lstrip("/")) if path != "/workspace" else ""
    return _norm_path(path) if path not in ("", ".") else ""


def _editor_view(cas: WorkspaceCAS, path: str, view_range: Optional[Tuple[int, int]] = None) -> RunResult:
    """OpenHands ACI ``str_replace_editor`` view for *files* only.

    Proven format (openhands-aci ``OHEditor._make_output``): header
    ``Here's the result of running `cat -n` on {path}:`` then 6-wide
    line numbers separated by TAB (not ``|``). Directory listings use a
    different ``find``-based format → fail closed.
    """
    try:
        if path.startswith("/") and not (
            path == "/workspace" or path.startswith("/workspace/")
        ):
            raise LightPathReject(
                RejectReason.PATH_ESCAPE, f"absolute path outside workspace: {path}"
            )
        npath = _editor_ws_rel(path)
    except ValueError as e:
        return RunResult(b"", f"ERROR: {e}\n".encode(), 1)
    meta = cas.get_meta(npath) if npath else type("M", (), {"is_dir": True})()
    if meta is None:
        # OH surfaces path errors as observation content (stdout).
        return RunResult(
            f"ERROR:\nThe path {path} does not exist. Please provide a valid path.".encode(),
            b"",
            1,
        )
    if getattr(meta, "is_dir", False) or npath == "":
        raise LightPathReject(
            RejectReason.EDITOR_UNSUPPORTED,
            "editor directory view format unproven; fail-closed",
        )
    try:
        data = cas.read_bytes(npath)
    except OSError as e:
        return RunResult(f"ERROR:\n{e}".encode(), b"", 1)
    except Exception as e:
        return RunResult(f"ERROR:\n{e}".encode(), b"", 1)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return RunResult(
            b"ERROR:\nFile appears to be binary and this file type cannot be read or edited by this tool.",
            b"",
            1,
        )
    lines = text.splitlines(keepends=True)
    num_lines = len(lines)
    disp = _oh_display_path(path)
    if view_range:
        # OH runtime surfaces EditorToolParameterInvalidError as observation
        # content (stdout), not stderr — match logged trajectory bytes.
        def _vr_err(msg: str) -> RunResult:
            return RunResult(f"ERROR:\n{msg}".encode(), b"", 1)

        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            return _vr_err(
                f"Invalid `view_range` parameter: {list(view_range)}. "
                f"It should be a list of two integers."
            )
        start_line, end_line = view_range
        if start_line < 1 or start_line > num_lines:
            return _vr_err(
                f"Invalid `view_range` parameter: {list(view_range)}. "
                f"Its first element `{start_line}` should be within the range of "
                f"lines of the file: {[1, num_lines]}."
            )
        if end_line > num_lines:
            return _vr_err(
                f"Invalid `view_range` parameter: {list(view_range)}. "
                f"Its second element `{end_line}` should be smaller than the "
                f"number of lines in the file: `{num_lines}`."
            )
        if end_line != -1 and end_line < start_line:
            return _vr_err(
                f"Invalid `view_range` parameter: {list(view_range)}. "
                f"Its second element `{end_line}` should be greater than or equal "
                f"to the first element `{start_line}`."
            )
        if end_line == -1:
            end_line = num_lines
        # ACI: join(splitlines()) — no trailing newline in chunk
        chunk = "\n".join(
            (ln[:-1] if ln.endswith("\n") else ln)
            for ln in lines[start_line - 1 : end_line]
        )
        out = _oh_make_output(chunk, disp, start_line)
    else:
        # Full-file path: pass raw content (may include trailing newline → extra empty line)
        out = _oh_make_output(text, disp, 1)
    return RunResult(out.encode("utf-8"), b"", 0)


def _editor_str_replace(cas: WorkspaceCAS, path: str, old_str: str, new_str: str) -> RunResult:
    try:
        npath = _editor_ws_rel(path)
    except ValueError as e:
        return RunResult(b"", f"ERROR: {e}\n".encode(), 1)
    data, e, c = _read_text_file(cas, npath, "editor")
    if e:
        return RunResult(b"", f"ERROR: The path {path} does not exist.\n".encode(), 1)
    assert data is not None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return RunResult(b"", b"ERROR: file is not valid UTF-8\n", 1)
    # ACI uses regex-escaped literal search (re.finditer(re.escape(old_str)))
    import re as _re

    matches = list(_re.finditer(_re.escape(old_str), text))
    if not matches:
        return RunResult(
            b"",
            f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}.\n".encode(),
            1,
        )
    if len(matches) > 1:
        line_numbers = sorted(
            {text.count("\n", 0, m.start()) + 1 for m in matches}
        )
        return RunResult(
            b"",
            (
                f"No replacement was performed. Multiple occurrences of old_str "
                f"`{old_str}` in lines {line_numbers}. Please ensure it is unique.\n"
            ).encode(),
            1,
        )
    m0 = matches[0]
    replacement_line = text.count("\n", 0, m0.start()) + 1
    new_text = text[: m0.start()] + new_str + text[m0.start() + len(old_str) :]
    cas.write_file(npath, new_text.encode("utf-8"))
    # Snippet window (ACI SNIPPET_CONTEXT_WINDOW=4)
    start_line = max(0, replacement_line - _OH_SNIPPET_CONTEXT_WINDOW)
    end_line = replacement_line + _OH_SNIPPET_CONTEXT_WINDOW + new_str.count("\n")
    new_lines = new_text.splitlines(keepends=True)
    snippet = "".join(new_lines[start_line:end_line])
    disp = _oh_display_path(path)
    msg = f"The file {disp} has been edited. "
    msg += _oh_make_output(snippet, f"a snippet of {disp}", start_line + 1)
    msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
    return RunResult(msg.encode("utf-8"), b"", 0)


def _editor_insert(cas: WorkspaceCAS, path: str, insert_line: int, new_str: str) -> RunResult:
    try:
        npath = _editor_ws_rel(path)
    except ValueError as e:
        return RunResult(b"", f"ERROR: {e}\n".encode(), 1)
    data, e, c = _read_text_file(cas, npath, "editor")
    if e:
        return RunResult(b"", f"ERROR: The path {path} does not exist.\n".encode(), 1)
    assert data is not None
    text = data.decode("utf-8")
    lines = text.splitlines(keepends=True)
    # ACI inserts AFTER insert_line (0 = before first line)
    idx = max(0, min(insert_line, len(lines)))
    new_str_lines = new_str.split("\n")
    # Match ACI: write each new_str line with trailing \n
    rebuilt = lines[:idx] + [ln + "\n" for ln in new_str_lines] + lines[idx:]
    new_text = "".join(rebuilt)
    cas.write_file(npath, new_text.encode("utf-8"))
    start_line = max(0, insert_line - _OH_SNIPPET_CONTEXT_WINDOW)
    end_line = min(
        len(lines) + len(new_str_lines),
        insert_line + _OH_SNIPPET_CONTEXT_WINDOW + len(new_str_lines),
    )
    snippet = "".join(new_text.splitlines(keepends=True)[start_line:end_line])
    disp = _oh_display_path(path)
    msg = f"The file {disp} has been edited. "
    msg += _oh_make_output(
        snippet,
        "a snippet of the edited file",
        max(1, insert_line - _OH_SNIPPET_CONTEXT_WINDOW + 1),
    )
    msg += (
        "Review the changes and make sure they are as expected "
        "(correct indentation, no duplicate lines, etc). Edit the file again if necessary."
    )
    return RunResult(msg.encode("utf-8"), b"", 0)


def _editor_create(cas: WorkspaceCAS, path: str, file_text: str) -> RunResult:
    try:
        npath = _editor_ws_rel(path)
    except ValueError as e:
        return RunResult(b"", f"ERROR: {e}\n".encode(), 1)
    if cas.get_meta(npath) is not None:
        return RunResult(
            b"",
            f"File already exists at: {path}. Cannot overwrite files using command `create`.\n".encode(),
            1,
        )
    cas.write_file(npath, file_text.encode("utf-8"))
    disp = _oh_display_path(path)
    return RunResult(f"File created successfully at: {disp}".encode("utf-8"), b"", 0)


def run_editor(cas: WorkspaceCAS, op: EditorOp, swe_state: Optional[object] = None) -> RunResult:
    if op.action == "swe":
        from .swe_editor import SweEditorState, run_swe_editor

        st = swe_state if swe_state is not None else SweEditorState()
        raw = op.kwargs.get("raw") or op.path
        return run_swe_editor(cas, st, raw)
    if op.action == "view":
        return _editor_view(cas, op.path, op.kwargs.get("view_range"))
    if op.action == "str_replace":
        return _editor_str_replace(cas, op.path, op.kwargs["old_str"], op.kwargs["new_str"])
    if op.action == "insert":
        return _editor_insert(cas, op.path, int(op.kwargs["insert_line"]), op.kwargs["new_str"])
    if op.action == "create":
        return _editor_create(cas, op.path, op.kwargs["file_text"])
    return RunResult(b"", b"ERROR: unknown editor action\n", 1)


# ----- pipeline runner ----------------------------------------------------


def interpret(
    cas: WorkspaceCAS,
    command: str,
    *,
    cwd: str = "",
    env: Optional[Dict[str, str]] = None,
    eligibility: Optional[Eligibility] = None,
) -> Tuple[RunResult, str]:
    """Execute an eligible command. Returns (result, new_cwd)."""
    elig = eligibility or classify(command)
    if not elig.eligible or elig.pipeline is None:
        raise ValueError(f"not eligible: {elig.reason} {elig.detail}")
    return run_pipeline(cas, elig.pipeline, cwd=cwd)


def run_pipeline(
    cas: WorkspaceCAS,
    pipeline: Pipeline,
    *,
    cwd: str = "",
) -> Tuple[RunResult, str]:
    stdin = b""
    last = RunResult(b"", b"", 0)
    err_acc = bytearray()
    cur_cwd = cwd
    for i, cmd in enumerate(pipeline.commands):
        if isinstance(cmd, EditorOp):
            last = run_editor(cas, cmd)
            continue
        assert isinstance(cmd, ArgvCmd)
        if cmd.prog == "cd":
            last, cur_cwd = _cmd_cd(cas, cur_cwd, cmd.argv, stdin)
        else:
            handler = _ARGV_HANDLERS[cmd.prog]
            last = handler(cas, cur_cwd, cmd.argv, stdin)
        err_acc.extend(last.stderr)
        if i < len(pipeline.connectors):
            conn = pipeline.connectors[i]
            if conn == "|":
                stdin = last.stdout
            elif conn == "&&":
                if last.exit_code != 0:
                    return RunResult(last.stdout, bytes(err_acc), last.exit_code), cur_cwd
                stdin = b""
    return RunResult(last.stdout, bytes(err_acc), last.exit_code), cur_cwd
