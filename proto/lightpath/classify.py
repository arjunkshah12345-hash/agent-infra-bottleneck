"""Fail-closed eligibility classifier for the IC3 light path.

Only a narrow, exactly-emulatable subset of bash + editor ops is admitted.
Anything ambiguous (locale-dependent order, unexpandable globs, unknown
flags, substitutions, etc.) is REJECTED so the engine promotes a real guest.
"""

from __future__ import annotations

import ast
import re
import shlex
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


class RejectReason(str, Enum):
    EMPTY = "empty"
    SUBSTITUTION = "substitution"
    REDIRECTION = "redirection"
    GLOB = "glob"
    ENV_ASSIGN = "env_assign"
    HEREDOC = "heredoc"
    UNKNOWN_FLAG = "unknown_flag"
    PROCESS_CONTROL = "process_control"
    BACKGROUND = "background"
    UNSUPPORTED_PROG = "unsupported_prog"
    PARSE_ERROR = "parse_error"
    PIPE_OR_CHAIN = "pipe_or_chain_invalid"
    GREP_PATTERN = "grep_pattern_untranslatable"
    FIND_UNSAFE = "find_unsafe"
    READDIR_ORDER = "readdir_order_dependent"
    LS_LOCALE = "ls_locale_dependent"
    SED_UNSUPPORTED = "sed_unsupported"
    ECHO_ESCAPE = "echo_escape"
    BINARY_OR_HUGE = "binary_or_huge_policy"
    PATH_ESCAPE = "path_escape"
    EDITOR_UNSUPPORTED = "editor_unsupported"
    SEMICOLON = "semicolon_list"
    OTHER = "other"


@dataclass(frozen=True)
class ArgvCmd:
    prog: str
    argv: Tuple[str, ...]  # including prog
    kind: str = "argv"  # argv | editor


@dataclass(frozen=True)
class EditorOp:
    action: str  # view | str_replace | insert | create
    path: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    kind: str = "editor"


@dataclass
class Pipeline:
    commands: List[Union[ArgvCmd, EditorOp]]
    connectors: List[str]  # between commands: '|' or '&&'


@dataclass
class Eligibility:
    eligible: bool
    reason: Optional[RejectReason] = None
    detail: str = ""
    pipeline: Optional[Pipeline] = None

    @staticmethod
    def reject(reason: RejectReason, detail: str = "") -> "Eligibility":
        return Eligibility(False, reason, detail)

    @staticmethod
    def accept(pipeline: Pipeline) -> "Eligibility":
        return Eligibility(True, None, "", pipeline)


# ---------------------------------------------------------------------------
# Pre-parse rejection (string-level, before shlex)
# ---------------------------------------------------------------------------

_SUB_DOLLAR = re.compile(r"(?<!\\)\$\(")
_SUB_BACKTICK = re.compile(r"(?<!\\)`")
_HEREDOC = re.compile(r"(<<|<<<)")
_BACKGROUND = re.compile(r"(?<![<>&])&(?!&)")
_ENV_ASSIGN_LEAD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S+")
_PROCESS_WORDS = {
    "exit", "return", "exec", "eval", "source", ".", "wait", "trap",
    "ulimit", "umask", "set", "unset", "export", "readonly", "shift",
    "kill", "pkill", "killall", "jobs", "fg", "bg", "nohup", "disown",
    "sudo", "su", "chroot", "unshare", "nsenter",
}


def _has_unquoted_semicolon(s: str) -> bool:
    """Detect `;` command separators outside quotes (fail closed)."""
    in_s = in_d = False
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\" and not in_s:
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            continue
        if ch == ";" and not in_s and not in_d:
            return True
    return False


def _split_pipeline(s: str) -> Tuple[Optional[List[str]], Optional[List[str]], Optional[str]]:
    """Split on | and && outside quotes. Returns (segments, connectors, err)."""
    segs: List[str] = []
    cons: List[str] = []
    buf: List[str] = []
    in_s = in_d = False
    esc = False
    i = 0
    while i < len(s):
        ch = s[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_s:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            buf.append(ch)
            i += 1
            continue
        if not in_s and not in_d:
            if ch == "|" and (i + 1 >= len(s) or s[i + 1] != "|"):
                segs.append("".join(buf).strip())
                cons.append("|")
                buf = []
                i += 1
                continue
            if s.startswith("&&", i):
                segs.append("".join(buf).strip())
                cons.append("&&")
                buf = []
                i += 2
                continue
            if s.startswith("||", i):
                return None, None, "|| not supported"
        buf.append(ch)
        i += 1
    segs.append("".join(buf).strip())
    if any(not seg for seg in segs):
        return None, None, "empty pipeline segment"
    return segs, cons, None


_REDIR_OK = re.compile(
    r"^(?P<body>.*?)\s*(?:2>&1|/dev/null)\s*$"
)
# We only allow trailing `2>&1` or `>/dev/null` / `1>/dev/null` / `2>/dev/null`
_TRAILING_REDIR = re.compile(
    r"^(?P<body>.*?)\s*(?P<redir>(?:2>&1)|(?:(?:\d?)>/dev/null)|(?:2>/dev/null))\s*$"
)


def _strip_allowed_redir(seg: str) -> Tuple[Optional[str], Optional[str]]:
    """Remove allowed redirections; reject any other."""
    # Reject any redirection-looking tokens first with a scan
    # Allow only exact trailing forms we whitelist.
    m = _TRAILING_REDIR.match(seg)
    if m:
        body = m.group("body").rstrip()
        # ensure body itself has no redir chars unquoted
        if _has_redir(body):
            return None, "unsupported redirection"
        return body, m.group("redir")
    if _has_redir(seg):
        return None, "unsupported redirection"
    return seg, None


def _has_redir(s: str) -> bool:
    in_s = in_d = False
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\" and not in_s:
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            continue
        if not in_s and not in_d and ch in "<>":
            return True
    return False


_GLOB_CHARS = set("*?[]")


def _token_has_glob(tok: str) -> bool:
    return any(c in _GLOB_CHARS for c in tok)


# ---------------------------------------------------------------------------
# Per-program flag validation
# ---------------------------------------------------------------------------


# Max bytes a light-path read may return. Larger → fail closed (heavy path).
MAX_LIGHT_READ_BYTES = 2 * 1024 * 1024  # 2 MiB


def _check_path_arg(p: str) -> Optional[str]:
    """Admit only workspace-relative or /workspace/... paths.

    Absolute paths outside the tip (e.g. /etc/passwd) are rejected — the
    interpreter must never invent a relative mapping that could confuse the
    trust boundary or diverge from GNU. Tilde paths are also rejected: bash
    expands ``~`` before the tool runs; lightpath must not guess ``$HOME``.
    """
    if p in ("-",):
        return None
    if "\x00" in p:
        return "nul in path"
    if p.startswith("~"):
        return f"tilde path not expanded: {p}"
    if p.startswith("/"):
        if p == "/workspace" or p.startswith("/workspace/"):
            return None
        return f"absolute path outside workspace: {p}"
    return None


def _validate_cat(argv: List[str]) -> Optional[str]:
    # cat [FILE]...
    for a in argv[1:]:
        if a.startswith("-") and a not in ("-",):
            return f"cat unknown flag: {a}"
        err = _check_path_arg(a)
        if err:
            return err
    return None


def _validate_head_tail(argv: List[str]) -> Optional[str]:
    # head/tail [-n N] [-N] [FILE]...  (−N is GNU synonym for -n N)
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "-n":
            if i + 1 >= len(argv):
                return f"{argv[0]} -n needs arg"
            if not re.fullmatch(r"[+-]?\d+", argv[i + 1]):
                return f"{argv[0]} -n not integer"
            i += 2
            continue
        if re.fullmatch(r"-n[+-]?\d+", a):
            i += 1
            continue
        # GNU: head -10 / tail -5 / tail +2 (obsolete plus form still seen)
        if re.fullmatch(r"-[0-9]+", a) or re.fullmatch(r"\+[0-9]+", a):
            i += 1
            continue
        if a.startswith("-") and a != "-":
            return f"{argv[0]} unknown flag: {a}"
        err = _check_path_arg(a)
        if err:
            return err
        i += 1
    return None


def _validate_wc(argv: List[str]) -> Optional[str]:
    # wc [-l|-c|-w] [FILE]...
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-l", "-c", "-w", "-lc", "-cl", "-lw", "-wl", "-cw", "-wc", "-lwc", "-wlc", "-clw", "-cwl", "-wcl", "-lcw"):
            i += 1
            continue
        if a.startswith("-"):
            return f"wc unknown flag: {a}"
        err = _check_path_arg(a)
        if err:
            return err
        i += 1
    return None


def _validate_ls(argv: List[str]) -> Optional[str]:
    """Admit name-only listings. Fail-closed on long form (-l).

    Round-2 CoFS still left 446 ls -l/-la residuals on symlink trees
    (pyrsistent) and held-out mismatches on metadata/total/collation.
    Until long-listing fidelity is proven end-to-end, reject -l.
    Admitted: ls, ls -1, ls -a, ls -1a / -a1 (non-TTY GNU is -1).
    """
    i = 1
    allowed_short = set("a1U")  # no 'l'
    while i < len(argv):
        a = argv[i]
        if a in ("-a", "-1", "-aa", "-1a", "-a1"):
            i += 1
            continue
        if a in ("-l", "-la", "-al", "-ll", "-lal", "-lla", "-all", "-al1", "-1al", "-l1"):
            return "ls -l rejected (long listing fidelity fail-closed)"
        if a == "--":
            i += 1
            continue
        if a.startswith("--"):
            return f"ls unknown flag: {a}"
        if a.startswith("-") and a != "-":
            chars = a[1:]
            if "l" in chars:
                return "ls -l rejected (long listing fidelity fail-closed)"
            if chars and all(c in allowed_short for c in chars):
                i += 1
                continue
            return f"ls unknown flag: {a}"
        err = _check_path_arg(a)
        if err:
            return err
        i += 1
    return None


def _validate_find(argv: List[str]) -> Optional[str]:
    """Admit a narrow find under CoFS readdir order.

    Supported: find [PATH]... [-name GLOB] [-type f|d|l] [-maxdepth N]
               [-path GLOB] [-not ...]  (single -not before a primary)
    Reject: -exec, -delete, -printf, -,+, parentheses groups beyond -not,
            -iname, -regex, -size, etc.
    """
    i = 1
    # paths then expression
    while i < len(argv) and not argv[i].startswith("-"):
        err = _check_path_arg(argv[i])
        if err:
            return err
        i += 1
    while i < len(argv):
        a = argv[i]
        if a == "-name":
            if i + 1 >= len(argv):
                return "find -name needs arg"
            i += 2
            continue
        if a == "-type":
            if i + 1 >= len(argv):
                return "find -type needs arg"
            if argv[i + 1] not in ("f", "d", "l"):
                return f"find -type unsupported: {argv[i + 1]}"
            i += 2
            continue
        if a == "-maxdepth":
            if i + 1 >= len(argv):
                return "find -maxdepth needs arg"
            if not re.fullmatch(r"\d+", argv[i + 1]):
                return "find -maxdepth not integer"
            i += 2
            continue
        if a == "-path":
            if i + 1 >= len(argv):
                return "find -path needs arg"
            i += 2
            continue
        if a == "-not":
            # must be followed by a supported primary
            if i + 1 >= len(argv):
                return "find -not needs primary"
            i += 1
            continue
        if a in ("-exec", "-execdir", "-ok", "-delete", "-printf", "-print0",
                 "-iname", "-regex", "-iregex", "-size", "-mtime", "-newer",
                 "-user", "-group", "-perm", "-links", "-empty", "-prune",
                 "-o", "-or", "-a", "-and", "(", ")"):
            return f"find unsupported: {a}"
        if a.startswith("-"):
            return f"find unknown flag: {a}"
        err = _check_path_arg(a)
        if err:
            return err
        i += 1
    return None


_GREP_FLAGS = {
    "-r", "-R", "-n", "-i", "-l", "-v", "-c", "-e", "-F", "-E", "-I",
    "--recursive", "--ignore-case", "--files-with-matches",
    "--invert-match", "--count", "--fixed-strings", "--extended-regexp",
    "--line-number", "--binary-files=without-match",
}

# Flags with proven light-path semantics. Anything else → fail closed.
_GREP_BOOL_FLAGS = {
    "-r", "-R", "--recursive",
    "-n", "--line-number",
    "-i", "--ignore-case",
    "-l", "--files-with-matches",
    "-v", "--invert-match",
    "-c", "--count",
    "-F", "--fixed-strings",
    "-E", "--extended-regexp",
    "-I", "--binary-files=without-match",
}

# Options that take a following argument and are NOT emulated → reject.
_GREP_UNSUPPORTED_OPTARG = {
    "-A", "-B", "-C", "-m", "-f", "-e",  # -e handled specially
    "--after-context", "--before-context", "--context", "--max-count",
    "--file", "--exclude-dir", "--exclude-from",
}


@dataclass(frozen=True)
class GrepParse:
    """Parsed GNU-style grep argv (options may appear after the pattern)."""

    patterns: Tuple[str, ...]
    paths: Tuple[str, ...]
    fixed: bool = False
    extended: bool = False
    ignore: bool = False
    invert: bool = False
    count_only: bool = False
    files_with: bool = False
    line_num: bool = False
    recursive: bool = False
    binary_skip: bool = False
    includes: Tuple[str, ...] = ()
    excludes: Tuple[str, ...] = ()


def parse_grep_argv(argv: Sequence[str]) -> Tuple[Optional[GrepParse], Optional[str]]:
    """GNU getopt-style grep parse: options may follow the pattern.

    Agent commands commonly write ``grep -r PAT --include=*.py .``. The older
    left-to-right break-on-first-positional parser treated ``--include=...`` as
    a path (exit 2 + unfiltered walk) — the dominant r3 residual. This parser
    collects all options anywhere before ``--``, then takes positionals as
    pattern + paths (or paths only when ``-e`` supplied).
    """
    if not argv or argv[0] != "grep":
        return None, "not grep"
    fixed = extended = ignore = invert = False
    count_only = files_with = line_num = recursive = binary_skip = False
    includes: List[str] = []
    excludes: List[str] = []
    patterns: List[str] = []
    positionals: List[str] = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--":
            positionals.extend(argv[i + 1 :])
            break
        if a == "-":
            positionals.append(a)
            i += 1
            continue
        if not (a.startswith("-") and len(a) > 1):
            positionals.append(a)
            i += 1
            continue
        # Long options
        if a.startswith("--"):
            if a in ("--recursive",):
                recursive = True
                i += 1
                continue
            if a in ("--line-number",):
                line_num = True
                i += 1
                continue
            if a in ("--ignore-case",):
                ignore = True
                i += 1
                continue
            if a in ("--files-with-matches",):
                files_with = True
                i += 1
                continue
            if a in ("--invert-match",):
                invert = True
                i += 1
                continue
            if a in ("--count",):
                count_only = True
                i += 1
                continue
            if a in ("--fixed-strings",):
                fixed = True
                i += 1
                continue
            if a in ("--extended-regexp",):
                extended = True
                i += 1
                continue
            if a in ("--binary-files=without-match",):
                binary_skip = True
                i += 1
                continue
            if a == "--perl-regexp" or a.startswith("--perl-regexp="):
                return None, "grep -P rejected"
            if a.startswith("--include="):
                includes.append(a.split("=", 1)[1])
                i += 1
                continue
            if a.startswith("--exclude="):
                excludes.append(a.split("=", 1)[1])
                i += 1
                continue
            if a == "--include":
                if i + 1 >= len(argv):
                    return None, "grep --include needs arg"
                includes.append(argv[i + 1])
                i += 2
                continue
            if a == "--exclude":
                if i + 1 >= len(argv):
                    return None, "grep --exclude needs arg"
                excludes.append(argv[i + 1])
                i += 2
                continue
            if a == "--exclude-dir" or a.startswith("--exclude-dir="):
                return None, "grep unknown flag: --exclude-dir"
            if a.split("=", 1)[0] in (
                "--after-context", "--before-context", "--context",
                "--max-count", "--file", "--exclude-from", "--color",
                "--label", "--binary-files",
            ):
                return None, f"grep unknown flag: {a}"
            return None, f"grep unknown flag: {a}"
        # Short options: -e PAT / clustered -rni / single-letter
        if a == "-e":
            if i + 1 >= len(argv):
                return None, "grep -e needs pattern"
            patterns.append(argv[i + 1])
            i += 2
            continue
        if a == "-P":
            return None, "grep -P rejected"
        if a in ("-A", "-B", "-C", "-m", "-f"):
            return None, f"grep unknown flag: {a}"
        # Clustered short flags e.g. -rni, -Fn
        if len(a) > 2 and a[1] != "-":
            for ch in a[1:]:
                if ch == "r" or ch == "R":
                    recursive = True
                elif ch == "n":
                    line_num = True
                elif ch == "i":
                    ignore = True
                elif ch == "l":
                    files_with = True
                elif ch == "v":
                    invert = True
                elif ch == "c":
                    count_only = True
                elif ch == "F":
                    fixed = True
                elif ch == "E":
                    extended = True
                elif ch == "I":
                    binary_skip = True
                elif ch in "ABCmfowxhqsHGz":
                    return None, f"grep unknown flag: -{ch}"
                elif ch == "P":
                    return None, "grep -P rejected"
                elif ch == "e":
                    return None, "grep -e in cluster unsupported"
                else:
                    return None, f"grep unknown flag: -{ch}"
            i += 1
            continue
        if a == "-r" or a == "-R":
            recursive = True
            i += 1
            continue
        if a == "-n":
            line_num = True
            i += 1
            continue
        if a == "-i":
            ignore = True
            i += 1
            continue
        if a == "-l":
            files_with = True
            i += 1
            continue
        if a == "-v":
            invert = True
            i += 1
            continue
        if a == "-c":
            count_only = True
            i += 1
            continue
        if a == "-F":
            fixed = True
            i += 1
            continue
        if a == "-E":
            extended = True
            i += 1
            continue
        if a == "-I":
            binary_skip = True
            i += 1
            continue
        return None, f"grep unknown flag: {a}"

    if not patterns:
        if not positionals:
            return None, "grep needs pattern"
        patterns.append(positionals[0])
        paths = positionals[1:]
        path_explicit = bool(paths)
    else:
        paths = positionals
        path_explicit = bool(paths)
    if not paths:
        # Implicit cwd search: GNU path prefixes in output differ from an
        # explicit ``.`` operand (``./file`` vs ``file``). Fail closed unless
        # a path is written — agents almost always pass ``.`` or a subdir.
        if recursive:
            return None, "grep -r needs explicit path"
        paths = ["-"]
    if excludes:
        # --exclude fidelity on large trees still left r4 residuals vs GNU.
        return None, "grep unknown flag: --exclude"
    return (
        GrepParse(
            patterns=tuple(patterns),
            paths=tuple(paths),
            fixed=fixed,
            extended=extended,
            ignore=ignore,
            invert=invert,
            count_only=count_only,
            files_with=files_with,
            line_num=line_num,
            recursive=recursive,
            binary_skip=binary_skip,
            includes=tuple(includes),
            excludes=tuple(excludes),
        ),
        None,
    )


def _pattern_is_backtracking_prone(pattern: str) -> bool:
    """Heuristic fail-closed detector for catastrophic-backtracking shapes.

    Nested quantifiers like (a+)+, (a*)+, ((a)+)+ and overlapping alternation
    with quantifiers are rejected. Light path must never hang on agent input.
    """
    if len(pattern) > 256:
        return True
    # Nested quantified groups: (...+)+ / (...*)* / (...?){ etc.
    if re.search(
        r"\([^)]*[+*{][^)]*\)[+*{]",
        pattern,
    ):
        return True
    # Quantifier on a quantified atom: a++ , a** , [a]+ +, or }+ / }*
    if re.search(r"[+*?]\s*[+*?{]", pattern):
        return True
    if re.search(r"\}\s*[+*?{]", pattern):
        return True
    # Count quantifiers — high density on short patterns is suspicious
    q = sum(1 for ch in pattern if ch in "+*{?")
    if q >= 4 and "(" in pattern:
        return True
    return False


def _grep_pattern_to_re(pattern: str, fixed: bool, extended: bool) -> Optional[re.Pattern]:
    """Translate grep pattern to a *safe* Python re; None → reject.

    Only a linear-time-friendly subset is admitted. Backtracking-prone ERE/BRE
    constructs fail closed (caller maps to GREP_PATTERN).
    """
    if fixed:
        if len(pattern) > 4096:
            return None
        return re.compile(re.escape(pattern))
    # Reject backrefs, lookaround, GNU/PCRE extensions, and ReDoS shapes.
    if re.search(r"\(\?[=!<]|\\[0-9]|\\b|\\s|\\w|\\d|\\A|\\Z|\(\?P", pattern):
        return None
    if _pattern_is_backtracking_prone(pattern):
        return None
    if not extended:
        # BRE: treat unescaped ()|+?{} as literals; \{n\} etc. — too messy → reject
        # if those metacharacters appear unescaped.
        if re.search(r"(?<!\\)[|+?{}]", pattern):
            return None
        # GNU BRE groups \( \) — fail closed (exact translate hard)
        if r"\(" in pattern or r"\)" in pattern:
            return None
        # Admit BRE alternation \| only when every alternative is a safe
        # literal/dot-star subset (common agent pattern: "foo\|bar").
        if r"\|" in pattern:
            alts = pattern.split(r"\|")
            if len(alts) < 2 or len(alts) > 8:
                return None
            compiled_alts = []
            for alt in alts:
                if alt == "" or r"\|" in alt:
                    return None
                # Recurse without alternation by translating one side
                side = _grep_pattern_to_re(alt, fixed=False, extended=False)
                if side is None:
                    return None
                compiled_alts.append(f"(?:{side.pattern})")
            try:
                return re.compile("|".join(compiled_alts))
            except re.error:
                return None
        # Convert BRE literal/meta subset to Python re.
        # Fail closed on bracket expressions / escaped ``\[`` — r4 residuals
        # showed stderr/stdout divergence vs GNU on ``\[`` searches.
        if "[" in pattern or "]" in pattern or r"\[" in pattern or r"\]" in pattern:
            return None
        try:
            converted = []
            i = 0
            while i < len(pattern):
                if pattern[i] == "\\":
                    if i + 1 < len(pattern):
                        nxt = pattern[i + 1]
                        if nxt in "(){}[]":
                            return None
                        if nxt == "|":
                            return None  # handled above
                        converted.append("\\" + nxt)
                        i += 2
                    else:
                        return None
                elif pattern[i] in ".^$*":
                    converted.append(pattern[i])
                    i += 1
                else:
                    converted.append(re.escape(pattern[i]))
                    i += 1
            return re.compile("".join(converted))
        except re.error:
            return None
    # ERE: admit only a safe subset (no nested groups with quantifiers — already
    # screened). Still reject bare groups with trailing quantifiers.
    if re.search(r"\([^)]*\)[+*?{]", pattern):
        return None
    # Disallow unrestricted nesting depth > 1
    if pattern.count("(") > 2:
        return None
    try:
        return re.compile(pattern)
    except re.error:
        return None


def _validate_grep(argv: List[str]) -> Optional[str]:
    parsed, err = parse_grep_argv(argv)
    if err:
        return err
    assert parsed is not None
    for pat in parsed.patterns:
        if _grep_pattern_to_re(pat, parsed.fixed, parsed.extended) is None:
            return f"grep pattern untranslatable: {pat!r}"
    for p in parsed.paths:
        perr = _check_path_arg(p)
        if perr:
            return perr
    return None


def _validate_sed(argv: List[str]) -> Optional[str]:
    """Only: sed -n 'A,Bp' [FILE] with 1 <= A <= B (GNU edge cases rejected).

    GNU ``0,Np`` (address 0) and ``A,Bp`` with A > B have subtle semantics
    (print-only-first / before-first-line). Fail closed rather than guess.
    """
    if len(argv) < 3:
        return "sed: need -n and script"
    if argv[1] != "-n":
        return "sed: only -n 'A,Bp' supported"
    script = argv[2]
    m = re.fullmatch(r"(\d+),(\d+)p", script)
    if not m:
        return f"sed unsupported script: {script!r}"
    a, b = int(m.group(1)), int(m.group(2))
    if a == 0:
        return "sed: address 0 rejected (GNU edge; fail-closed)"
    if a > b:
        return f"sed: inverted range {a},{b} rejected (GNU edge; fail-closed)"
    if a > 10_000_000 or b > 10_000_000:
        return "sed: range too large"
    for arg in argv[3:]:
        if arg.startswith("-"):
            return f"sed unknown flag: {arg}"
        err = _check_path_arg(arg)
        if err:
            return err
    return None


def _validate_pwd(argv: List[str]) -> Optional[str]:
    if len(argv) > 1:
        return "pwd takes no args"
    return None


def _validate_echo(argv: List[str]) -> Optional[str]:
    for a in argv[1:]:
        if a in ("-e", "-E", "-n") or (a.startswith("-") and a != "--"):
            # GNU echo -n is common; we reject -e only strictly per spec,
            # but also reject -n to stay exact (newline behavior).
            if a == "-e":
                return "echo -e rejected"
            if a == "-n":
                return "echo -n rejected (keep exact)"
            if a == "-E":
                continue
            return f"echo unknown flag: {a}"
    return None


def _validate_cd(argv: List[str]) -> Optional[str]:
    if len(argv) != 2:
        return "cd needs exactly one directory"
    return _check_path_arg(argv[1])


_VALIDATORS = {
    "cat": _validate_cat,
    "head": _validate_head_tail,
    "tail": _validate_head_tail,
    "wc": _validate_wc,
    "ls": _validate_ls,
    "find": _validate_find,
    "grep": _validate_grep,
    "sed": _validate_sed,
    "pwd": _validate_pwd,
    "echo": _validate_echo,
    "cd": _validate_cd,
}


def _validate_argv(argv: List[str]) -> Optional[str]:
    if not argv:
        return "empty argv"
    prog = argv[0]
    if prog in _PROCESS_WORDS:
        return f"process control: {prog}"
    if prog not in _VALIDATORS:
        return f"unsupported program: {prog}"
    # reject globs in tokens (except find -name / grep --include which handled)
    # For find, -name's glob is the next arg after -name — skip those.
    skip_glob_idx = set()
    if prog == "find":
        for i, a in enumerate(argv):
            if a in ("-name", "-path") and i + 1 < len(argv):
                skip_glob_idx.add(i + 1)
    if prog == "grep":
        # Patterns and --include/--exclude values are not pathname expansions.
        # Path operands still reject shell globs (``tests/*.py`` must not be
        # admitted as a literal filename — bash expands them before grep).
        parsed, _perr = parse_grep_argv(argv)
        for i, a in enumerate(argv):
            if a.startswith("--include=") or a.startswith("--exclude="):
                skip_glob_idx.add(i)
            if a in ("--include", "--exclude", "-e") and i + 1 < len(argv):
                skip_glob_idx.add(i + 1)
        if parsed is not None:
            for pat in parsed.patterns:
                for i, a in enumerate(argv):
                    if a == pat:
                        skip_glob_idx.add(i)
                        break
            # Path operands: do NOT skip — fall through to glob reject.
        else:
            # Parse failed: still skip include/exclude values; be conservative
            # on other tokens (validator will reject).
            pass
    for i, a in enumerate(argv):
        if i in skip_glob_idx:
            continue
        if i == 0:
            continue
        # flags already validated; path args with globs → reject
        if not a.startswith("-") and _token_has_glob(a):
            return f"unexpandable glob: {a}"
    return _VALIDATORS[prog](argv)


# ---------------------------------------------------------------------------
# Editor ops (OpenHands str_replace_editor style)
# ---------------------------------------------------------------------------

_EDITOR_VIEW = re.compile(
    r"^editor:view\s+(\S+)(?:\s+(\d+)\s+(\d+))?$"
)
_EDITOR_CREATE = re.compile(r"^editor:create\s+(\S+)$", re.DOTALL)
# We also accept structured forms used in tests:
#   view PATH
#   view PATH START END
#   str_replace PATH OLD NEW
#   insert PATH LINE CONTENT
#   create PATH CONTENT


def classify_editor(cmd: str) -> Eligibility:
    cmd = cmd.strip()
    if cmd.startswith("editor:view"):
        parts = cmd.split()
        if len(parts) == 2:
            return classify_editor_op("view", parts[1])
        if len(parts) == 4 and parts[2].isdigit() and parts[3].isdigit():
            return classify_editor_op(
                "view",
                parts[1],
                view_range=(int(parts[2]), int(parts[3])),
            )
        return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, cmd)
    if cmd.startswith("editor:str_replace") or cmd.startswith("editor:insert") or cmd.startswith("editor:create"):
        # Prefer structured API via classify_editor_op; raw multi-line forms
        # are ambiguous → reject.
        return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, "use structured editor op")
    return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, cmd)


def classify_editor_op(
    action: str,
    path: str,
    **kwargs: Any,
) -> Eligibility:
    if action not in ("view", "str_replace", "insert", "create"):
        return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, action)
    if action == "str_replace":
        # r5 fresh-slice exact-match <98% vs trajectory GT (snippet/state drift)
        # → fail closed until proven.
        return Eligibility.reject(
            RejectReason.EDITOR_UNSUPPORTED,
            "str_replace fidelity unproven vs trajectory GT",
        )
    if action == "insert":
        # Same family as str_replace (snippet + lint messaging) → fail closed.
        return Eligibility.reject(
            RejectReason.EDITOR_UNSUPPORTED,
            "insert fidelity unproven vs trajectory GT",
        )
    if action == "create":
        if "file_text" not in kwargs:
            return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, "create needs file_text")
    # Absolute paths must be under /workspace.
    perr = _check_path_arg(path) if path not in ("", ".") else None
    # Allow bare relative / empty; _check_path_arg rejects abs outside tip.
    if path.startswith("/") and perr:
        return Eligibility.reject(RejectReason.PATH_ESCAPE, perr)
    try:
        # path escape check
        if ".." in path.split("/"):
            # allow .. only if normalized later; reject raw for fail-closed
            from .cas import _norm_path

            _norm_path(path)
    except ValueError as e:
        return Eligibility.reject(RejectReason.PATH_ESCAPE, str(e))
    # Directory-view OH format is unproven (find -L listing). Without CAS we
    # cannot know is_dir, so reject paths that do not look like files — keeps
    # classifier admission equal to runtime acceptance.
    if action == "view" and not _looks_like_file_path(path):
        return Eligibility.reject(
            RejectReason.EDITOR_UNSUPPORTED,
            "directory/ambiguous view fail-closed",
        )
    return Eligibility.accept(Pipeline([EditorOp(action, path, dict(kwargs))], []))


_FILEISH_NAMES = {
    "Dockerfile",
    "Makefile",
    "LICENSE",
    "README",
    "CHANGELOG",
    "AUTHORS",
    "NOTICE",
    "LICENCE",
}


def _looks_like_file_path(path: str) -> bool:
    if not path or path in (".", "/workspace", "/") or path.endswith("/"):
        return False
    base = path.rstrip("/").split("/")[-1]
    if "." in base:
        return True
    return base in _FILEISH_NAMES


# ---------------------------------------------------------------------------
# Public classify()
# ---------------------------------------------------------------------------


def classify(command: str) -> Eligibility:
    """Classify a bash command or editor:view string. Fail closed."""
    if command is None:
        return Eligibility.reject(RejectReason.EMPTY, "None")
    s = command.strip()
    if not s:
        return Eligibility.reject(RejectReason.EMPTY)

    # Editor short-circuit
    if s.startswith("editor:"):
        return classify_editor(s)

    # SWE-agent v0.7 windowed editor verbs (open/goto/scroll/…/edit/create)
    from .swe_editor import classify_swe_editor, is_swe_editor_command

    if is_swe_editor_command(s):
        ok, detail = classify_swe_editor(s)
        if ok:
            return Eligibility.accept(
                Pipeline([EditorOp("swe", detail, {"raw": s})], [])
            )
        return Eligibility.reject(RejectReason.EDITOR_UNSUPPORTED, detail)

    # String-level rejects
    if _SUB_DOLLAR.search(s) or _SUB_BACKTICK.search(s):
        return Eligibility.reject(RejectReason.SUBSTITUTION, s)
    if _HEREDOC.search(s):
        return Eligibility.reject(RejectReason.HEREDOC, s)
    if _BACKGROUND.search(s):
        return Eligibility.reject(RejectReason.BACKGROUND, s)
    if _has_unquoted_semicolon(s):
        return Eligibility.reject(RejectReason.SEMICOLON, s)

    segs, cons, err = _split_pipeline(s)
    if err:
        return Eligibility.reject(RejectReason.PIPE_OR_CHAIN, err)
    assert segs is not None and cons is not None

    commands: List[Union[ArgvCmd, EditorOp]] = []
    for idx, seg in enumerate(segs):
        body, redir_err = _strip_allowed_redir(seg)[0], None
        body, redir_msg = _strip_allowed_redir(seg)
        if body is None:
            return Eligibility.reject(RejectReason.REDIRECTION, redir_msg or seg)

        # leading env assignments
        try:
            tokens = shlex.split(body, posix=True)
        except ValueError as e:
            return Eligibility.reject(RejectReason.PARSE_ERROR, str(e))
        if not tokens:
            return Eligibility.reject(RejectReason.EMPTY, seg)

        while tokens and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
            return Eligibility.reject(RejectReason.ENV_ASSIGN, tokens[0])

        # globs in tokens — checked in _validate_argv
        verr = _validate_argv(tokens)
        if verr:
            # map to reason
            if "glob" in verr:
                return Eligibility.reject(RejectReason.GLOB, verr)
            if "unsupported program" in verr:
                return Eligibility.reject(RejectReason.UNSUPPORTED_PROG, verr)
            if "process control" in verr:
                return Eligibility.reject(RejectReason.PROCESS_CONTROL, verr)
            if "untranslatable" in verr or "grep -P" in verr:
                return Eligibility.reject(RejectReason.GREP_PATTERN, verr)
            if (
                "absolute path outside workspace" in verr
                or verr.startswith("nul in path")
                or verr.startswith("tilde path")
            ):
                return Eligibility.reject(RejectReason.PATH_ESCAPE, verr)
            if "find" in verr and (
                "unsafe" in verr
                or "unknown" in verr
                or "unsupported" in verr
                or "readdir" in verr
            ):
                reason = (
                    RejectReason.READDIR_ORDER
                    if "readdir" in verr
                    else RejectReason.FIND_UNSAFE
                )
                return Eligibility.reject(reason, verr)
            if "grep -r" in verr and "readdir" in verr:
                return Eligibility.reject(RejectReason.READDIR_ORDER, verr)
            if "ls -l rejected" in verr or ("locale" in verr and "ls" in verr):
                return Eligibility.reject(RejectReason.LS_LOCALE, verr)
            if verr.startswith("sed"):
                return Eligibility.reject(RejectReason.SED_UNSUPPORTED, verr)
            if "echo -e" in verr:
                return Eligibility.reject(RejectReason.ECHO_ESCAPE, verr)
            if "unknown flag" in verr:
                return Eligibility.reject(RejectReason.UNKNOWN_FLAG, verr)
            return Eligibility.reject(RejectReason.OTHER, verr)

        commands.append(ArgvCmd(tokens[0], tuple(tokens)))

    # Pipeline constraints: only | head / | wc -l as trailing filters commonly;
    # more generally: all commands must be supported; cd only with &&.
    for i, c in enumerate(commands):
        assert isinstance(c, ArgvCmd)
        if c.prog == "cd":
            if i != 0 and (i == 0 or cons[i - 1] != "&&"):
                return Eligibility.reject(RejectReason.PIPE_OR_CHAIN, "cd only via &&")
            if i < len(cons) and cons[i] == "|":
                return Eligibility.reject(RejectReason.PIPE_OR_CHAIN, "cd cannot pipe")
        if i > 0 and cons[i - 1] == "|":
            # stdin from pipe: only head/tail/wc/grep/sed/cat that read stdin
            if c.prog not in ("head", "tail", "wc", "grep", "sed", "cat"):
                return Eligibility.reject(
                    RejectReason.PIPE_OR_CHAIN, f"cannot pipe to {c.prog}"
                )

    return Eligibility.accept(Pipeline(commands, list(cons)))
