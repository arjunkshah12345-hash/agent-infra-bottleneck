"""Classifier rejection cases — adversarial, fail-closed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.classify import RejectReason, classify, classify_editor_op


class TestClassifyReject(unittest.TestCase):
    def assert_reject(self, cmd: str, reason: RejectReason | None = None):
        e = classify(cmd)
        self.assertFalse(e.eligible, msg=f"should reject: {cmd!r} got {e}")
        if reason is not None:
            self.assertEqual(e.reason, reason, msg=f"cmd={cmd!r} detail={e.detail}")

    def assert_accept(self, cmd: str):
        e = classify(cmd)
        self.assertTrue(e.eligible, msg=f"should accept: {cmd!r} -> {e.reason} {e.detail}")

    def test_semicolon_rm(self):
        self.assert_reject("cat a; rm -rf /", RejectReason.SEMICOLON)

    def test_substitution_dollar(self):
        self.assert_reject("cat $(echo secret)", RejectReason.SUBSTITUTION)
        self.assert_reject("echo `id`", RejectReason.SUBSTITUTION)

    def test_grep_perl(self):
        self.assert_reject("grep -P 'a++' file", RejectReason.GREP_PATTERN)

    def test_background(self):
        self.assert_reject("sleep 1 &", RejectReason.BACKGROUND)

    def test_heredoc(self):
        self.assert_reject("cat <<EOF\nhi\nEOF", RejectReason.HEREDOC)

    def test_env_assign(self):
        self.assert_reject("FOO=bar cat x", RejectReason.ENV_ASSIGN)

    def test_redir_file(self):
        self.assert_reject("cat a > out.txt", RejectReason.REDIRECTION)
        self.assert_reject("cat a < in.txt", RejectReason.REDIRECTION)

    def test_redir_allowed(self):
        self.assert_accept("cat a >/dev/null")
        self.assert_accept("cat a 2>&1")

    def test_glob(self):
        self.assert_reject("cat *.py", RejectReason.GLOB)
        self.assert_reject("ls foo?", RejectReason.GLOB)

    def test_unknown_prog(self):
        self.assert_reject("python -c 'print(1)'", RejectReason.UNSUPPORTED_PROG)
        self.assert_reject("rm -rf /tmp/x", RejectReason.UNSUPPORTED_PROG)
        self.assert_reject("git status", RejectReason.UNSUPPORTED_PROG)

    def test_unknown_flags(self):
        self.assert_reject("head -c 10 f", RejectReason.UNKNOWN_FLAG)
        self.assert_reject("cat -n f", RejectReason.UNKNOWN_FLAG)

    def test_find_exec(self):
        self.assert_reject("find . -name '*.py' -exec rm {} +", RejectReason.FIND_UNSAFE)
        self.assert_reject("find . -delete", RejectReason.FIND_UNSAFE)

    def test_ls_long_fail_closed(self):
        # r3: ls -l/-la fidelity on symlink trees unproven → reject
        self.assert_reject("ls -l", RejectReason.LS_LOCALE)
        self.assert_reject("ls -la", RejectReason.LS_LOCALE)
        self.assert_accept("ls -1")
        self.assert_accept("ls -a")
        self.assert_reject("ls -lh", RejectReason.LS_LOCALE)  # contains -l
        self.assert_reject("ls -R", RejectReason.UNKNOWN_FLAG)

    def test_echo_e(self):
        self.assert_reject("echo -e 'a\\nb'", RejectReason.ECHO_ESCAPE)

    def test_process_control(self):
        self.assert_reject("kill -9 1", RejectReason.PROCESS_CONTROL)
        self.assert_reject("export FOO=1", RejectReason.PROCESS_CONTROL)

    def test_or_chain(self):
        self.assert_reject("false || true", RejectReason.PIPE_OR_CHAIN)

    def test_accept_common(self):
        self.assert_accept("pwd")
        self.assert_accept("cat README.md")
        self.assert_accept("head -n 20 a.py")
        self.assert_accept("wc -l a.py")
        self.assert_accept("ls -a")
        self.assert_accept("grep -n 'foo' a.py")
        self.assert_accept("grep -r -n --include='*.py' 'foo' .")
        self.assert_accept("sed -n '1,10p' a.py")
        self.assert_accept("echo hello world")
        self.assert_accept("cd src && cat main.py")
        self.assert_accept("cat a.py | head -n 5")
        self.assert_accept("cat a.py | wc -l")
        self.assert_accept("find . -name '*.py' | head -n 20")
        self.assert_accept("find . -name '*.py' -type f -maxdepth 2")
        self.assert_accept("find . -type d -maxdepth 2")
        self.assert_accept("find . -path './src/*' -type f")
        self.assert_accept("find . -not -name '*.pyc'")

    def test_editor_view(self):
        e = classify("editor:view /workspace/repo/a.py")
        self.assertTrue(e.eligible)
        e2 = classify_editor_op("str_replace", "a.py", old_str="x", new_str="y")
        self.assertFalse(e2.eligible)  # r5: str_replace fail-closed vs GT
        e3 = classify_editor_op("view", "../escape")
        self.assertFalse(e3.eligible)


class TestClassifyEdge(unittest.TestCase):
    def test_empty(self):
        e = classify("")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.EMPTY)

    def test_pipe_to_unsupported(self):
        e = classify("cat a | python -")
        self.assertFalse(e.eligible)


if __name__ == "__main__":
    unittest.main()
