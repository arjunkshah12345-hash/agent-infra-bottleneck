"""Regression tests for IC3 light-path round-4 correctness + admit fixes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import RejectReason, classify, parse_grep_argv
from lightpath.interp import interpret


class TestGrepIncludeAfterPattern(unittest.TestCase):
    """Dominant r3 residual: ``grep -r PAT --include=*.py .`` misparsed."""

    def setUp(self):
        self.cas = WorkspaceCAS()
        self.cas.write_file("LICENSE", b'copyright owner of the work\n')
        self.cas.write_file("foo.py", b"x = owner\n")
        self.cas.write_file("bar.py", b"nope\n")

    def test_parse_include_after_pattern(self):
        p, err = parse_grep_argv(["grep", "-r", "owner", "--include=*.py", "."])
        self.assertIsNone(err)
        assert p is not None
        self.assertEqual(p.patterns, ("owner",))
        self.assertEqual(p.includes, ("*.py",))
        self.assertEqual(p.paths, (".",))

    def test_include_filters_non_py(self):
        cmd = 'grep -r "owner" --include="*.py" .'
        elig = classify(cmd)
        self.assertTrue(elig.eligible, msg=f"{elig.reason} {elig.detail}")
        r, _ = interpret(self.cas, cmd, eligibility=elig)
        self.assertEqual(r.exit_code, 0)
        self.assertNotIn(b"LICENSE", r.stdout)
        self.assertIn(b"foo.py", r.stdout)
        self.assertEqual(r.stderr, b"")

    def test_include_before_pattern_still_works(self):
        cmd = 'grep -r --include="*.py" "owner" .'
        elig = classify(cmd)
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, cmd, eligibility=elig)
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"foo.py", r.stdout)
        self.assertNotIn(b"LICENSE", r.stdout)

    def test_missing_dir_no_include_as_path(self):
        cmd = 'grep -r "base.url" ./planet/ --include="*.py"'
        elig = classify(cmd)
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, cmd, eligibility=elig)
        self.assertEqual(r.exit_code, 2)
        self.assertIn(b"planet", r.stderr)
        self.assertNotIn(b"--include", r.stderr)


class TestGrepFailClosedFlags(unittest.TestCase):
    def test_context_rejected(self):
        e = classify('grep -r "x" tests/ --include="*.py" -A 5 -B 5')
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.UNKNOWN_FLAG)

    def test_exclude_dir_rejected(self):
        e = classify('grep -r "pip" . --include="*.py" --exclude-dir=.git')
        self.assertFalse(e.eligible)

    def test_exclude_glob_rejected(self):
        e = classify('grep -r "x" . --exclude="*.pyc"')
        self.assertFalse(e.eligible)

    def test_recursive_needs_explicit_path(self):
        e = classify('grep -rn "foo" --include="*.py"')
        self.assertFalse(e.eligible)

    def test_bre_alt_of_literals_admitted(self):
        e = classify(r'grep -n "a\|b" . -r --include="*.py"')
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")

    def test_bre_group_still_rejected(self):
        e = classify(r'grep -n "\(a\|b\)" t.txt')
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.GREP_PATTERN)

    def test_clustered_rn_ok(self):
        cas = WorkspaceCAS()
        cas.write_file("a.py", b"hello\n")
        e = classify("grep -rn hello a.py")
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")
        r, _ = interpret(cas, "grep -rn hello a.py", eligibility=e)
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"hello", r.stdout)
        self.assertIn(b"1:", r.stdout)


class TestPathFailClosed(unittest.TestCase):
    def test_tilde_rejected(self):
        e = classify("cat ~/.hy-history")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.PATH_ESCAPE)

    def test_wc_preserves_display_path(self):
        cas = WorkspaceCAS()
        e = classify("wc -l ./missing.py")
        self.assertTrue(e.eligible)
        r, _ = interpret(cas, "wc -l ./missing.py", eligibility=e)
        self.assertNotEqual(r.exit_code, 0)
        self.assertIn(b"./missing.py", r.stderr)


class TestGrepExitCodeWithError(unittest.TestCase):
    def test_error_wins_over_match(self):
        cas = WorkspaceCAS()
        cas.write_file("a.py", b"hit\n")
        # one real file + one missing path → GNU exit 2 even if matches
        cmd = 'grep -r "hit" a.py missing/ --include="*.py"'
        e = classify(cmd)
        self.assertTrue(e.eligible)
        r, _ = interpret(cas, cmd, eligibility=e)
        self.assertEqual(r.exit_code, 2)
        self.assertIn(b"hit", r.stdout)


class TestHeadNumericFlag(unittest.TestCase):
    def test_head_dash_n(self):
        cas = WorkspaceCAS()
        cas.write_file("t.txt", b"1\n2\n3\n4\n5\n")
        e = classify("head -3 t.txt")
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")
        r, _ = interpret(cas, "head -3 t.txt", eligibility=e)
        self.assertEqual(r.stdout, b"1\n2\n3\n")

    def test_pipe_head_dash_n(self):
        cas = WorkspaceCAS()
        cas.write_file("a.py", b"foo\nbar\n")
        e = classify('grep -r "foo" --include="*.py" . | head -1')
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")


class TestGrepPatternNotGlob(unittest.TestCase):
    def test_dot_star_pattern_admitted(self):
        e = classify('grep -n "def.*current_app" a.py')
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")

    def test_bre_literal_alt(self):
        cas = WorkspaceCAS()
        cas.write_file("a.py", b"hello foo\nhello bar\n")
        e = classify(r'grep -n "foo\|bar" a.py')
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")
        r, _ = interpret(cas, r'grep -n "foo\|bar" a.py', eligibility=e)
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"foo", r.stdout)
        self.assertIn(b"bar", r.stdout)


class TestSweEditorOpen(unittest.TestCase):
    def test_open_format(self):
        from lightpath.swe_editor import SweEditorState, run_swe_editor

        cas = WorkspaceCAS()
        body = "\n".join(f"L{i}" for i in range(1, 146)) + "\n"
        ls = body.split("\n")
        ls[10] = "NAMESERVER"
        cas.write_file("providers/m.py", ("\n".join(ls[:145]) + "\n").encode())
        st = SweEditorState(root_display="/repo")
        e = classify("open providers/m.py 26")
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")
        r = run_swe_editor(cas, st, "open providers/m.py 26")
        text = r.stdout.decode()
        self.assertIn("(10 more lines above)", text)
        self.assertTrue(any(l.startswith("11:") for l in text.splitlines()))

    def test_create_one_line(self):
        from lightpath.swe_editor import SweEditorState, run_swe_editor

        cas = WorkspaceCAS()
        st = SweEditorState(root_display="/repo")
        self.assertTrue(classify("create x.py").eligible)
        r = run_swe_editor(cas, st, "create x.py")
        self.assertIn("(1 lines total)", r.stdout.decode())
        self.assertIn("1:", r.stdout.decode())

    def test_find_file_fail_closed(self):
        e = classify('find_file "x.py"')
        self.assertFalse(e.eligible)


if __name__ == "__main__":
    unittest.main()
