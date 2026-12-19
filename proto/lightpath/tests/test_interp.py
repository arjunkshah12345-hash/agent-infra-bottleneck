"""Interpreter exactness on fixtures."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.interp import interpret, run_editor
from lightpath.classify import EditorOp, classify


class TestInterp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "a.txt").write_text("line1\nline2\nline3\n")
        (root / "b.txt").write_text("foo bar\nbaz\n")
        (root / "sub").mkdir()
        (root / "sub" / "c.py").write_text("print(1)\n")
        (root / "empty.txt").write_text("")
        self.cas = WorkspaceCAS()
        self.cas.ingest_tree(root)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cmd(self, cmd: str, cwd: str = ""):
        elig = classify(cmd)
        self.assertTrue(elig.eligible, f"{cmd}: {elig.reason} {elig.detail}")
        return interpret(self.cas, cmd, cwd=cwd, eligibility=elig)

    def test_cat(self):
        r, _ = self.run_cmd("cat a.txt")
        self.assertEqual(r.stdout, b"line1\nline2\nline3\n")
        self.assertEqual(r.exit_code, 0)

    def test_cat_missing(self):
        r, _ = self.run_cmd("cat missing.txt")
        self.assertEqual(r.exit_code, 1)
        self.assertIn(b"No such file or directory", r.stderr)

    def test_cat_directory(self):
        r, _ = self.run_cmd("cat sub")
        self.assertEqual(r.exit_code, 1)
        self.assertIn(b"Is a directory", r.stderr)

    def test_head(self):
        r, _ = self.run_cmd("head -n 2 a.txt")
        self.assertEqual(r.stdout, b"line1\nline2\n")

    def test_tail(self):
        r, _ = self.run_cmd("tail -n 1 a.txt")
        self.assertEqual(r.stdout, b"line3\n")

    def test_wc_l(self):
        r, _ = self.run_cmd("wc -l a.txt")
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"3", r.stdout)
        self.assertIn(b"a.txt", r.stdout)

    def test_pwd(self):
        r, cwd = self.run_cmd("cd sub && pwd")
        self.assertEqual(r.exit_code, 0)
        self.assertEqual(r.stdout, b"/workspace/sub\n")
        self.assertEqual(cwd, "sub")

    def test_echo(self):
        r, _ = self.run_cmd("echo hello world")
        self.assertEqual(r.stdout, b"hello world\n")

    def test_grep(self):
        r, _ = self.run_cmd("grep -n foo b.txt")
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"1:foo bar", r.stdout)

    def test_grep_no_match(self):
        r, _ = self.run_cmd("grep zzz b.txt")
        self.assertEqual(r.exit_code, 1)

    def test_sed(self):
        r, _ = self.run_cmd("sed -n '2,3p' a.txt")
        self.assertEqual(r.stdout, b"line2\nline3\n")

    def test_pipe_wc(self):
        r, _ = self.run_cmd("cat a.txt | wc -l")
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"3", r.stdout)

    def test_pipe_head(self):
        r, _ = self.run_cmd("cat a.txt | head -n 1")
        self.assertEqual(r.stdout, b"line1\n")

    def test_ls(self):
        r, _ = self.run_cmd("ls")
        self.assertIn(b"a.txt", r.stdout)
        self.assertIn(b"sub", r.stdout)

    def test_trailing_newline_empty(self):
        r, _ = self.run_cmd("cat empty.txt")
        self.assertEqual(r.stdout, b"")

    def test_editor_view(self):
        r = run_editor(self.cas, EditorOp("view", "a.txt"))
        self.assertEqual(r.exit_code, 0)
        # openhands-aci cat -n format (TAB, not pipe)
        self.assertIn(b"Here's the result of running `cat -n` on a.txt:\n", r.stdout)
        self.assertIn(b"     1\tline1\n", r.stdout)
        self.assertIn(b"     2\tline2\n", r.stdout)

    def test_editor_str_replace(self):
        r = run_editor(
            self.cas,
            EditorOp("str_replace", "a.txt", {"old_str": "line2", "new_str": "LINE2"}),
        )
        self.assertEqual(r.exit_code, 0)
        self.assertEqual(self.cas.read_bytes("a.txt"), b"line1\nLINE2\nline3\n")
        self.assertIn(b"The file a.txt has been edited.", r.stdout)
        self.assertIn(b"Here's the result of running `cat -n` on a snippet of a.txt:\n", r.stdout)

    def test_editor_create(self):
        r = run_editor(
            self.cas,
            EditorOp("create", "new.txt", {"file_text": "hi\n"}),
        )
        self.assertEqual(r.exit_code, 0)
        self.assertEqual(self.cas.read_bytes("new.txt"), b"hi\n")


if __name__ == "__main__":
    unittest.main()
