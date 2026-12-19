"""r6 regression: compound `cd PATH && …` must not corrupt cwd / mutation stop."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench" / "editor_fidelity"))

from fidelity_lib import bash_may_mutate, parse_cd  # noqa: E402
from lightpath.cas import WorkspaceCAS  # noqa: E402
from lightpath.classify import classify  # noqa: E402
from lightpath.interp import run_pipeline  # noqa: E402


class TestCdCompoundHarness(unittest.TestCase):
    """Fidelity harness: prior bug treated `cd foo && ls` as pure cd with PATH=`foo && ls`."""

    def test_parse_cd_strips_compound_tail(self):
        self.assertEqual(parse_cd("cd foo && ls"), "foo")
        self.assertEqual(parse_cd("cd foo && ls -1"), "foo")
        self.assertEqual(parse_cd("cd ./bar && cat a.txt"), "./bar")
        self.assertEqual(parse_cd("cd foo"), "foo")
        self.assertEqual(parse_cd("cd"), "")
        # semicolon compounds are not safely parseable as a single cd target
        self.assertIsNone(parse_cd("cd foo; ls"))

    def test_bash_may_mutate_cd_and_readonly(self):
        self.assertFalse(bash_may_mutate("cd foo && ls"))
        self.assertFalse(bash_may_mutate("cd foo && cat a.txt"))
        self.assertFalse(bash_may_mutate("cd foo && head -n 1 a.txt"))
        self.assertTrue(bash_may_mutate("cd foo && rm -rf x"))
        self.assertTrue(bash_may_mutate("cd foo && python x.py"))
        self.assertTrue(bash_may_mutate("cd foo; ls"))

    def test_cd_foo_and_ls_does_not_use_compound_as_path(self):
        """The old bug: parse_cd returned 'foo && ls' → mkdir/cwd corruption."""
        arg = parse_cd("cd foo && ls")
        self.assertIsNotNone(arg)
        self.assertNotIn("&&", arg)
        self.assertNotIn(" ", arg)
        self.assertEqual(arg, "foo")


class TestCdCompoundLightpath(unittest.TestCase):
    def setUp(self):
        self.cas = WorkspaceCAS()
        self.cas.mkdir("foo")
        self.cas.write_file("foo/a.txt", b"hi\n")
        self.cas.write_file("root.txt", b"root\n")

    def test_cd_and_ls_updates_cwd_and_lists_foo(self):
        elig = classify("cd foo && ls")
        self.assertTrue(elig.eligible, elig.reason)
        result, cwd = run_pipeline(self.cas, elig.pipeline, cwd="")
        self.assertEqual(cwd, "foo")
        self.assertEqual(result.exit_code, 0)
        self.assertIn(b"a.txt", result.stdout)
        self.assertNotIn(b"root.txt", result.stdout)

    def test_cd_and_cat_relative_to_new_cwd(self):
        elig = classify("cd foo && cat a.txt")
        self.assertTrue(elig.eligible, elig.reason)
        result, cwd = run_pipeline(self.cas, elig.pipeline, cwd="")
        self.assertEqual(cwd, "foo")
        self.assertEqual(result.stdout, b"hi\n")


if __name__ == "__main__":
    unittest.main()
