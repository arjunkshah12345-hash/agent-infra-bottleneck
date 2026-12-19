"""Regression tests for IC3 light-path round-3 adversarial findings."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import RejectReason, classify
from lightpath.interp import LightPathReject, interpret


class TestTailPlusN(unittest.TestCase):
    def setUp(self):
        self.cas = WorkspaceCAS()
        self.cas.write_file("a.txt", b"L1\nL2\nL3\nL4\nL5\n")

    def test_tail_plus_n_from_line(self):
        elig = classify("tail -n +2 a.txt")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "tail -n +2 a.txt", eligibility=elig)
        self.assertEqual(r.stdout, b"L2\nL3\nL4\nL5\n")
        self.assertEqual(r.exit_code, 0)

    def test_tail_last_n_unchanged(self):
        elig = classify("tail -n 2 a.txt")
        r, _ = interpret(self.cas, "tail -n 2 a.txt", eligibility=elig)
        self.assertEqual(r.stdout, b"L4\nL5\n")

    def test_tail_plus_attached_flag(self):
        elig = classify("tail -n+3 a.txt")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "tail -n+3 a.txt", eligibility=elig)
        self.assertEqual(r.stdout, b"L3\nL4\nL5\n")


class TestSedRangeEdges(unittest.TestCase):
    def test_sed_zero_address_rejected(self):
        e = classify("sed -n '0,3p' a.txt")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.SED_UNSUPPORTED)

    def test_sed_inverted_range_rejected(self):
        e = classify("sed -n '5,3p' a.txt")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.SED_UNSUPPORTED)

    def test_sed_normal_range_ok(self):
        cas = WorkspaceCAS()
        cas.write_file("a.txt", b"L1\nL2\nL3\nL4\nL5\n")
        e = classify("sed -n '2,4p' a.txt")
        self.assertTrue(e.eligible)
        r, _ = interpret(cas, "sed -n '2,4p' a.txt", eligibility=e)
        self.assertEqual(r.stdout, b"L2\nL3\nL4\n")


class TestAbsolutePathAdmit(unittest.TestCase):
    def test_cat_etc_passwd_rejected(self):
        e = classify("cat /etc/passwd")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.PATH_ESCAPE)

    def test_workspace_abs_ok(self):
        e = classify("cat /workspace/a.txt")
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")

    def test_relative_ok(self):
        e = classify("cat a.txt")
        self.assertTrue(e.eligible)


class TestSymlinkCycle(unittest.TestCase):
    def test_cycle_no_recursion_error(self):
        cas = WorkspaceCAS()
        cas.symlink("b", "a")
        cas.symlink("a", "b")
        elig = classify("cat a")
        self.assertTrue(elig.eligible)
        done = {"result": None, "err": None}

        def run():
            try:
                done["result"] = interpret(cas, "cat a", eligibility=elig)
            except Exception as ex:
                done["err"] = ex

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(timeout=2.0)
        self.assertFalse(th.is_alive())
        self.assertIsNone(done["err"], f"crashed: {done['err']}")
        r, _ = done["result"]
        self.assertNotEqual(r.exit_code, 0)
        self.assertIn(b"Too many levels", r.stderr)


class TestGrepReDoS(unittest.TestCase):
    def test_nested_quantifier_rejected(self):
        e = classify("grep -E '(a+)+$' t.txt")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.GREP_PATTERN)

    def test_simple_ere_ok(self):
        e = classify("grep -E 'foo|bar' t.txt")
        self.assertTrue(e.eligible, msg=f"{e.reason} {e.detail}")

    def test_fixed_string_ok(self):
        e = classify("grep -F '(a+)+$' t.txt")
        self.assertTrue(e.eligible)


class TestHugeFileBudget(unittest.TestCase):
    def test_huge_read_fail_closed(self):
        cas = WorkspaceCAS()
        big = b"x" * (3 * 1024 * 1024)
        cas.write_file("huge.bin", big)
        elig = classify("cat huge.bin")
        # String-level classify may still accept; runtime must fail closed.
        self.assertTrue(elig.eligible)
        with self.assertRaises(LightPathReject) as cm:
            interpret(cas, "cat huge.bin", eligibility=elig)
        self.assertEqual(cm.exception.reason, RejectReason.BINARY_OR_HUGE)


class TestLsLongFailClosed(unittest.TestCase):
    def test_ls_l_rejected(self):
        e = classify("ls -l")
        self.assertFalse(e.eligible)
        self.assertEqual(e.reason, RejectReason.LS_LOCALE)

    def test_ls_la_rejected(self):
        e = classify("ls -la")
        self.assertFalse(e.eligible)

    def test_ls_plain_ok(self):
        e = classify("ls -1")
        self.assertTrue(e.eligible)
        e2 = classify("ls -a")
        self.assertTrue(e2.eligible)


class TestEditorDirViewFailClosed(unittest.TestCase):
    def test_dir_view_raises(self):
        cas = WorkspaceCAS()
        cas.mkdir("sub")
        cas.write_file("sub/a.txt", b"hi\n")
        # Classifier must reject dir-like paths (admission == runtime).
        elig = classify("editor:view sub")
        self.assertFalse(elig.eligible)
        with self.assertRaises(LightPathReject):
            # Even if forced eligible, runtime fail-closes directories.
            from lightpath.classify import Eligibility, Pipeline, EditorOp

            forced = Eligibility.accept(Pipeline([EditorOp("view", "sub", {})], []))
            interpret(cas, "editor:view sub", eligibility=forced)

    def test_file_view_ok(self):
        cas = WorkspaceCAS()
        cas.write_file("a.txt", b"hi\n")
        elig = classify("editor:view a.txt")
        r, _ = interpret(cas, "editor:view a.txt", eligibility=elig)
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"     1\thi\n", r.stdout)
        self.assertIn(b"Here's the result of running `cat -n` on a.txt:\n", r.stdout)


if __name__ == "__main__":
    unittest.main()
