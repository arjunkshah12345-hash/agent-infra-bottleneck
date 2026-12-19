"""CoFS surface: dir order, materialize, find/grep -r/ls -l."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import interpret
from lightpath.surface import surface_from_host_identity


class TestCoFSOrder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "src"
        self.root.mkdir()
        # Create in non-sorted order: z, a, m
        (self.root / "z.txt").write_text("z\n")
        (self.root / "a.txt").write_text("a\n")
        (self.root / "m.txt").write_text("m\n")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "c.txt").write_text("c\n")
        (self.root / "sub" / "b.txt").write_text("b\n")
        self.cas = WorkspaceCAS()
        self.cas.surface = surface_from_host_identity()
        self.cas.default_uid = self.cas.surface.default_uid
        self.cas.default_gid = self.cas.surface.default_gid
        self.cas.ingest_tree(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ingest_canonical_sorted_order(self):
        # canonicalize_order_on_ingest → C-sorted
        self.assertEqual(self.cas.listdir(""), ["a.txt", "m.txt", "sub", "z.txt"])
        self.assertEqual(self.cas.listdir("sub"), ["b.txt", "c.txt"])

    def test_create_appends_order(self):
        self.cas.write_file("new.txt", b"n\n")
        self.assertEqual(
            self.cas.listdir(""), ["a.txt", "m.txt", "sub", "z.txt", "new.txt"]
        )

    def test_delete_removes_order(self):
        self.cas.unlink("m.txt")
        self.assertEqual(self.cas.listdir(""), ["a.txt", "sub", "z.txt"])

    def test_find_uses_dir_order(self):
        elig = classify("find . -type f -maxdepth 1")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "find . -type f -maxdepth 1", eligibility=elig)
        lines = [ln for ln in r.stdout.decode().splitlines() if ln]
        # ./a.txt ./m.txt ./z.txt in CAS order (sorted at ingest)
        self.assertEqual(lines, ["./a.txt", "./m.txt", "./z.txt"])

    def test_grep_r_admitted(self):
        elig = classify("grep -r -n 'a' .")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "grep -r -n 'a' .", eligibility=elig)
        self.assertEqual(r.exit_code, 0)
        self.assertIn(b"a.txt", r.stdout)

    def test_ls_l_fail_closed(self):
        # r3: long listing still unproven on symlink/meta edge cases → reject
        elig = classify("ls -l")
        self.assertFalse(elig.eligible)
        elig_a = classify("ls -a")
        self.assertTrue(elig_a.eligible)
        r, _ = interpret(self.cas, "ls -a", eligibility=elig_a)
        self.assertIn(b"a.txt", r.stdout)
        self.assertIn(b"z.txt", r.stdout)

    def test_materialize_order_linux_or_skip(self):
        dest = Path(self.tmp.name) / "mat2"
        stats = self.cas.materialize_cofs(dest, calibrate=True)
        self.assertGreater(stats["entries"], 0)
        problems = self.cas.verify_surface(dest)
        if sys.platform == "darwin":
            # APFS readdir is not creation-order; order check may fail.
            # Content must still exist.
            self.assertTrue((dest / "a.txt").exists())
            return
        self.assertEqual(problems, [], problems[:5])


class TestCoFSIncremental(unittest.TestCase):
    def test_delete_recreate_appends(self):
        cas = WorkspaceCAS()
        cas.write_file("a", b"1")
        cas.write_file("b", b"2")
        cas.write_file("c", b"3")
        self.assertEqual(cas.listdir(""), ["a", "b", "c"])
        cas.unlink("b")
        cas.write_file("b", b"2b")
        # re-create appends
        self.assertEqual(cas.listdir(""), ["a", "c", "b"])


if __name__ == "__main__":
    unittest.main()
