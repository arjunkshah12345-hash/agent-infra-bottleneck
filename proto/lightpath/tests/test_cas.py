"""CAS overlay semantics."""

from __future__ import annotations

import io
import json
import gzip
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS, _norm_path


class TestNormPath(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(_norm_path("a/b"), "a/b")
        self.assertEqual(_norm_path("./a/./b"), "a/b")
        self.assertEqual(_norm_path("a/../b"), "b")

    def test_escape(self):
        with self.assertRaises(ValueError):
            _norm_path("../x")
        with self.assertRaises(ValueError):
            _norm_path("a/../../x")


class TestCAS(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.txt").write_text("hello\n")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.txt").write_text("world\n")
        self.cas = WorkspaceCAS()
        self.cas.ingest_tree(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read(self):
        self.assertEqual(self.cas.read_bytes("a.txt"), b"hello\n")
        self.assertEqual(self.cas.read_bytes("sub/b.txt"), b"world\n")

    def test_overlay_write(self):
        self.cas.write_file("a.txt", b"edited\n")
        self.assertEqual(self.cas.read_bytes("a.txt"), b"edited\n")
        # base unchanged in store sense — overlay wins
        self.assertIn("a.txt", self.cas.overlay)

    def test_overlay_delete(self):
        self.cas.unlink("sub/b.txt")
        self.assertFalse(self.cas.exists("sub/b.txt"))
        with self.assertRaises(FileNotFoundError):
            self.cas.read_bytes("sub/b.txt")

    def test_listdir(self):
        names = self.cas.listdir("")
        self.assertEqual(sorted(names), ["a.txt", "sub"])
        self.assertEqual(self.cas.listdir("sub"), ["b.txt"])

    def test_snapshot_and_export(self):
        snap = self.cas.snapshot()
        self.cas.write_file("c.txt", b"new\n")
        self.cas.unlink("a.txt")
        blob, deleted = self.cas.export_overlay_tar_gz(since=snap)
        self.assertTrue(any("a.txt" in d for d in deleted))
        # tar portion is before gzip trailer — open as tar until gzip fails
        # p6 concatenates tar.gz + gzip(json); tarfile reads until end of gzip member stream
        bio = io.BytesIO(blob)
        # Find split: try decompressing from end
        # Simpler: just verify we can list members by reading tar from start
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            names = [m.name for m in tf.getmembers()]
        self.assertTrue(any("c.txt" in n for n in names))

    def test_materialize_roundtrip(self):
        self.cas.write_file("c.txt", b"new\n")
        dest = Path(self.tmp.name) / "out"
        self.cas.materialize(dest)
        self.assertEqual((dest / "c.txt").read_bytes(), b"new\n")
        self.assertEqual((dest / "a.txt").read_bytes(), b"hello\n")

    def test_symlink_escape_read(self):
        self.cas.symlink("/etc/passwd", "link")
        with self.assertRaises(PermissionError):
            self.cas.read_bytes("link")


if __name__ == "__main__":
    unittest.main()
