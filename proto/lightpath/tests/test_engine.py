"""Engine handoff round-trip: light edit → heavy sees it → light reads backend writes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.engine import LocalContainerBackend, Session


class TestEngineHandoff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "ws"
        root.mkdir()
        (root / "note.txt").write_text("alpha\n")
        self.cas = WorkspaceCAS()
        self.cas.ingest_tree(root)
        # Force non-bwrap path for portability on macOS
        self.session = Session(
            self.cas, backend=LocalContainerBackend(use_bwrap=False)
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_light_edit_then_heavy_sees(self):
        # r5: str_replace fail-closed; create remains a proven light mutator.
        r = self.session.editor("create", "from_light.txt", file_text="beta\n")
        self.assertEqual(r.via, "light")
        self.assertEqual(r.exit_code, 0)
        # Force heavy with python so backend materializes CAS tip including the create.
        r2 = self.session.exec("python3 -c \"print(open('from_light.txt').read())\"")
        self.assertEqual(r2.via, "vm")
        self.assertEqual(r2.exit_code, 0)
        self.assertIn(b"beta", r2.stdout)
        self.assertEqual(self.session.counters.light_hits, 1)
        self.assertEqual(self.session.counters.vm_activations, 1)

    def test_heavy_write_visible_to_light(self):
        r = self.session.exec(
            "python3 -c \"open('from_vm.txt','w').write('vmdata\\n')\""
        )
        self.assertEqual(r.via, "vm")
        self.assertEqual(r.exit_code, 0)
        r2 = self.session.exec("cat from_vm.txt")
        self.assertEqual(r2.via, "light")
        self.assertEqual(r2.stdout, b"vmdata\n")

    def test_counters(self):
        self.session.exec("pwd")
        self.session.exec("ls")
        self.session.exec("false")  # unsupported? false is unsupported → vm
        self.assertGreaterEqual(self.session.counters.light_hits, 2)
        self.assertGreaterEqual(self.session.counters.vm_activations, 1)


class TestAdversarial(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "ok.txt").write_text("ok\n")
        # binary
        (root / "bin.dat").write_bytes(b"\x00\x01\xff\xfe")
        # permission: we can't easily make unreadable in CAS; simulate via mode
        self.cas = WorkspaceCAS()
        self.cas.ingest_tree(root)
        # huge file policy — write large overlay entry
        self.cas.write_file("huge.txt", b"x" * (2_000_000))

    def tearDown(self):
        self.tmp.cleanup()

    def test_symlink_escape_rejected_on_read(self):
        self.cas.symlink("/etc/passwd", "escape")
        from lightpath.classify import classify
        from lightpath.interp import interpret

        elig = classify("cat escape")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "cat escape", eligibility=elig)
        self.assertEqual(r.exit_code, 1)
        self.assertIn(b"Permission denied", r.stderr)

    def test_dotdot_in_command_path(self):
        from lightpath.classify import classify
        from lightpath.interp import interpret

        # ../ outside — norm rejects
        elig = classify("cat ../outside")
        if elig.eligible:
            r, _ = interpret(self.cas, "cat ../outside", eligibility=elig)
            self.assertNotEqual(r.exit_code, 0)
        else:
            self.assertFalse(elig.eligible)

    def test_binary_cat(self):
        from lightpath.classify import classify
        from lightpath.interp import interpret

        elig = classify("cat bin.dat")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, "cat bin.dat", eligibility=elig)
        self.assertEqual(r.exit_code, 0)
        self.assertEqual(r.stdout, b"\x00\x01\xff\xfe")

    def test_non_utf8_name(self):
        # CAS path keys are str; surrogate-escaped names
        weird = "café.txt"
        self.cas.write_file(weird, b"cafe\n")
        from lightpath.interp import interpret
        from lightpath.classify import classify

        elig = classify(f"cat {weird}")
        self.assertTrue(elig.eligible)
        r, _ = interpret(self.cas, f"cat {weird}", eligibility=elig)
        self.assertEqual(r.stdout, b"cafe\n")


if __name__ == "__main__":
    unittest.main()
