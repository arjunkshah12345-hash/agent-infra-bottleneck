"""r5: classifier admission must equal runtime acceptance (no silent fallback)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import EditorOp, classify, classify_editor_op
from lightpath.interp import LightPathReject, interpret, run_editor
from lightpath.swe_editor import SweEditorState, classify_swe_editor, run_swe_editor


def _seed_cas() -> WorkspaceCAS:
    cas = WorkspaceCAS()
    cas.write_file("a.txt", b"line1\nline2\nline3\n")
    cas.write_file("b.md", b"# hi\n")
    cas.write_file("mod.py", b"x = 1\n")
    cas.write_file("subdir/c.txt", b"c\n")
    cas.mkdir("emptydir")
    return cas


class TestEditAdmitEqualsRuntime(unittest.TestCase):
    def test_edit_always_rejected(self):
        ok, detail = classify_swe_editor("edit 1:1\nhello")
        self.assertFalse(ok)
        self.assertIn("unproven", detail)
        cas = _seed_cas()
        st = SweEditorState(current_file="a.txt", display_path="/workspace/a.txt")
        ok2, _ = classify_swe_editor("edit 1:1\nx\n", state=st)
        self.assertFalse(ok2)
        with self.assertRaises(LightPathReject):
            run_swe_editor(cas, st, "edit 1:1\nx\n")

    def test_dir_view_not_admitted(self):
        e = classify("editor:view emptydir")
        self.assertFalse(e.eligible)
        e2 = classify_editor_op("view", "subdir")
        self.assertFalse(e2.eligible)


class TestAdmitRuntimeProperty10k(unittest.TestCase):
    """For every admitted call in a 10k sample, runtime succeeds (no fallback)."""

    SAMPLE_N = 10_000

    def test_admitted_calls_never_fallback(self):
        rng = random.Random(0)
        cas = _seed_cas()
        admitted = 0
        admitted_but_fallback = 0
        failures: list[str] = []

        # Candidate pool: bash + OH editor + SWE editor (with/without state)
        bash_cmds = [
            "pwd",
            "cat a.txt",
            "head -n 2 a.txt",
            "tail -n 1 a.txt",
            "wc -l a.txt",
            "ls -1",
            "ls -a",
            "echo hello",
            "grep -n line a.txt",
            "sed -n '1,2p' a.txt",
            "cat a.txt | head -n 1",
            "find . -name '*.txt' -type f -maxdepth 2",
            "cd subdir && cat c.txt",
            # reject-expected noise
            "python -c 'print(1)'",
            "ls -l",
            "cat *.txt",
            "grep -P x a.txt",
            "edit 1:1\nbody\n",  # SWE edit without state → reject
            "find_file 'x'",
            "open mod.py",
            "open a.txt 1",
            "goto 1",
            "scroll_down",
            "scroll_up",
            "create new.txt",
            "search_file line",
            "search_dir line .",
            "editor:view a.txt",
            "editor:view subdir",
            "editor:view /etc/passwd",
        ]

        while admitted < self.SAMPLE_N:
            kind = rng.randrange(4)
            if kind == 0:
                cmd = bash_cmds[rng.randrange(len(bash_cmds))]
                elig = classify(cmd)
                if not elig.eligible:
                    continue
                admitted += 1
                try:
                    if cmd.startswith("editor:"):
                        interpret(cas, cmd, eligibility=elig)
                    elif classify_swe_editor(cmd)[0] or cmd.split()[0] in {
                        "open",
                        "goto",
                        "scroll_up",
                        "scroll_down",
                        "create",
                        "search_file",
                        "search_dir",
                        "edit",
                        "find_file",
                    }:
                        # SWE verbs admitted only with appropriate state for edit
                        st = SweEditorState(
                            current_file="a.txt",
                            display_path="/workspace/a.txt",
                            current_line=50,
                        )
                        # Re-check with state for edit
                        if cmd.startswith("edit"):
                            ok, _ = classify_swe_editor(cmd, state=st)
                            if not ok:
                                admitted -= 1
                                continue
                            run_swe_editor(cas, st, cmd)
                        else:
                            run_swe_editor(cas, st, cmd)
                    else:
                        interpret(cas, cmd, eligibility=elig)
                except LightPathReject as e:
                    admitted_but_fallback += 1
                    if len(failures) < 20:
                        failures.append(f"bash/swe {cmd!r}: {e}")
                except Exception as e:
                    admitted_but_fallback += 1
                    if len(failures) < 20:
                        failures.append(f"bash/swe {cmd!r}: {type(e).__name__}:{e}")
            elif kind == 1:
                # OH view/create/str_replace/insert
                action = rng.choice(["view", "str_replace", "create", "insert", "view_dir"])
                if action == "view":
                    path = rng.choice(["a.txt", "b.md", "mod.py", "subdir/c.txt"])
                    elig = classify_editor_op("view", path)
                    if not elig.eligible:
                        continue
                    admitted += 1
                    try:
                        run_editor(cas, EditorOp("view", path, {}))
                    except LightPathReject as e:
                        admitted_but_fallback += 1
                        failures.append(f"oh view {path}: {e}")
                elif action == "view_dir":
                    path = rng.choice(["subdir", "emptydir", "/workspace"])
                    elig = classify_editor_op("view", path)
                    if elig.eligible:
                        admitted += 1
                        try:
                            run_editor(cas, EditorOp("view", path, {}))
                        except LightPathReject as e:
                            admitted_but_fallback += 1
                            failures.append(f"oh view_dir {path}: {e}")
                elif action == "str_replace":
                    elig = classify_editor_op(
                        "str_replace", "a.txt", old_str="line2", new_str="LINE2"
                    )
                    if not elig.eligible:
                        continue
                    admitted += 1
                    # fresh cas so replace stays unique
                    cas2 = _seed_cas()
                    try:
                        run_editor(
                            cas2,
                            EditorOp(
                                "str_replace",
                                "a.txt",
                                {"old_str": "line2", "new_str": "LINE2"},
                            ),
                        )
                    except LightPathReject as e:
                        admitted_but_fallback += 1
                        failures.append(f"oh str_replace: {e}")
                elif action == "create":
                    name = f"new_{admitted}_{rng.randrange(1<<20)}.txt"
                    elig = classify_editor_op("create", name, file_text="x\n")
                    if not elig.eligible:
                        continue
                    admitted += 1
                    try:
                        run_editor(
                            cas, EditorOp("create", name, {"file_text": "x\n"})
                        )
                    except LightPathReject as e:
                        admitted_but_fallback += 1
                        failures.append(f"oh create: {e}")
                else:
                    elig = classify_editor_op(
                        "insert", "a.txt", insert_line=1, new_str="INS"
                    )
                    if not elig.eligible:
                        continue
                    admitted += 1
                    cas2 = _seed_cas()
                    try:
                        run_editor(
                            cas2,
                            EditorOp(
                                "insert",
                                "a.txt",
                                {"insert_line": 1, "new_str": "INS"},
                            ),
                        )
                    except LightPathReject as e:
                        admitted_but_fallback += 1
                        failures.append(f"oh insert: {e}")
            elif kind == 2:
                # SWE open/goto/scroll with state
                st = SweEditorState(root_display="/workspace", current_line=50)
                cmd = rng.choice(
                    [
                        "open a.txt",
                        "open a.txt 2",
                        "open mod.py",
                        "create zzz_unique.txt",
                        "goto 1",
                        # scroll/search fail-closed in r5 (trajectory GT)
                        "scroll_down",
                        "search_file line a.txt",
                    ]
                )
                # Need open file for goto
                if cmd.startswith("goto"):
                    run_swe_editor(cas, st, "open a.txt")
                ok, _ = classify_swe_editor(cmd, state=st)
                if not ok:
                    continue
                admitted += 1
                try:
                    run_swe_editor(cas, st, cmd)
                except LightPathReject as e:
                    admitted_but_fallback += 1
                    failures.append(f"swe {cmd}: {e}")
            else:
                # SWE edit: half py (must reject), half txt (must admit+run)
                st = SweEditorState(root_display="/workspace", current_line=50)
                if rng.random() < 0.5:
                    st.current_file = "mod.py"
                    st.display_path = "/workspace/mod.py"
                    cmd = "edit 1:1\nx=2\n"
                    ok, _ = classify_swe_editor(cmd, state=st)
                    if ok:
                        admitted += 1
                        try:
                            run_swe_editor(cas, st, cmd)
                        except LightPathReject as e:
                            admitted_but_fallback += 1
                            failures.append(f"swe edit py should not admit: {e}")
                    # not admitted → OK, don't count
                else:
                    st.current_file = "a.txt"
                    st.display_path = "/workspace/a.txt"
                    cmd = "edit 1:1\nZZ\n"
                    ok, _ = classify_swe_editor(cmd, state=st)
                    if not ok:
                        continue
                    admitted += 1
                    cas2 = _seed_cas()
                    st2 = SweEditorState(
                        current_file="a.txt",
                        display_path="/workspace/a.txt",
                        current_line=50,
                    )
                    try:
                        run_swe_editor(cas2, st2, cmd)
                    except LightPathReject as e:
                        admitted_but_fallback += 1
                        failures.append(f"swe edit txt: {e}")

        self.assertEqual(admitted, self.SAMPLE_N)
        self.assertEqual(
            admitted_but_fallback,
            0,
            msg=f"admitted-but-fallback={admitted_but_fallback} examples={failures}",
        )


if __name__ == "__main__":
    unittest.main()
