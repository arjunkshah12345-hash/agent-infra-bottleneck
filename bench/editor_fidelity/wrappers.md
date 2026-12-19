# Framework wrappers stripped for editor fidelity (r5/r6)

Evidence-backed. Only strip wrappers added **outside** the sandbox tool
stdout. The tool’s own formatting is part of ground truth.

## OpenHands / openhands-aci

Source: `All-Hands-AI/openhands-aci` `openhands_aci/editor/editor.py`
(`OHEditor._make_output`, `create`, `str_replace`) at commit
`3fe8edb8825ed301652278e9e2ef916d57e33d47`.

- File view / snippet body **is** tool stdout (header
  `Here's the result of running \`cat -n\` on {path}:` + 6-wide + TAB lines).
- **No outside-sandbox wrapper** in trajectory `role=tool` content for
  `str_replace_editor` — compare lightpath stdout to logged content
  byte-for-byte with **zero** stripping.
- Directory view uses a separate `find -L` format → fail closed (not light).
- r5/r6: `str_replace` / `insert` remain fail-closed (fresh-slice exact-match
  unproven); only admitted `view` (file-like paths) and `create` are compared
  when eligible.

## SWE-agent v0.7.0

Source: `SWE-agent/SWE-agent` tag `v0.7.0` `config/default.yaml`:

```yaml
next_step_template: |-
  {observation}
  (Open file: {open_file})
  (Current directory: {working_dir})
  bash-$
```

- `{observation}` = raw command stdout from the sandbox (editor scripts in
  `config/commands/defaults.sh` / `search.sh`).
- Footer lines are **template-only** (outside sandbox). Strip with:

```regex
\n\(Open file: [^\n]*\)\n\(Current directory: [^\n]*\)\nbash-\$\s*$
```

Implementation: `bench/editor_fidelity/fidelity_lib.py` `SWE_FOOTER` /
`strip_swe_footer`.

- Empty-output template (`Your command ran successfully...`) is also
  outside sandbox; if present after strip failure, treat as empty
  observation (not an editor compare).
- r5/r6 fail-closed (not compared as light admits): `scroll_up` /
  `scroll_down` / `search_file` / `search_dir` / `edit` / `find_file`.
  Compared when admitted: `open` / `goto` / `create`.

## Harness stop rule (r5/r6)

Replay admitted editor ops only; stop a run at the first
`bash_may_mutate` call (`fidelity_lib.bash_may_mutate`). Compound
`cd PATH && <read-only>` updates cwd via `parse_cd` (path token only —
never the `&&` tail); mutating remainders stop verification.
Regression: `proto/lightpath/tests/test_r6_cd_compound.py`.
