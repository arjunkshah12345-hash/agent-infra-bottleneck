# IC3 light-path r4 — independent audit

Date: 2026-12-14. Auditor did **not** author `proto/lightpath`.  
Writes: this note + `bench/audit_r4/*` + `results/audit_r4/*`. No `proto/` edits.  
Private kernel placeholder: `KAGGLE_USER/jp-audit-r4` (`is_private: true`). Username never written here.

## Claim under audit

`notes/ic3_build_report_r4.md`: 100% exact-match (43,424/43,424 eligible); authoritative
coverage “92.9% pooled (OH 92.31%, SWE 93.86%)” vs r3 35.1%; GO economics
(act −55.4%, cost −53.4% vs B*). Red flags: category arithmetic; 2.6× jump.

## 1. Coverage: numerator / denominator (r3 vs r4)

**Definition (identical in r3 and r4 kernels):** micro share of **all sandbox tool
calls** (OpenHands `str_replace_editor` + `execute_bash`; SWE editor verbs + bash;
**exclude** think/finish/submit) admitted by the classifier. Bootstrap CIs over
**runs** (B=2000). EVAL: `sha1(instance_id)` odd; 5,000 runs/framework.

| | r3 | r4 (claimed) | r4 recomputed (runs + `jp-audit-r4`) |
|--|---:|-------------:|--------------------------------------:|
| Sandbox calls (denom) | 415,995 | 415,995 | 415,995 |
| Light admits (num) | 145,971 | 233,550 | 233,550 |
| Pooled **all-tools** | **35.09%** | **56.14%** | **56.14%** |
| Pooled bash | 10.86% | 16.38% | 16.38% |
| Pooled **editor** | 57.48% | **92.90%** | **92.90%** |
| OH all / bash / editor | 47.80 / 10.91 / 92.31 | 51.57 / 17.80 / 92.31 | identical |
| SWE all / bash / editor | 3.35 / 10.65 / 0.00 | 67.57 / 10.20 / 93.86 | identical |
| Per-run all mean [95% CI] | 24.81% [24.34, 25.29] | 61.04% [60.68, 61.38] | same |

**Denominator did not change.** Linewise compare of
`results/lightpath_coverage_r3|r4/coverage_runs.jsonl`: 0 mismatches on
`(fw, instance_id, n, n_bash, n_editor)` across 10,000 runs. Independent kernel
`jp-audit-r4` matched `coverage_runs.jsonl` light counts **exactly** (0 linewise
diffs). Raw per-call records were not persisted by the coverage kernel; audit
kernel re-streamed EVAL trajectories with the r4 classifier unchanged.

**Category arithmetic red flag — REFUTED as a denom bug.** Columns are not
additive. Weighted identity holds:

`all = (bash_calls·bash% + editor_calls·editor%) / sandbox_calls`

e.g. OH: `(162445·17.80% + 134615·92.31%) / 297060 = 51.57%`. The misread
“51.57% + 17.80% ≠ 92.31%” swaps **All** vs **Editor**.

**“92.9% pooled” / “2.6× jump” — PRESENTATION ERROR, not the economics input.**

- 92.9% / 92.31% / 93.86% are **editor-only** rates.
- Authoritative all-tools is **56.14%** (report economics section +
  `coverage_for_economics.json`).
- True all-tools lift: 35.09% → 56.14% = **1.60×** (not 2.6×).
- 2.65× appears only if one divides editor 92.9% by r3 all-tools 35.1%.
- Lift decomposition (light call counts): SWE editor **0 → 76,557**; bash
  +11,022; OH editor **unchanged** at 124,267. SWE editor admit is the jump.

**Residual classifier gap:** `classify_swe_editor("edit …")` returns admit even
for `*.py`, but runtime `run_swe_editor` fail-closes flake8-gated `.py` edits.
Coverage numerator follows **classify** (same as r4 kernel), so a slice of SWE
`edit` may be counted light though serve-time would go heavy. Magnitude not
fully counted in saved aggregates; directional bias = slight **overstatement**
of SWE editor / pooled all-tools. Unlikely to move pooled below ~55% given
open/goto/scroll dominance, but it is a real measurement defect.

## 2. Exactness (43,424 eligible + 300 real admits)

### Differential (CoFS × EVAL cmds)

`results/lightpath_diff_r4/summary.json`: **43,424 / 43,424 exact (100%)**, 0
mismatches. Stratified sample of 300 eligible DIFF rows: **0 mismatches**.

**Not proportional to real light usage.** Diff eligible mix is bash-only
(`grep` 13.9k, `wc`/`sed`/`head`/`tail` ~6.3k each, `cat` 3.2k, …). **Zero**
SWE `open`/`goto`/`scroll`/`search_*` and **zero** OH `view` among eligible.
Yet **86.0%** of real light admits are editor (200,824 / 233,550). So the 100%
exact-match claim does **not** cover the categories that dominate coverage.

### Stratified 300 admitted **real** calls (`jp-audit-r4`)

Sampled from EVAL trajectories while recomputing coverage; strata include
`oh_view`, `swe_open`/`goto`/`scroll_*`/`search_*`/`create`/`edit`, and bash
progs. Rescored locally (kernel path/cwd/prompt harness caused 5 false
mismatches):

| Outcome | n |
|---------|--:|
| checked, match | **21** |
| checked, mismatch | **0** |
| windowed / unreconstructable (format markers OK when present) | 78+ |
| bash admit-only (no tip checkout for GNU) | 112 |
| skip (OH mutators / `swe_edit` session) | 52 |

No confirmed content mismatch after rescoring. **Limitation:** only 21/300 were
fully reconstructable end-to-end (complete SWE file windows). OH `view` in the
sample was windowed/unreconstructable; GNU bash re-exec not available without
CoFS tips. Diff 100% remains the strong bash fidelity result; editor fidelity
rests on those 21 + unit tests (`TestSweEditorOpen`) + format checks—not on the
43,424 pool.

## 3. Economics (prereg gates, audited coverage)

Recomputed with `bench/ic3_sim` remapper at audited **coverage_all_tools =
56.14%** → `results/audit_r4/economics_audited.json` (matches
`results/ic3_sim_r4_cov`).

| | B* | IC3 | Δ |
|--|---:|----:|--:|
| Activations / run | 42.74 | 19.46 | **−55.37%** |
| VM-seconds / run | 2.77 | 2.65 | −19.60% |
| Cost $ / run | 4.50e-4 | 2.17e-4 | **−53.41%** |
| lat p95 Δ ms | | | **−0.08** |

Gates (`notes/08_EXPERIMENT_PREREGISTRATION.md` §IC3-sim):

| Gate | Result |
|------|--------|
| act ≥ 50% vs B* | **PASS** (55.4%; CI lower ≈ 55.2%) |
| vm ∨ cost ≥ 30% | **PASS** (cost 53.4%) |
| lat p95 ≤ +50 ms | **PASS** |

Economics used **56.14% all-tools**, not 92.9% editor—GO numbers are consistent
with the correct coverage series.

## Verdict: **PARTIALLY CONFIRMED**

| Claim piece | Status |
|-------------|--------|
| Denom stable; all-tools 56.14%; CIs | **CONFIRMED** (independent kernel) |
| “92.9% pooled” as all-tools / 2.6× jump | **REFUTED** (editor metric; true lift 1.60×) |
| Category % “don’t sum” | **REFUTED** (weighted identity) |
| 43,424/43,424 exact | **CONFIRMED** for bash CoFS only |
| Exactness covers real editor usage | **NOT CONFIRMED** (0 editor in diff eligible; 21/300 real reconstructable) |
| GO economics at 56.14% | **CONFIRMED** |
| SWE `edit` classify vs runtime | **OPEN DEFECT** (possible mild overcount) |

**Bottom line:** GO at ~56% all-tools stands; do not cite 92.9% as sandbox-wide
coverage. Exact-match 100% does not underwrite the SWE/OH editor mass that drove
the r3→r4 lift.

## Artifacts

- `bench/audit_r4/` — `kaggle_kernel_audit.py`, `push_kaggle_audit.sh`,
  `recompute_from_runs.py`, builders
- `results/audit_r4/coverage_recompute.json`, `economics_audited.json`,
  `exactness_rescored.json`
- `results/audit_r4/kaggle/audit_summary.json`, `exactness_sample.jsonl`,
  `audit_runs.jsonl`
