# IC3 light-path round 6 — editor scale fidelity + proven-only + realistic cost

Date: 2026-12-16. Code: `proto/lightpath/` + `bench/editor_fidelity/`.  
Private kernels (username only at push time): `KAGGLE_USER/jp-editor-fidelity-r6`,
`KAGGLE_USER/jp-lightpath-coverage` (prior). Never commit the Kaggle username.

## Goal (deciding validation)

External r4 audit: 86% of light admits are editor, but exactness evidence was
bash-only (43,424); only 21 editor admits end-to-end; r5 proven-only dropped
coverage to 37.01% (NO-GO); fidelity harness `cd foo && ls` corrupted cwd;
economics priced light calls at $0 / 2 ms.

Gates unchanged (`notes/08_EXPERIMENT_PREREGISTRATION.md` §IC3-sim):
activations ≥50% down, cost∨VM-s ≥30% down, lat p95 ≤+50 ms vs B*.

## 1. Editor correctness at scale (FRESH held-out)

**Slice:** EVAL = `sha1(instance_id)` odd; within EVAL, FRESH = `sha1[-2]` odd
(disjoint from debug). Reconstruct file state from base commit; stop at first
`bash_may_mutate` bash call. Wrappers: `bench/editor_fidelity/wrappers.md`.

| Framework | Compared (n) | Exact match | Rate | Categories compared |
|-----------|-------------:|------------:|-----:|---------------------|
| OpenHands | **10,000** | 9,789 | **97.89%** | admitted `view`/`create` only (`str_replace`/`insert` fail-closed) |
| SWE-agent | **10,003** | 9,853 | **98.50%** | `open`/`goto`/`create` (`scroll`/`search`/`edit`/`find_file` fail-closed) |

OH FRESH detail (`results/editor_fidelity_r6/fresh_oh.json`):

| Category | n | Exact | Rate |
|----------|--:|------:|-----:|
| oh_view | 9,959 | 9,748 | 97.88% |
| oh_create | 41 | 41 | 100%† |

†`oh_create` has zero mismatches but **n=41 ≪ 10,000** — does not meet the
≥10k bar for proven-only admission.

SWE FRESH detail (`results/editor_fidelity_r6/fresh_swe.json`):

| Category | n | Exact | Rate |
|----------|--:|------:|-----:|
| swe_open | 5,080 | 4,978 | 97.99% |
| swe_create | 2,982 | 2,961 | 99.30% |
| swe_goto | 1,941 | 1,914 | 98.61% |

**Wrappers stripped (source-referenced):**

- **OpenHands:** none — trajectory tool content is sandbox stdout
  (`openhands-aci` `OHEditor._make_output` @ `3fe8edb…`). See `wrappers.md`.
- **SWE-agent v0.7.0:** strip `next_step_template` footer
  `(Open file: …)\n(Current directory: …)\nbash-$` only
  (`SWE-agent` tag `v0.7.0` `config/default.yaml`); regex in
  `fidelity_lib.SWE_FOOTER` / `strip_swe_footer`.

**`cd` harness fix + regression:** `parse_cd` / `bash_may_mutate` treat
`cd PATH && <read-only>` as cwd update + continue (never PATH=`foo && ls`).
Tests: `proto/lightpath/tests/test_r6_cd_compound.py` (5 OK).

**Proven-only eligibility:** no editor category has zero mismatches **and**
n≥10,000 on FRESH (OH view 211 mismatches; SWE open/goto/create all mismatch;
OH create exact but n=41).

## 2. Proven-only coverage (audited denom 415,995)

**Rule:** count as light only op types with **zero mismatches** on (1) and
bash ops with CoFS 100% exact (r4: 43,424/43,424).

No editor category qualifies. Editor numerator → **0**.

| Framework | Runs | Sandbox calls | All (micro) | Bash | Editor | All per-run mean [95% CI] |
|-----------|-----:|--------------:|------------:|-----:|-------:|---------------------------|
| OpenHands | 5,000 | 297,060 | **9.73%** | 17.80% | **0%** | 9.47% [9.33, 9.61] |
| SWE-agent | 5,000 | 118,935 | **3.20%** | 10.20% | **0%** | 2.45% [2.23, 2.65] |
| **Pooled** | **10,000** | **415,995** | **7.87%** | **16.38%** | **0%** | 5.96% [5.81, 6.11] |

vs r5 (fail-closed but still counting unproven-exact view/open mass):
**37.01% → 7.87%** all-tools. Denominator unchanged (audited).

Artifacts: `results/lightpath_coverage_r6/{coverage_summary,coverage_for_economics}.json`.

## 3. Realistic light-path cost

Measured on host prototype (`bench/ic3_sim/measure_lightpath_cost.py` →
`results/lightpath_cost_r6/measurement.json`): interpreter + CAS reads/writes;
$ = host-CPU amortization + object-store GET + tip sync on creates.

| Quantity | Prereg placeholder | Measured primary |
|----------|-------------------:|-----------------:|
| Light latency (mix mean) | 2.0 ms | **1.13 ms** |
| Light latency (mix p95) | — | 2.10 ms |
| CPU / call | — | 0.87 ms |
| \(P_{light}\) $/call | **$0** | **1.78×10⁻⁷** |

`bench/ic3_sim/ic3_sim.py` now charges `P_LIGHT_PER_CALL × n_light` and uses
measured `LIGHT_LAT_S` when `results/lightpath_cost_r6/measurement.json` exists.

## 4. IC3-sim economics vs B* (unchanged gates)

Measured light fraction = proven-only **coverage_all_tools = 7.87%**.  
Remap: `results/ic3_sim_r6_cov/`.

| | B* | IC3 | Δ vs B* |
|--|---:|----:|--------:|
| Activations / run | 42.74 | 39.41 | **−7.8%** |
| VM-seconds / run | 5.50 | 5.48 | −1.4% |
| Cost $ / run | 4.73e-4 | 4.40e-4 | **−7.1%** |
| lat p95 Δ ms | | | **0.0** |

| Gate | Result |
|------|--------|
| act ≥ 50% vs B* | **FAIL** (7.8%) |
| vm∨cost ≥ 30% | **FAIL** (cost 7.1%) |
| lat p95 ≤ +50 ms | **PASS** |
| think sensitivity {2,5,10,20}s holds (1)–(2) | **FAIL** |

\(P_{light}\) sensitivity (cost reduction vs B*): ×0.1 → 7.2%; ×1 → 7.1%;
×10 → 5.9% — still far below 30%. Latency gate insensitive (measured light
lat ≈1 ms ≪ 55 ms resume).

### Verdict: **NO-GO**

Proven-only editor fidelity eliminates the editor mass that drove r4/r5
coverage. Bash-only light (~7.9% of sandbox calls) cannot clear the
activation or cost gates. Realistic \(P_{light}\) does not change the
verdict (too small vs VM/resume terms at this coverage). Do not cite r4 GO
or r5 37% under the r6 proven-only numerator.

## Practical notes

- To restore GO: need editor verb formats that are **byte-exact at ≥10k FRESH
  with zero mismatches** (likely further fail-closed + format fixes on
  OH view / SWE open), without reopening admit≠runtime.
- Bash CoFS 100% exact (r4) still stands; r6 did not re-litigate shell diffs.
- Local FRESH runs completed at ≥10k/framework. Private kernel
  `KAGGLE_USER/jp-editor-fidelity-r6` also pushed (`is_private: true`).

## How to re-run

```bash
PYTHONPATH=proto:bench/editor_fidelity python3 -m unittest lightpath.tests.test_r6_cd_compound -q
PYTHONPATH=proto python3 bench/ic3_sim/measure_lightpath_cost.py
PYTHONPATH=proto:bench/editor_fidelity python3 bench/editor_fidelity/local_run.py \
  --slice fresh --fw both --target 10000 --out results/editor_fidelity_r6/fresh.json
PYTHONPATH=proto python3 bench/editor_fidelity/recompute_proven_coverage_r6.py
PYTHONPATH=bench/ic3_sim:bench/heldout python3 bench/heldout/recompute_ic3_economics.py
# private; username from `kaggle config view` only at push:
bash bench/editor_fidelity/push_kaggle_fidelity_r6.sh
```
