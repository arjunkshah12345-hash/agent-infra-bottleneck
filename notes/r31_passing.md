# R3-1 TipRTS on PASSING patches — jp-reward-rts2

Kernel: private `KAGGLE_USER/jp-reward-rts2` (COMPLETE, CPU, ~1246 s). Code: `bench/r31_rts/kaggle_kernel_passing.py`. Artifacts: `results/r31_rts2/results/{aggregate,summary,rows,mutations}`. Resume of crashed poll/download; results already present after COMPLETE.

---

## Claim under test

Exact regression-test selection (RTS) for SWE RL binary reward on **passing** patches:

1. Trace per-test **read sets at base** (executed `.py` via profile/coverage/modules, `open`/`importlib`, plus structural: test file, conftest chain, pytest.ini / pyproject.toml / setup.cfg / tox.ini / setup.py).
2. If patch adds/deletes/renames files, touches config, or intersects a test’s dependency set → run that test; else reuse base outcome.
3. Ground truth = full F2P+P2P on patched repo.
4. Amortize tracing over **8** rollouts (also report ×1).

**Data.** ≥40 pip-only SWE-rebench tasks; patches = `resolved==1` OpenHands `model_patch` + gold `patch` from `nebius/SWE-rebench`.

**Kills.** (a) any reward mismatch; (b) any mutation false skip; (c) mean amort×8 savings &lt;30% on passing patches.

---

## Results

| Quantity | Value |
|----------|------:|
| Tasks ok / attempted | **44 / 48** |
| Patches evaluated | **147** (104 resolved + 43 gold) |
| Passing patches (`gt_reward==1`) | **0** |
| Reward agreement | **100%** (0 mismatches) |
| Per-test outcome agreement (RTS-assigned) | **100%** (147/147) |
| Mean P2P skip rate | **0.0%** |
| Early-exit fraction | **100%** (all `gtR=rtsR=0`) |
| Mean eval-time saved (amort ×8) | **28.6%** |
| 95% bootstrap CI (×8) | **[27.7%, 29.4%]** |
| Mean saved (amort ×1) | **−413%** (trace dominates) |
| Empty read sets | **0 / 720** traced tests |
| Mutations done / false skips | **0 / 0** (never entered) |
| Wall | ~20.8 min |
| **Verdict** | **KILL** |

Kill trigger: `kill_mean_save_lt_30pct=true` (28.6% &lt; 30%). Reward mismatch and false-skip kills did **not** fire (false-skip untested).

---

## Why TipRTS still was not exercised

Same structural failure mode as `notes/r31_falsification.md`, despite cohort redesign:

1. **Every patch early-exited on F2P** → P2P selector never scheduled → skip rate 0.
2. **Gold patches also scored `gt_reward=0`** (43/43). Harness did not realize “pass-by-construction” labels under this CPU pip-only setup (install fidelity, nodeid/junit matching, or skipped→fail policy). So the intended passing cohort never materialized.
3. **Mutation false-skip probe** requires a passing patch (`last_passing_patch`); with 0 passers → **0/200 mutations**.
4. Tracing **did** improve vs round-1: empty reads **0/720** (mean ~4 reads/test). Fail-closed empty-set bias is gone; the blocker is absence of reward=1 patches, not empty deps.

Savings that appear (~28.6% ×8) are **only F2P early-exit** on short failing GT runs, with amortized base-trace overhead large relative to short `t_gt` — hence also the −413% ×1 figure. Not a TipRTS P2P-reuse measurement.

---

## Interpretation vs kill criteria

| Gate | Result | Notes |
|------|--------|-------|
| Reward mismatch | Pass (0) | Only failing early-exit paths compared |
| False skip (200 mutations) | **Not run** | Counts as 0 false skips; does **not** clear the gate scientifically |
| Savings ≥30% on **passing** patches | **FAIL** | Fallback used all 147 failing rows; mean 28.6% &lt; 30% |
| Combined | **KILL** | Pre-registered savings kill |

**R3-1 DepReward/TipRTS on passing patches: KILL / still unvalidated.** Need an env-faithful passing cohort (or offline GT labels) before P2P skip correctness or mutation false-skip rates can be measured.

---

## Assumptions for human review

- Username never written into repo files; metadata uses `KAGGLE_USER` placeholder; push script injects live config username.
- Kernel leftovers (`golden/`, etc.) bloated Kaggle outputs; local `results/r31_rts2/results/*` are the COMPLETE aggregate (cleanup at end of script may not have run before session export).
- `outcome_compared_tests=147` ≈ one early-exit F2P assignment per patch, not full-suite per-test audit.
- Skipped junit cases counted as fail in GT batch parser — may contribute to gold `gt_reward=0`.
