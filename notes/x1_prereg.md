# X1 pre-registration: cross-agent work reuse

**Status:** pre-registered before any result inspection.  
**Date:** 2026-12-16  
**Compute:** private Kaggle kernel `KAGGLE_USER/jp-x1-reuse` (username substituted only at push time).  
**Data:** `nebius/SWE-rebench-openhands-trajectories`, `nebius/SWE-agent-trajectories`.

## Hypothesis

Independent agent runs on the same task (same `instance_id`, same repo) repeat so much discovery work that sharing that work across agents could remove a large share of agent steps. Agent steps are the expensive unit (each is an LLM call).

## Unit definitions

- **Task group:** all runs sharing the same `instance_id`.
- **Run order:** within each task group, runs are processed in a fixed seeded random order (`SEED=0`).
- **Step:** a single tool call (OpenHands tool call, or SWE-agent action).
- **Normalize (for coverage keys):** collapse all whitespace to single spaces; for editor `view` calls, strip trailing line-range arguments (e.g. `view path` without start/end line).

## What can be covered

A step in run *k* is **covered** only if its normalized form already appeared in some earlier run of the same task group, **and** it falls in one of:

**(a) Pre-edit read-only discovery**  
Read-only steps (editor `view`, or q1-classified read-only shell) that occur **before the run’s first write/edit** (first mutating editor command or mutating shell). The exploration phase ends at that first write.

**(b) Environment probes (exact text)**  
Regardless of phase, only when the normalized command text exactly matches a prior sibling step:
- directory probes: `ls` / `find` / `tree` (and close variants as classified)
- test discovery commands
- reproduce-script runs

All other steps (writes, non-matching heavy commands, post-edit reads) are **not** covered even if text-identical.

## Metrics (both frameworks; run-weighted mean and step-weighted total)

| ID | Definition |
|----|------------|
| **M1** | covered steps / all steps |
| **M2** | steps before first edit / all steps (exploration share) |
| **M3** | covered steps in exploration phase / exploration steps |
| **M4** | same as M1, but siblings drawn from **other tasks in the same repo** (not same `instance_id`) |

**Sensitivity:** token-weighted M1 using approximate per-step context length (`assistant_chars // 4`) when present.

**Repo extraction for M4:** from `instance_id` (`owner__repo-issue…` → `owner/repo`).

## Gate (GO → live A/B)

**GO** iff **step-weighted M1 ≥ 30% in at least one framework** AND **M3 ≥ 50%** (step-weighted M3 in that same framework, unless otherwise noted: use step-weighted for both).

**Any other result → NO-GO.**

## Caveat (mandatory)

Covered steps are an **upper bound** on removable LLM calls: an agent given shared knowledge might still re-check it.

## Analysis plan (locked)

1. Stream parquet via `hf_hub_download` with HF cache under `/tmp` (pattern from `bench/ic3_sim/extract_traces.py`).
2. Reuse that file’s q1 shell classifier.
3. Emit `results/x1_reuse/summary.json` + kernel log; do not inspect metrics until this file is committed.
