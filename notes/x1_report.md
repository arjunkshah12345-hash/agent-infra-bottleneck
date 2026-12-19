# X1 report: cross-agent work reuse

**Pre-reg:** `notes/x1_prereg.md` (committed before results).  
**Prior art:** `notes/x1_priorart.md`.  
**Artifacts:** `results/x1_reuse/summary.json`, `results/x1_reuse/kernel.log`, `bench/x1_reuse/`.  
**Sample:** 8,000 OpenHands + 8,000 SWE-agent runs; `SEED=0`.

## Metrics

| Framework | weight | M1 (covered/all) | M2 (explore/all) | M3 (covered explore/explore) | M4 (other-task same-repo) | M1 token-wtd |
|-----------|--------|------------------|------------------|------------------------------|---------------------------|--------------|
| OpenHands | run | 4.3% | 9.8% | 33.8% | 3.7% | — |
| OpenHands | step | **4.0%** | 9.0% | **31.4%** | 3.6% | 4.7% |
| SWE-agent | run | 22.4% | 20.9% | 70.3% | 4.9% | — |
| SWE-agent | step | **15.1%** | 13.5% | **53.1%** | 4.3% | 9.8% |

Ingest context: OH median runs/task in this stream sample = 1 (71% of runs still sit in ≥2-run tasks); SWE median = 16.

## Gate

Rule: step-weighted **M1 ≥ 30%** in ≥1 framework **AND** **M3 ≥ 50%**.

| Framework | M1 ≥ 30% | M3 ≥ 50% | Pass |
|-----------|----------|----------|------|
| OpenHands | no (4.0%) | no (31.4%) | no |
| SWE-agent | no (15.1%) | yes (53.1%) | no |

**Verdict: NO-GO** (do not run a live A/B).

## Caveats

- Covered steps are an **upper bound** on removable LLM calls; an agent with shared knowledge may still re-check.
- Only pre-edit RO steps and exact-match env probes are eligible; post-edit reads and non-matching commands never count.
- OH parquet order yielded fewer siblings per task than the corpus median (~10); even the high-sibling SWE sample fails the M1 bar, so denser OH sampling is unlikely to flip the gate.
- M4 ≪ M1: same-task siblings matter more than same-repo other tasks, but absolute same-task reuse is still small vs the gate.

## Recommendation

**Stop.** Cross-agent discovery reuse on these corpora does not clear the pre-registered bar. Prefer not to invest in a shared discovery store as a breakthrough cost lever; existing TVCache/Bunshin-style output memo and experience-memory lines already cover adjacent ideas (see prior art).
