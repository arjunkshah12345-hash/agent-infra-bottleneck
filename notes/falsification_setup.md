# Falsification: IC1 commit-ancestry incremental env (B0/B1/B2)

Date: 2026-12-13. Kernel: private `jp-setup-decomp` (Kaggle CPU, ~595 s wall).
Artifacts: `results/setup_decomp/{aggregate,summary,plan,rows}.json(l)` + log.
Method: 8 SWE-rebench repos × 5 distinct-commit pip-only tasks (40 total; filter as e3 `setup_task`).
Baselines: **B0** cold clone + empty uv cache + fresh venv; **B1** shared bare git `--reference` + warm uv cache + fresh venv; **B2** B1 checkout + copy nearest prior sibling venv + same install recipe (incremental).

## Numbers

| | mean setup (s) | mean clone | mean install | cache Δ |
|--|--:|--:|--:|--:|
| B0 | **5.544** | 2.50 | 2.93 | 58.1 MB |
| B1 | **1.948** | 0.37 | 1.56 | 12.9 MB |
| B2 | **1.546** (n=32) | 0.32 | 1.04 | ~0.02 MB |

- **B1 as fraction of B0:** mean **0.385** (38.5%), median **0.435** → B1 removes ~61–62% of B0; **~3.6 s/task** absolute.
- **B2 savings beyond B1:** mean **0.208 s/task** (~**8.9%** of B1; B2/B1 mean **0.911**). B2 ≈ **32.5%** of B0.
- **Correctness (B2 vs B1):** freeze equal **31/32** (96.9%); smoke+sampled tests equal **32/32**. One freeze mismatch (`tophat/syrupy`, commit distance 604) with tests still matching.
- First task/repo has no sibling → **8 B2 skips** (expected).

## Verdict

**IC1’s economic case beyond a strong baseline collapses on this sample.**

1. Shared git + warm uv (**B1**) already eats most of the cheap-pip setup tax (~62% of B0).
2. Ancestry-nearest venv reuse (**B2**) adds only **~0.2 s/task** on average — economically insignificant vs LLM think minutes and vs E3’s setup narrative when strong caching is present.
3. Correctness of incremental reuse is mostly fine for wheel-heavy pip recipes, so the failure is **value**, not (primarily) safety.

Caveats (do not rescue IC1 as the wedge): absolute B0≈5.5 s here is far below E3’s aggregate setup (heavier / conda / compiled jobs). That means (a) pip-wheel SWE-rebench slice is already near floor under B1, and (b) any remaining setup dollars are in **non-pip / compiled / large-tree** regimes where Morph/BuildKit/Nix-style systems or **lazy materialization (IC2)** / **think-time theft (IC3/IC4)** are better bets than ancestry-`uv` sync.

## Re-rank after falsification

| New rank | ID | Note |
|--:|--|--|
| 1 | **IC3** Illusion guest + think-time eviction | Setup floor under B1; residency during think is the open wall-clock tax |
| 2 | **IC4** Think-time capacity theft + SLOs | Same bottleneck; fleet throughput |
| 3 | **IC2** Lazy env materialization | Only if touch≪tree on heavy repos; not proven here |
| 4 | **IC5** Early-cutoff agent re-exec | Secondary bucket (tools); validation-cost threat |
| demoted | **IC1** Ancestry incremental install | Correctish, **≪1 s** beyond B1 on pip sample — reject as foundational invention |
