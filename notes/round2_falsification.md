# Round-2 falsification — C1 / C2

Sources: `cost_floor_map.md`, `candidates_round2.md` C1/C2 only + targeted primary reads. Artifacts: `bench/rl_bubble/sim.py`, `results/rl_bubble_sim.txt`, `bench/browser_pages/*`, Kaggle `KAGGLE_USER/jp-browser-pages`.

---

## C2 — RolloutSnap×GPU → **NO-GO**

**Claim.** Snapshot-DAG env forks + scheduler that fills GPU bubbles during tool/env waits, reclaiming ~10–20pp util beyond today’s async stacks.

**What SOTA already does (threat holds).**
- **AReaL** (arXiv:2505.24298): fully async gen⇄train decoupling, interruptible/partial rollouts, staleness-bounded PPO; ≤**2.57×** vs sync.
- **VenusRL** (2610.03286): *action-level* scheduling overlaps traj A’s gen with B’s tool — paper states this **eliminates turn-level GPU idle**; priority + disagg; ≤**4.24×** e2e; env cost −**89%**; **intra-group page-share / CoW** for sandboxes.
- **verl** AgentLoop + async server, **slime**, **ROLL Flash** (2510.11345), **SkyRL**, **rLLM**, **Agent Lightning**, **ThunderSyncRL** (sync learner idle **49.5%**, prior up to **81%**), **Kimi k1.5/K2** partial rollouts, **TVCache** tool-wait **7–43%** mean / p99 **>90%**, **BunshinRL** live workspace CoW fork, **DSec** pause/snapshot — all attack the same bubble via async overlap, partial rollout, and/or env CoW.

**Cheap falsify.** Stdlib DES `bench/rl_bubble/sim.py` (GRPO-ish multi-turn; TVCache tool mix; cold reset 0.35×gen vs fork 0.05×; staleness *k*). Modes: (a) sync barrier, (b) async action-level + *k*, (c) (b)+C2 fork resets.

| Mode | Mean GPU idle (8 seeds) |
|------|-------------------------|
| (a) sync | **83.1%** (matches ThunderSync ~50–81% band) |
| (b) async+*k* | **24.2%** |
| (c) +C2 fork | **29.9%** |
| **Δ (c)−(b)** | **−5.7pp** (no gain; often worse) |

Sensitivity: with *k*≥2 and modest oversubscription, (b) idle often **<10%** (e.g. slots=8,*k*=2 → **8.8%**; *k*=4 → **~0–4%**). Only pathological tight *k*=1 + high slots shows large residual; even then C2’s fork cut rarely adds ≥5pp once steal-scheduling exists. Faster resets can *increase* idle under staleness caps (more gens pile into the lag bound).

**Verdict: NO-GO.** Residual under SOTA-like (b) is already often <10%; incremental (c) **≪5pp** (mean negative). Joint “DAG snap + bubble fill” collapses into VenusRL∪AReaL∪Bunshin.

---

## C1 — PageCAS-Browser → **NO-GO**

**Claim.** Cross-session page-CAS CoW of pre-warmed Chromium with per-tenant integrity → 30–50% identical frames → tens of GB saved.

**Threat (decisive).** Jasmine already restores Firecracker snapshots with **MAP_PRIVATE**: clean guest pages are **one physical copy until write**. Morph **Infinibranch** forks whole-VM memory (&lt;250ms class). Chromium **zygote** shares browser text/rodata. VenusRL ships **group page-sharing pools**. KSM merges identical anon pages (CPU tax; side-channel caution). Cross-tenant page-CAS + HMAC only wins on *divergent dirty renderer* identity **beyond** warm-image CoW — that is a thin Δ.

**Cheap measure.** PRIVATE Kaggle `KAGGLE_USER/jp-browser-pages` v6 (Playwright Chromium + apt libs; distro `chromium-browser` is a dead snap stub). N=4 sessions, smaps_rollup + `/proc/pid/mem` page-hash sample ~90s with reloads.

| t | identical-page frac (hash) | smaps Shared/(S+P) | same↔diff URL RSS gap |
|---|----------------------------|--------------------|------------------------|
| warm ~0s | **56.1%** | **91.1%** | (tree-partition noise) |
| ~46s | **15.5%** | 90.5% | **8.4%** |
| ~76s (late) | **16.2%** | 90.8% | **7.9%** |

smaps Shared stays ~91% (file-backed libs/zygote — **already shared without PageCAS**). Cross-session *content* identity collapses **56% → 16%** within one minute of light interaction (&lt;30% NO-GO threshold). Late RSS gap **7.9% &lt; 15%** (candidate brief’s gap rule → NO-GO). The warm 56% hash overlap is exactly the clean/rodata class **MAP_PRIVATE + zygote already CoW-share** on Jasmine’s pre-warmed snapshot path — clause-2 of the brief.

Published adjacent: TClone **~9 GB vs ~14 GB** at 16 clones — whole-process/VM fork Morph/FC already ship.

**Verdict: NO-GO.** Post-interaction identical fraction **~16% &lt; 30%**; residual warm overlap already owned by FC MAP_PRIVATE/zygote; PageCAS+HMAC adds integrity ceremony, not new shareable bytes.

---

## Scoreboard

| ID | Decision | Key number |
|----|----------|------------|
| **C2** | **NO-GO** | (b) idle **24%** mean / often **&lt;10%** at *k*≥2; (c) **−5.7pp** vs (b) |
| **C1** | **NO-GO** | warm hash id **56%→16%** in ~1 min; smaps Shared **~91%** = libs; MAP_PRIVATE owns warm clean pages |
