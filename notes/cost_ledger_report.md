# Per-Run Cost Ledger: Coding Agents (OpenHands & SWE-agent)

**Headline finding:** For coding agents on frontier LLMs ($3/$15 per MTok), sandbox infrastructure is **0.01%–2.31%** of per-run cost on OpenHands and **0.08%–4.20%** on SWE-agent (median). By Amdahl's law, that percentage is the **hard upper bound** on total cost savings from *any* sandbox optimization. Wall-clock latency is likewise dominated by LLM inference (**95.1%–97.1%** on OpenHands; **81.1%–90.9%** on SWE-agent).

---

## 1. Data & Methodology

- **Datasets** (streamed via private Kaggle kernel `KAGGLE_USER/jp-cost-ledger`; output in `results/cost_ledger/summary.json`):
  - **OpenHands**: `nebius/SWE-rebench-openhands-trajectories` (`trajectories.parquet`), **n = 8,000 runs** across 4,474 unique tasks filtered to tasks with ≥5 runs in the corpus (6,148 of 6,306 tasks eligible). Median: 61 LLM steps, 1.50M cumulative input tokens, 12.5k output tokens.
  - **SWE-agent**: `nebius/SWE-agent-trajectories` (`data/train-00000..00011.parquet`), **n = 8,000 runs** across 360 unique tasks. Median: 16 LLM steps, 77.5k cumulative input tokens, 1.65k output tokens.
- **Token counts**: Neither dataset includes real API usage fields (`real_usage_runs = 0`). Tokens are estimated with `tiktoken` (`cl100k_base`) as a re-sent conversation: input tokens at step *i* = sum of all prior messages. Under prompt caching, the prefix from step *i−1* is billed as cached input (`0.1×`), and newly added tokens are billed as cache writes (`1.25×`).
- **Tool execution & setup time**: Neither dataset includes per-message timestamps (`timestamp_runs = 0`).
  - **Tool execution**: Derived from `notes/FACTS.md` (E3 measured 460 s across 72 runs; 1–6 s/run), modeled as `clamp(0.15 × tool_calls, 1.0, 6.0)` s (median 6.0 s OH, 2.4 s SWE).
  - **Environment setup**: `7.8 s` for always-on container sandboxes (E2B/Modal, from `notes/FACTS.md` E3: 562 s / 72 runs) and `1.95 s` for Jasmine warm snapshot setup (`15_FINAL_VERDICT.md` B1).
  - **LLM think/idle latency**: Estimated at `1.0 s` TTFT + `output_tokens / 60 tok/s` per step (median 270.3 s OH, 44.1 s SWE).

---

## 2. Price Schedules (`bench/cost_ledger/prices.json`)

| Schedule | Rates | Source |
|---|---|---|
| **Frontier ($3/$15, no cache)** | $3.00 / $15.00 per MTok (in / out) | [Anthropic Pricing](https://docs.anthropic.com/en/docs/about-claude/pricing) |
| **Frontier ($3/$15, 0.1× cache)** | $0.30 cached in, $3.75 cache write, $15.00 out | [Anthropic Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| **Cheap ($0.25/$1.25, no cache)** | $0.25 / $1.25 per MTok (in / out) | [Anthropic Pricing](https://docs.anthropic.com/en/docs/about-claude/pricing) |
| **Cheap ($0.25/$1.25, 0.1× cache)** | $0.025 cached in, $0.3125 cache write, $1.25 out | [Anthropic Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| **E2B (2 vCPU, 4 GiB, always-on)** | $0.000014/vCPU-s + $0.0000045/GiB-s = `$0.000046/s` | [E2B Pricing FAQ](https://docs.e2b.dev/faq/calculate-sandbox-price) |
| **Modal (1 core/2 vCPU, 4 GiB, always-on)** | $0.00003942/core-s + $0.00000667/GiB-s = `$0.0000661/s` | [Modal Pricing](https://modal.com/pricing) |
| **Jasmine ($0.03/h, pause-on-idle)** | `$0.00000833/s` active only + $1e-5/resume + storage | `bench/ic3_sim/ic3_sim.py` (`P_VM_PER_S`, B1) |

---

## 3. Infra Share & Amdahl Upper Bound on Sandbox Savings

Infra share = `(sandbox compute + env setup + idle/think) / total cost`. This is the exact **Amdahl upper bound** on total cost reduction from any sandbox optimization.

### OpenHands (n = 8,000, tasks with ≥5 runs)

| LLM Schedule | Sandbox | Median Total ($) | LLM In ($) | LLM Out ($) | Compute ($) | Setup ($) | Idle ($) | Infra Share Med [p10, p90] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Frontier ($3/$15, no cache) | E2B | $4.6972 | $4.4906 | $0.1872 | $0.00028 | $0.00036 | $0.01243 | **0.28%** [0.19%, 0.39%] |
| Frontier ($3/$15, no cache) | Modal | $4.7035 | $4.4906 | $0.1872 | $0.00040 | $0.00052 | $0.01787 | **0.40%** [0.27%, 0.57%] |
| Frontier ($3/$15, no cache) | Jasmine | $4.6851 | $4.4906 | $0.1872 | $0.00005 | $0.00002 | $0.00061 | **0.01%** [0.01%, 0.02%] |
| Frontier ($3/$15, 0.1× cache) | E2B | $0.8043 | $0.6009 | $0.1872 | $0.00028 | $0.00036 | $0.01243 | **1.62%** [1.26%, 2.02%] |
| Frontier ($3/$15, 0.1× cache) | Modal | $0.8100 | $0.6009 | $0.1872 | $0.00040 | $0.00052 | $0.01787 | **2.31%** [1.80%, 2.88%] |
| Frontier ($3/$15, 0.1× cache) | Jasmine | $0.7916 | $0.6009 | $0.1872 | $0.00005 | $0.00002 | $0.00061 | **0.08%** [0.06%, 0.11%] |
| Cheap ($0.25/$1.25, no cache) | E2B | $0.4033 | $0.3742 | $0.0156 | $0.00028 | $0.00036 | $0.01243 | **3.22%** [2.23%, 4.54%] |
| Cheap ($0.25/$1.25, no cache) | Modal | $0.4092 | $0.3742 | $0.0156 | $0.00040 | $0.00052 | $0.01787 | **4.56%** [3.18%, 6.40%] |
| Cheap ($0.25/$1.25, no cache) | Jasmine | $0.3911 | $0.3742 | $0.0156 | $0.00005 | $0.00002 | $0.00061 | **0.17%** [0.11%, 0.25%] |
| Cheap ($0.25/$1.25, 0.1× cache) | E2B | $0.0790 | $0.0501 | $0.0156 | $0.00028 | $0.00036 | $0.01243 | **16.51%** [13.29%, 19.82%] |
| Cheap ($0.25/$1.25, 0.1× cache) | Modal | $0.0848 | $0.0501 | $0.0156 | $0.00040 | $0.00052 | $0.01787 | **22.13%** [18.05%, 26.22%] |
| Cheap ($0.25/$1.25, 0.1× cache) | Jasmine | $0.0666 | $0.0501 | $0.0156 | $0.00005 | $0.00002 | $0.00061 | **1.01%** [0.74%, 1.33%] |

### SWE-agent (n = 8,000)

| LLM Schedule | Sandbox | Median Total ($) | LLM In ($) | LLM Out ($) | Compute ($) | Setup ($) | Idle ($) | Infra Share Med [p10, p90] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Frontier ($3/$15, no cache) | E2B | $0.2616 | $0.2326 | $0.0247 | $0.00011 | $0.00036 | $0.00203 | **0.96%** [0.33%, 2.05%] |
| Frontier ($3/$15, no cache) | Modal | $0.2628 | $0.2326 | $0.0247 | $0.00016 | $0.00052 | $0.00292 | **1.37%** [0.47%, 2.91%] |
| Frontier ($3/$15, no cache) | Jasmine | $0.2592 | $0.2326 | $0.0247 | $0.00002 | $0.00002 | $0.00016 | **0.08%** [0.03%, 0.16%] |
| Frontier ($3/$15, 0.1× cache) | E2B | $0.0829 | $0.0553 | $0.0247 | $0.00011 | $0.00036 | $0.00203 | **2.96%** [1.78%, 4.26%] |
| Frontier ($3/$15, 0.1× cache) | Modal | $0.0840 | $0.0553 | $0.0247 | $0.00016 | $0.00052 | $0.00292 | **4.20%** [2.54%, 6.01%] |
| Frontier ($3/$15, 0.1× cache) | Jasmine | $0.0806 | $0.0553 | $0.0247 | $0.00002 | $0.00002 | $0.00016 | **0.23%** [0.14%, 0.38%] |
| Cheap ($0.25/$1.25, no cache) | E2B | $0.0241 | $0.0194 | $0.0021 | $0.00011 | $0.00036 | $0.00203 | **10.42%** [3.79%, 20.04%] |
| Cheap ($0.25/$1.25, no cache) | Modal | $0.0252 | $0.0194 | $0.0021 | $0.00016 | $0.00052 | $0.00292 | **14.32%** [5.35%, 26.47%] |
| Cheap ($0.25/$1.25, no cache) | Jasmine | $0.0218 | $0.0194 | $0.0021 | $0.00002 | $0.00002 | $0.00016 | **0.91%** [0.33%, 1.93%] |
| Cheap ($0.25/$1.25, 0.1× cache) | E2B | $0.0093 | $0.0046 | $0.0021 | $0.00011 | $0.00036 | $0.00203 | **26.82%** [17.88%, 34.81%] |
| Cheap ($0.25/$1.25, 0.1× cache) | Modal | $0.0103 | $0.0046 | $0.0021 | $0.00016 | $0.00052 | $0.00292 | **34.49%** [23.83%, 43.42%] |
| Cheap ($0.25/$1.25, 0.1× cache) | Jasmine | $0.0069 | $0.0046 | $0.0021 | $0.00002 | $0.00002 | $0.00016 | **2.75%** [1.66%, 4.33%] |

---

## 4. Wall-Clock Latency Breakdown

| Framework | Sandbox | Median Wall-Clock | Setup | Tool Exec | LLM Think | LLM-Time Share Med [p10, p90] |
|---|---|---:|---:|---:|---:|---|
| OpenHands | E2B / Modal | 284.1 s | 7.8 s | 6.0 s | 270.3 s | **95.14%** [92.90%, 96.92%] |
| OpenHands | Jasmine | 278.3 s | 1.95 s | 6.0 s | 270.3 s | **97.14%** [95.80%, 98.20%] |
| SWE-agent | E2B / Modal | 54.4 s | 7.8 s | 2.4 s | 44.1 s | **81.08%** [67.78%, 91.75%] |
| SWE-agent | Jasmine | 48.5 s | 1.95 s | 2.4 s | 44.1 s | **90.85%** [85.64%, 95.28%] |

---

## 5. Break-Even Analysis (Infra ≥ 30% of Total Cost)

Median LLM price per million tokens required for sandbox infrastructure to reach **30%** of total run cost (assuming 1:5 input:output price ratio, or blended across all tokens):

| Framework | Sandbox | Break-Even Input $/MTok (no cache) | Break-Even Input $/MTok (0.1× cache) | Break-Even Blended $/MTok |
|---|---|---:|---:|---:|
| OpenHands | E2B | **$0.019** | **$0.115** | **$0.020** |
| OpenHands | Modal | **$0.028** | **$0.166** | **$0.029** |
| OpenHands | Jasmine | **$0.0010** | **$0.0059** | **$0.0010** |
| SWE-agent | E2B | **$0.068** | **$0.214** | **$0.073** |
| SWE-agent | Modal | **$0.098** | **$0.307** | **$0.106** |
| SWE-agent | Jasmine | **$0.0054** | **$0.0165** | **$0.0058** |

Even on always-on E2B/Modal, infra only reaches 30% of cost if frontier LLM prices drop **~10–150×** (or with a cheap $0.25/$1.25 cached model on short SWE-agent runs). With pause-on-idle (Jasmine), LLM prices would need to fall to **$0.001–$0.017/MTok** (200–3,000× below frontier) for infra to reach 30%.

---

## 6. Caveats

1. **Tokenizer proxy**: `tiktoken cl100k_base` is used as a proxy for model-specific tokenizers because neither Nebius dataset logs API token usage.
2. **Tool-time and LLM-latency proxies**: Neither dataset logs per-step timestamps. Tool execution is anchored to the E3 measurement in `notes/FACTS.md` (1–6 s/run); runs with heavy test suites (e.g., long `pytest` runs in RL rollouts) can have higher tool-time shares (see `notes/cost_floor_map.md` §1). LLM latency assumes 1.0 s TTFT + 60 tok/s output streaming; faster inference (e.g., 120 tok/s) would reduce idle VM-seconds on always-on sandboxes and *further lower* infra share.
3. **Prompt caching idealization**: Assumes 100% prefix cache hit across consecutive steps within a run (no cache TTL expiration or prompt mutation). Imperfect cache hit rates increase LLM cost and *further lower* infra share.
4. **Scope**: Applies to single-agent SWE coding trajectories. Workloads with GPU idle barriers (agentic RL) or multi-GB always-on GUI memory (browser/CUA) have materially different infra economics (`notes/cost_floor_map.md`).
