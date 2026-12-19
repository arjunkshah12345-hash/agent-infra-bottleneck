# Where the Money Goes in Coding Agents

**A cost ledger and seven pre-registered falsifications of sandbox optimizations.**
Paper: [paper/paper.pdf](paper/paper.pdf) · Site: https://arjunkshah12345-hash.github.io/agent-infra-bottleneck/

How much can a faster agent sandbox possibly save? We priced every component of 8,000 OpenHands and 8,000 SWE-agent runs from public SWE-rebench trajectories. By Amdahl's law, the infrastructure share of cost is the ceiling on any sandbox optimization's savings.

| LLM pricing | Infra share, OpenHands | Infra share, SWE-agent |
|---|---|---|
| Frontier $3/$15 per M tokens | 0.3% | 1.0% |
| Cheap $0.25/$1.25, prompt-cached | 16.5% | 26.8% |
| Cheap cached, **pause-on-idle** (same E2B rates) | 1.68% | 5.29% |

- The model takes 95.1% (OpenHands) and 81.1% (SWE-agent) of wall-clock time.
- When infrastructure does matter (cheap cached models), 95.5% / 86.7% of it is the sandbox idling while the model thinks. Pausing on idle removes most of it.
- Seven pre-registered attempts to save more than pause-on-idle (environment reuse, browser page sharing, RL bubble filling, a VM-less light path, cross-agent reuse, regression-test selection, process-memory restore) did not clear their bars; one was inconclusive.
- An adversarial audit cut one of our own headline claims from 92.9% to 56.14%.

![Cost composition](site/figures/fig1_cost_composition.svg)

## Layout

| Path | Contents |
|---|---|
| `paper/` | `paper.tex`, `paper.pdf`, `gen_numbers.py` (every number and figure from `data/`) |
| `data/` | Summary JSON for every experiment (no raw trajectories) |
| `bench/` | Experiment code: `cost_ledger`, `x1_reuse`, `ic3_sim`, `editor_fidelity`, `setup_decomp`, `browser_pages`, `rl_bubble`, `r31_rts`, ... |
| `proto/lightpath/` | Reference implementation of the VM-less light path (IC3) |
| `notes/` | Pre-registrations, experiment reports and the r4 audit |
| `site/` | GitHub Pages site |

## Reproduce

```bash
pip install matplotlib numpy
python3 paper/gen_numbers.py      # numbers.tex + figures from data/
python3 verify_numbers.py         # checks every number in the paper is generated
tectonic paper/paper.tex          # build the PDF
python3 site/build.py             # build the site
```

The ledger itself streams the public `nebius/SWE-rebench-openhands-trajectories` and `nebius/SWE-agent-trajectories` datasets; see `bench/cost_ledger/` (runs as a Kaggle CPU kernel; set `KAGGLE_USER`). Prices with citations are in `bench/cost_ledger/prices.json`.

## Cite

```bibtex
@misc{shah2026wherethemoneygoes,
  title  = {Where the Money Goes in Coding Agents: A Cost Ledger and Seven
            Pre-registered Falsifications of Sandbox Optimizations},
  author = {Shah, Arjun},
  year   = {2026},
  url    = {https://github.com/arjunkshah12345-hash/agent-infra-bottleneck}
}
```

Companion study: [Agent sandboxes rarely need their memory](https://github.com/arjunkshah12345-hash/agent-sandbox-memory). License: MIT.
