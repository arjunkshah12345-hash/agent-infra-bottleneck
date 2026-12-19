# Experiment pre-registration

Date: 2026-12-13. Written **before** running the named simulations. Do not edit outcome numbers into this file after the fact; put results in `notes/ic3_verdict.md` / `results/`.

---

## IC3-sim — illusion guest + think-time eviction (merged IC3/IC4 capacity view)

### Claim under test
Agent-visible “computer” persists as a storage-side workspace image (base + file diff). **Light** tool calls (editor view/edit, provably read-only shell; q1 classifier: `file_r`/`file_w`/`sh_ro`) are served **without any guest VM**. **Heavy** calls (`sh_mut`) materialize a Firecracker guest from base+diff, run, then **release the guest during LLM think**. Capacity theft (IC4 lens): freed slots absorb other sessions’ heavy work / setup backlog under a resume SLO.

### Strongest baseline (B*)
**Jasmine-style immediate pause after every tool return + resume on the next tool call**, with measured pool diff-restore / mem-resume from `~/src/agentvm-research/results/p7_kvm.json` (typical resume **~55–65 ms**: `diff_restore_pool_ms` p50 ≈ 55 ms at median diffs; `mem_resume_exec_ms` p50 ≈ 65 ms). This already captures TenonAgent-style teardown-when-safe + E2B/Modal/CF auto-pause taken to the extreme (idle timeout → 0).

### Other baselines
| ID | Policy |
|----|--------|
| **B1** | Always-on VM for the whole session (tools + think). One activation; VM-seconds = wall clock. |
| **B2** | Pause after **30 s** idle (think gap); resume on next call if paused. |
| **B\*** | Pause immediately after every tool return; resume on every next call (~55–65 ms). |
| **IC3** | Light → host/storage only (0 VM); heavy → materialize, run, release after return. |

Ablation for novelty attribution (reported, not GO gates): **B\*+TideSand-admit** = B\* but lights still require a guest (TideSand bypasses CPU admission only; tools still execute in-sandbox). Delta(IC3 − B\*) isolates **VM-less light path**. Delta(B\* − B1) is what auto-pause / think-time eviction already buys.

### GO criteria (all must hold vs B\*; also report vs B1/B2)
1. **VM activations** reduced by **≥ 50%** (mean per run; 95% bootstrap CI lower bound ≥ 50% preferred; point estimate must clear 50%).
2. **VM-seconds** *or* **total infra cost** reduced by **≥ 30%** (same CI preference).
3. **Agent-visible added latency p95** does **not increase by more than 50 ms** vs B\* (latency = resume/materialize delay charged before a tool starts; light IC3 path charges storage-serve latency, not VM resume).

NO-GO if any gate fails under the primary think-time model, or if sensitivity (below) flips the sign of (1) or (2) across the stated range.

### Cost model (explicit)
Prices are infra accounting rates for ranking policies (not a published SKU promise).

| Component | Symbol | Default | Notes |
|-----------|--------|---------|-------|
| Running VM | \(P_{vm}\) | **\$0.030 / hour** = \$8.333e-6 / s | Jasmine Cloud list (4 vCPU · 8 GiB, 2026-11-23); bill only while guest is running. |
| Paused/snapshot storage | \(P_{store}\) | **\$0.000023 / GB-hour** ≈ \$6.4e-12 / byte-s | Object-store class; session tip = base image share + gzip diff (FACTS median **11 KB**; use 11 KiB tip + 2 GiB logical workspace bytes only for “mounted” illusions — **bill tip bytes only** by default). |
| Resume / materialize CPU | \(P_{cpu}\) | **\$0.00001 / resume** | Amortized host CPU for Diff snapshot resume / pool bind (~tens of ms · vCPU); sensitivity ×{0.1,1,10}. |
| Storage-serve (light, IC3) | \(P_{light}\) | **\$0** + **2 ms** latency | Host DAG read/write; negligible \$ vs VM-second; latency in agent-visible delay. |

**Per-run cost**  
\(\mathrm{cost} = P_{vm}\cdot T_{vm} + P_{store}\cdot B_{tip}\cdot T_{wall} + P_{cpu}\cdot N_{resume}\)  
with \(T_{vm}\) = VM-seconds, \(N_{resume}\) = activations that paid resume/materialize, \(T_{wall}\) = session wall (tools+think), \(B_{tip}\) = 11 KiB default.

**Concurrency capacity (sessions/host)** at fixed memory budget \(M_{host}=64\) GiB, guest RSS \(M_{vm}=2\) GiB when running, paused tip memory ≈ 0 (disk only):  
\(\mathrm{cap} = M_{host} / (M_{vm}\cdot \rho)\) where \(\rho\) = mean fraction of wall time a session holds a running guest (from the same traces). Report cap for B1/B2/B\*/IC3.

### Trace & timing assumptions (fixed before sim)
- **Classifier:** copy of `~/src/agentvm-research/q1/q1.py` light = `{file_r,file_w,sh_ro}`, heavy = `{sh_mut}`; meta/`none` ignored for sandbox metrics.
- **Sequences:** compact per-run call kinds from Nebius OpenHands + SWE-agent trajectories (private Kaggle kernel `KAGGLE_USER/jp-ic3-traces`); plus local p2 replay step `secs` for **heavy execution time** empirical distribution.
- **Think time:** if messages lack timestamps/token usage → estimate from assistant text length: \(\hat{t} = \max(t_{floor}, (L/4)/R)\) with primary \(R=40\) tok/s, \(t_{floor}=0.5\) s; **sensitivity:** replace gaps by fixed \(\{2,5,10,20\}\) s/step and \(R\in\{20,40,80\}\).
- **Heavy exec time:** sample/empirical from p2 `steps[].secs` for mutating shell / non-editor steps; light exec charged 0 VM-s (storage path) or p2 secs if >0 for fidelity of wall clock only.
- **Resume latency:** primary **55 ms** (p7 `diff_restore_pool_ms` p50); sensitivity 41 ms (`mem_resume_ms` p50) and 65 ms (`mem_resume_exec_ms` p50).

### Statistics
- Unit of resampling: **run**.
- Report mean activations, VM-seconds, cost, added-latency p95; **95% bootstrap CIs** (B=2000, seed=0) over runs.
- Stratify OpenHands vs SWE-agent; GO judged on **pooled** primary model.

### Primary vs sensitivity
- **Primary:** \(R=40\) tok/s think estimate (or fixed 5 s/step if length unavailable), resume 55 ms, cost defaults above.
- **Sensitivity:** think ∈ {2,5,10,20} s/step; resume ∈ {41,55,65} ms; \(P_{cpu}\) ×{0.1,1,10}; tip size ∈ {11 KiB, 229 KiB p90, 12 MiB p99}.

### Decision rule
Record GO only if gates (1)–(3) hold under **primary** settings **and** gate (1)–(2) remain ≥ thresholds at think ∈ {2,5,10,20} s/step (latency gate checked at primary). Otherwise NO-GO with the failing metric named.
