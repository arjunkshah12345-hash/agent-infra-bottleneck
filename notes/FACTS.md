# Shared fact sheet (read this instead of re-reading large files)
Sources: ~/src/agentvm-research (public). Key files: research/FINAL_ASSESSMENT.md, research/lit/agent_infra.md,
research/lit/classical.md, research/lit/tvcache_bunshin_notes.md, research/reviews/E3_adversarial_review.md,
results/e3_summary.json, results/q1_summary.json, results/p7_kvm.json. Jasmine source: ~/src/jasmine-sandbox
(Rust: crates/jasmined manager.rs/fc.rs/api.rs; Firecracker microVMs restored from snapshots, ~38 ms create on
GitHub Actions KVM runners; pause = Firecracker Diff snapshot merged onto reflink base; XFS reflink disks; vsock agent).

Measured facts:
- 147,110 public runs (67k OpenHands SWE-rebench, 80k SWE-agent), 6.4M tool calls, 9,897 tasks.
- Live process after a step: <=0.24% (OH) / 0.05% (SWE-agent) static bound; 0.05% in replay.
- File-diff checkpoint median 11 KB; restore reproduces next command 1,194/1,200; diff 4.5-1,531x smaller than
  Firecracker dirty memory; restore into warm VM ~55 ms vs 65 ms snapshot resume (typical), large diffs slower.
- Tool-call taxonomy: 68% (OH) / 77% (SWE) of calls are "light" (editor view/edit, read-only shell).
- History-keyed cross-run memo (TVCache-like): 9.8% OH / 14.9% SWE hits on full corpus; logged outputs disagree on
  5.1% / 14.5% of identical (history,call) keys. TVCache (ICML'26, 2602.10986) and BunshinRL (2611.10453) already do this.
- Observational (strace read-set validated) memo, E3 (72 real runs, 18 tasks, 6 repos): 24.9% hits all-scope,
  task-scope 17.7% vs history_ro 5.8% (~3x), 99.1% correct; BUT validation cost ~= savings (~104 s each);
  50.5% of hits are free editor views; strace misses mmap; cross-task reuse 93.1% correct.
- KEY ECONOMIC FACT: in E3, environment SETUP (clone + dependency install) = 562 s vs ALL tool execution = 460 s
  over 72 runs; per-run tool exec ~1-6 s; LLM think time dominates wall clock (minutes). SWE-rebench: ~21k tasks over
  ~1.8k repos (many tasks share a repo at different commits); OpenHands runs/task median ~10.
- Prior art already covers: fs-only checkpoints (Crab 2604.28138, DeltaBox 2605.22781, E2B/Modal/Cloudflare),
  history memo (TVCache, BunshinRL), sandbox multiplexing (TideSand 2611.31118, TenonAgent 2611.00051),
  memory dedup (AgentZip 2609.11294, Medes EuroSys'22), lazy restore (REAP, Slacker, eStargz/Nydus),
  dependency-tracked caching (Vesta PLDI'00, Rattle OOPSLA'20, Bazel, Nix), speculation (SpecBox 2607.23933, AOSpec 2608.00881).
Compute available (free only): Kaggle CPU kernels (12 h, internet, no KVM; CLI configured, user KAGGLE_USER — never write
it into files that leave this machine), GitHub Actions ubuntu runners with /dev/kvm via the PUBLIC repos only

Local Mac: ~4 GB free disk, no KVM.
