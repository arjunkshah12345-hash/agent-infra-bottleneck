#!/usr/bin/env python3
"""Discrete-event sim of GRPO-style agentic RL GPU idle under sync / async / C2.

Calibrated to published ranges:
  - TVCache: tool wait 7–43% mean rollout (SWE 43%, SkyRL-SQL 7%, EgoSchema 12%); p99 >90%
  - ThunderSyncRL: sync learner idle ~49.5% of step (prior reports up to 81%)
  - VenusRL/AReaL: action-level async overlap + staleness bound k
  - Env reset: cold ~0.35× gen-mean; snapshot-fork ~0.05× (Bunshin/Venus CoW order)

Modes:
  (a) sync     — batch barrier: GPU idle during tool+reset waves
  (b) async    — action-level steal into free slots; admit while staleness ≤ k
  (c) c2       — (b) + fork-cut resets (C2 RolloutSnap) so bubbles refill sooner

Decision rule (from brief): if (b) idle <10% OR (c) adds <5pp → NO-GO.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
from dataclasses import dataclass
from typing import List, Optional


GEN_MEAN = 1.0
GEN_CV = 0.6
TOOL_FRAC_MEANS = (0.07, 0.12, 0.43)
TOOL_FRAC_WEIGHTS = (0.25, 0.35, 0.40)
RESET_COLD_MEAN = 0.35
RESET_FORK_MEAN = 0.05
RESET_CV = 0.5
TURNS_MEAN = 6
TURNS_MIN, TURNS_MAX = 2, 16
DEFAULT_BATCH = 64
DEFAULT_GPU_SLOTS = 8
DEFAULT_STALENESS_K = 2


def _lognormal(mean: float, cv: float, rng: random.Random) -> float:
    if mean <= 0:
        return 0.0
    sigma2 = math.log(1.0 + cv * cv)
    mu = math.log(mean) - 0.5 * sigma2
    return rng.lognormvariate(mu, math.sqrt(sigma2))


def _sample_tool_frac(rng: random.Random) -> float:
    m = rng.choices(TOOL_FRAC_MEANS, weights=TOOL_FRAC_WEIGHTS, k=1)[0]
    a = max(1.2, m * 8)
    b = max(1.2, (1 - m) * 8)
    x = rng.betavariate(a, b)
    if rng.random() < 0.08:
        x = 0.90 + 0.09 * rng.random()
    return min(0.98, max(0.02, x))


def _sample_turns(rng: random.Random) -> int:
    t = int(round(_lognormal(TURNS_MEAN, 0.4, rng)))
    return max(TURNS_MIN, min(TURNS_MAX, t))


@dataclass
class Traj:
    tid: int
    turns_left: int
    phase: str  # gen|tool|reset|done|wait_slot
    remaining: float = 0.0
    weight_ver_start: int = 0
    gen_total: float = 0.0
    tool_total: float = 0.0
    reset_total: float = 0.0


@dataclass
class SimResult:
    mode: str
    wall: float
    gpu_busy: float
    gpu_idle: float
    idle_frac: float
    tool_frac_of_traj: float
    completed: int


def _start_gen(tr: Traj, rng: random.Random) -> None:
    tr.phase = "gen"
    g = _lognormal(GEN_MEAN, GEN_CV, rng)
    tr.remaining = g
    tr.gen_total += g


def _start_tool(tr: Traj, rng: random.Random) -> None:
    tr.phase = "tool"
    frac = _sample_tool_frac(rng)
    gen_proxy = max(0.05, _lognormal(GEN_MEAN, GEN_CV, rng))
    tool = gen_proxy * frac / max(1e-6, 1.0 - frac)
    tr.remaining = tool
    tr.tool_total += tool


def _start_reset(tr: Traj, rng: random.Random, fork: bool) -> None:
    tr.phase = "reset"
    mean = RESET_FORK_MEAN if fork else RESET_COLD_MEAN
    r = _lognormal(mean, RESET_CV, rng)
    tr.remaining = r
    tr.reset_total += r


def simulate(
    mode: str,
    *,
    batch: int = DEFAULT_BATCH,
    gpu_slots: int = DEFAULT_GPU_SLOTS,
    staleness_k: int = DEFAULT_STALENESS_K,
    seed: int = 0,
    max_wall: float = 5000.0,
    target_completions: int = 128,
) -> SimResult:
    rng = random.Random(seed)
    fork = mode == "c2"
    async_sched = mode in ("async", "c2")

    trajs: List[Traj] = []
    next_id = 0
    weight_ver = 0
    finished_since_train = 0
    train_group = max(8, batch // 4)

    def admit_new() -> Traj:
        nonlocal next_id
        tr = Traj(
            tid=next_id,
            turns_left=_sample_turns(rng),
            phase="gen",
            weight_ver_start=weight_ver,
        )
        next_id += 1
        _start_gen(tr, rng)
        return tr

    for _ in range(batch):
        trajs.append(admit_new())

    t = 0.0
    gpu_busy = 0.0
    gpu_idle = 0.0
    completed = 0
    tool_acc = 0.0
    traj_time_acc = 0.0
    steps = 0
    max_steps = 2_000_000

    # Sync: process in waves gen→tool→reset for the current live set.
    sync_phase = "gen"

    def finish_traj(tr: Traj) -> None:
        nonlocal completed, tool_acc, traj_time_acc, finished_since_train
        tr.phase = "done"
        completed += 1
        tool_acc += tr.tool_total
        traj_time_acc += tr.gen_total + tr.tool_total + tr.reset_total
        finished_since_train += 1

    def replace_done() -> None:
        nonlocal trajs
        alive = [tr for tr in trajs if tr.phase != "done"]
        while len(alive) < batch and completed < target_completions:
            alive.append(admit_new())
        trajs = alive[:batch]

    while t < max_wall and completed < target_completions and steps < max_steps:
        steps += 1
        if async_sched:
            # Staleness: trajs that exceed k cannot occupy a slot until weight catches up.
            def runnable(tr: Traj) -> bool:
                return tr.phase == "gen" and (weight_ver - tr.weight_ver_start) <= staleness_k

            candidates = sorted(
                [tr for tr in trajs if runnable(tr)],
                key=lambda tr: (weight_ver - tr.weight_ver_start, tr.tid),
            )
            running = candidates[:gpu_slots]
            busy_slots = len(running)

            event_times: List[float] = []
            for tr in trajs:
                if tr.remaining <= 0:
                    continue
                if tr.phase == "gen" and tr not in running:
                    continue
                if tr.phase in ("gen", "tool", "reset"):
                    event_times.append(tr.remaining)

            if not event_times:
                # All gens stalled on staleness and nothing in flight — bump weights.
                weight_ver += 1
                finished_since_train = 0
                continue

            dt = max(min(event_times), 1e-9)
            if t + dt > max_wall:
                dt = max(max_wall - t, 1e-9)

            gpu_busy += busy_slots * dt
            gpu_idle += (gpu_slots - busy_slots) * dt
            t += dt

            for tr in list(running):
                tr.remaining -= dt
                if tr.remaining <= 1e-9:
                    tr.remaining = 0.0
                    _start_tool(tr, rng)

            for tr in trajs:
                if tr in running:
                    continue
                if tr.phase == "tool":
                    tr.remaining -= dt
                    if tr.remaining <= 1e-9:
                        tr.remaining = 0.0
                        tr.turns_left -= 1
                        if tr.turns_left <= 0:
                            finish_traj(tr)
                        else:
                            _start_reset(tr, rng, fork=fork)
                elif tr.phase == "reset":
                    tr.remaining -= dt
                    if tr.remaining <= 1e-9:
                        tr.remaining = 0.0
                        _start_gen(tr, rng)

            if finished_since_train >= train_group:
                weight_ver += 1
                finished_since_train = 0
            replace_done()

        else:
            # ---- synchronous waves ----
            if sync_phase == "gen":
                gens = [tr for tr in trajs if tr.phase == "gen"]
                if not gens:
                    sync_phase = "tool"
                    continue
                running = gens[:gpu_slots]
                dt = max(min(tr.remaining for tr in running), 1e-9)
                if t + dt > max_wall:
                    dt = max(max_wall - t, 1e-9)
                busy_slots = len(running)
                gpu_busy += busy_slots * dt
                gpu_idle += (gpu_slots - busy_slots) * dt
                t += dt
                for tr in running:
                    tr.remaining -= dt
                    if tr.remaining <= 1e-9:
                        tr.remaining = 0.0
                        _start_tool(tr, rng)
                if all(tr.phase != "gen" for tr in trajs):
                    sync_phase = "tool"

            elif sync_phase == "tool":
                tools = [tr for tr in trajs if tr.phase == "tool"]
                if not tools:
                    sync_phase = "reset"
                    continue
                dt = max(min(tr.remaining for tr in tools), 1e-9)
                if t + dt > max_wall:
                    dt = max(max_wall - t, 1e-9)
                gpu_idle += gpu_slots * dt
                t += dt
                for tr in tools:
                    tr.remaining -= dt
                    if tr.remaining <= 1e-9:
                        tr.remaining = 0.0
                        tr.turns_left -= 1
                        if tr.turns_left <= 0:
                            finish_traj(tr)
                        else:
                            _start_reset(tr, rng, fork=False)
                if all(tr.phase != "tool" for tr in trajs):
                    sync_phase = "reset"

            else:  # reset wave — GPU idle
                resets = [tr for tr in trajs if tr.phase == "reset"]
                if not resets:
                    replace_done()
                    sync_phase = "gen"
                    weight_ver += 1
                    continue
                dt = max(min(tr.remaining for tr in resets), 1e-9)
                if t + dt > max_wall:
                    dt = max(max_wall - t, 1e-9)
                gpu_idle += gpu_slots * dt
                t += dt
                for tr in resets:
                    tr.remaining -= dt
                    if tr.remaining <= 1e-9:
                        tr.remaining = 0.0
                        _start_gen(tr, rng)
                if all(tr.phase != "reset" for tr in trajs):
                    replace_done()
                    sync_phase = "gen"
                    weight_ver += 1

    capacity = gpu_slots * t
    idle_frac = gpu_idle / capacity if capacity > 0 else 0.0
    tool_frac = (tool_acc / traj_time_acc) if traj_time_acc > 0 else 0.0
    if steps >= max_steps:
        print(f"WARN: hit max_steps mode={mode} completed={completed}/{target_completions} t={t:.2f}", flush=True)
    return SimResult(
        mode=mode,
        wall=t,
        gpu_busy=gpu_busy,
        gpu_idle=gpu_idle,
        idle_frac=idle_frac,
        tool_frac_of_traj=tool_frac,
        completed=completed,
    )


def sensitivity(seed_base: int = 42) -> List[dict]:
    rows = []
    for slots in (4, 8, 16):
        for k in (1, 2, 4):
            batch = 64
            b = simulate(
                "async",
                batch=batch,
                gpu_slots=slots,
                staleness_k=k,
                seed=seed_base + slots * 100 + k,
                target_completions=96,
            )
            c = simulate(
                "c2",
                batch=batch,
                gpu_slots=slots,
                staleness_k=k,
                seed=seed_base + slots * 100 + k,
                target_completions=96,
            )
            rows.append(
                {
                    "slots": slots,
                    "k": k,
                    "batch": batch,
                    "idle_async": b.idle_frac,
                    "idle_c2": c.idle_frac,
                    "delta_pp": (b.idle_frac - c.idle_frac) * 100,
                }
            )
    return rows


def run_suite(seeds: int = 8) -> None:
    sync_idles, async_idles, c2_idles = [], [], []
    for s in range(seeds):
        a = simulate("sync", seed=s, target_completions=64, max_wall=8000.0)
        b = simulate("async", seed=s, target_completions=128, max_wall=8000.0)
        c = simulate("c2", seed=s, target_completions=128, max_wall=8000.0)
        sync_idles.append(a.idle_frac)
        async_idles.append(b.idle_frac)
        c2_idles.append(c.idle_frac)
        print(
            f"seed={s}: sync_idle={a.idle_frac*100:.1f}%  "
            f"async_idle={b.idle_frac*100:.1f}%  c2_idle={c.idle_frac*100:.1f}%  "
            f"Δ(c2)={((b.idle_frac-c.idle_frac)*100):+.2f}pp  "
            f"tool_share~{b.tool_frac_of_traj*100:.0f}%",
            flush=True,
        )

    mb, mc = statistics.mean(async_idles), statistics.mean(c2_idles)
    delta = (mb - mc) * 100
    print("\n=== SUMMARY (mean over seeds) ===")
    print(f"(a) sync residual GPU idle:          {statistics.mean(sync_idles)*100:.1f}%")
    print(f"(b) async+staleness residual idle:   {mb*100:.1f}%")
    print(f"(c) async+C2 residual idle:          {mc*100:.1f}%")
    print(f"incremental gain of (c) over (b):    {delta:.2f} percentage points")
    verdict = "NO-GO" if (mb < 0.10 or delta < 5.0) else "GO"
    print(f"decision: {verdict}  [rule: (b)<10% idle OR (c)<+5pp → NO-GO]")

    print("\n=== SENSITIVITY (slots × k × batch) ===")
    print(f"{'slots':>5} {'k':>3} {'batch':>5} {'idle_b%':>8} {'idle_c%':>8} {'Δpp':>7}")
    for row in sensitivity():
        print(
            f"{row['slots']:5d} {row['k']:3d} {row['batch']:5d} "
            f"{row['idle_async']*100:8.1f} {row['idle_c2']*100:8.1f} {row['delta_pp']:7.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--mode", choices=["sync", "async", "c2", "suite"], default="suite")
    args = ap.parse_args()
    if args.mode == "suite":
        run_suite(args.seeds)
    else:
        print(simulate(args.mode, seed=0, target_completions=128))


if __name__ == "__main__":
    main()
