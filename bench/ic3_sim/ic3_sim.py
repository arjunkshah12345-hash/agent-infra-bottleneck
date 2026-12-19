#!/usr/bin/env python3
"""IC3 trace-driven simulation (stdlib only). See notes/08_EXPERIMENT_PREREGISTRATION.md §IC3-sim."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACES = ROOT / "results" / "ic3_sim" / "ic3_traces.jsonl"
DEFAULT_P2 = Path.home() / "src" / "agentvm-research" / "results" / "p2_replay_deltas.jsonl"
DEFAULT_OUT = ROOT / "results" / "ic3_sim" / "summary.json"

# --- cost model (prereg defaults; r6 overrides light path from measurement) ---
P_VM_PER_S = 0.030 / 3600.0
P_STORE_PER_BYTE_S = 0.000023 / (1e9 * 3600.0)  # $/GB-h → $/byte-s
P_CPU_RESUME = 1e-5
TIP_BYTES = 11 * 1024
# Prereg placeholder was $0 + 2 ms. r6 replaces via measure_lightpath_cost.py
# (host interpreter + CAS + store GET/tip sync). Override with env or JSON.
LIGHT_LAT_S = float(os.environ.get("IC3_LIGHT_LAT_S", "0.002"))
P_LIGHT_PER_CALL = float(os.environ.get("IC3_P_LIGHT", "0.0"))
HOST_MEM_GIB = 64.0
GUEST_RSS_GIB = 2.0


def load_light_cost_overrides(path: Path | None = None) -> dict:
    """Load measured light-path cost/latency; mutate module defaults."""
    global LIGHT_LAT_S, P_LIGHT_PER_CALL
    cand = path or (ROOT / "results" / "lightpath_cost_r6" / "measurement.json")
    if not cand.is_file():
        return {"source": None, "LIGHT_LAT_S": LIGHT_LAT_S, "P_LIGHT_PER_CALL": P_LIGHT_PER_CALL}
    m = json.loads(cand.read_text())
    prim = m.get("primary") or {}
    if prim.get("light_lat_ms_mean") is not None:
        LIGHT_LAT_S = float(prim["light_lat_ms_mean"]) / 1000.0
    if prim.get("P_light_usd_per_call") is not None:
        P_LIGHT_PER_CALL = float(prim["P_light_usd_per_call"])
    return {
        "source": str(cand),
        "LIGHT_LAT_S": LIGHT_LAT_S,
        "P_LIGHT_PER_CALL": P_LIGHT_PER_CALL,
        "primary": prim,
    }

def load_heavy_secs(p2_path: Path) -> list[float]:
    secs = []
    if not p2_path.is_file():
        return [0.05, 0.1, 0.2, 0.5, 1.0]
    with p2_path.open() as f:
        for line in f:
            o = json.loads(line)
            for st in o.get("steps") or []:
                tool = st.get("tool") or ""
                cmd = (st.get("cmd") or "").lower()
                s = float(st.get("secs") or 0.0)
                # mutating / non-editor → heavy exec dist
                if tool in ("execute_bash", "bash", "run") or (
                    tool == "str_replace_editor" and cmd not in ("view", "create", "str_replace", "insert", "edit")
                ):
                    if s > 0:
                        secs.append(s)
                elif tool != "str_replace_editor" and s > 0:
                    secs.append(s)
                elif s >= 0.02:  # any non-trivial step
                    secs.append(s)
    return secs or [0.05, 0.1, 0.2, 0.5, 1.0]


def load_traces(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def think_gaps(tok: list[int] | None, n: int, mode: str, rate: float, fixed: float | None) -> list[float]:
    """Think time before each call (and after last)."""
    if fixed is not None:
        return [fixed] * n
    if mode == "tok" and tok and len(tok) >= n:
        # tok already tokens; R tok/s; floor 0.5s
        return [max(0.5, (tok[i] or 0) / rate) for i in range(n)]
    # fallback fixed 5s
    return [5.0] * n


def sim_run(
    seq: str,
    thinks: list[float],
    heavy_secs: list[float],
    rng: random.Random,
    policy: str,
    resume_s: float,
    idle_timeout: float = 30.0,
) -> dict:
    """Simulate one run. Returns activations, vm_s, latency samples, wall, resumes."""
    n = len(seq)
    if n == 0:
        return dict(act=0, vm_s=0.0, lats=[], wall=0.0, resumes=0, vm_busy_frac=0.0)

    act = 0
    resumes = 0
    vm_s = 0.0
    n_light = 0
    lats: list[float] = []
    # state
    running = False

    def wake():
        """Materialize/resume guest; charge agent-visible latency."""
        nonlocal act, resumes, running, t
        if running:
            lats.append(0.0)
            return
        act += 1
        resumes += 1
        lats.append(resume_s)
        t += resume_s
        running = True

    def pause():
        nonlocal running
        running = False

    t = 0.0
    # B1: guest stays up for the whole session (activate once up front).
    if policy == "B1":
        wake()

    for i, kind in enumerate(seq):
        gap = thinks[i] if i < len(thinks) else 5.0
        # Think gap before this tool call.
        if policy == "B1":
            if running:
                vm_s += gap
            t += gap
        elif policy == "B2":
            if running:
                if gap <= idle_timeout:
                    vm_s += gap
                    t += gap
                else:
                    vm_s += idle_timeout
                    t += idle_timeout
                    pause()
                    t += gap - idle_timeout
            else:
                t += gap
        else:
            # B* / Bstar_ts / IC3: guest released during think
            t += gap

        if kind == "L":
            if policy == "IC3":
                n_light += 1
                lats.append(LIGHT_LAT_S)
                t += LIGHT_LAT_S
            else:
                wake()
                exec_s = 0.005
                vm_s += exec_s
                t += exec_s
                if policy in ("B*", "Bstar_ts"):
                    pause()
        else:
            exec_s = rng.choice(heavy_secs)
            wake()
            vm_s += exec_s
            t += exec_s
            if policy in ("B*", "Bstar_ts", "IC3"):
                pause()

    # Trailing think after last tool.
    if n:
        gap = thinks[-1] if thinks else 5.0
        if policy == "B1" and running:
            vm_s += gap
            t += gap
        elif policy == "B2" and running:
            if gap <= idle_timeout:
                vm_s += gap
                t += gap
            else:
                vm_s += idle_timeout
                t += gap
                pause()
        else:
            t += gap
            if running:
                pause()

    wall = t
    busy_frac = (vm_s / wall) if wall > 0 else 0.0
    return dict(
        act=act,
        vm_s=vm_s,
        lats=lats,
        wall=wall,
        resumes=resumes,
        vm_busy_frac=busy_frac,
        n_light=n_light,
    )


def cost(
    vm_s: float,
    wall: float,
    resumes: int,
    tip: int = TIP_BYTES,
    p_cpu: float = P_CPU_RESUME,
    n_light: int = 0,
    p_light: float | None = None,
) -> float:
    pl = P_LIGHT_PER_CALL if p_light is None else p_light
    return (
        P_VM_PER_S * vm_s
        + P_STORE_PER_BYTE_S * tip * wall
        + p_cpu * resumes
        + pl * n_light
    )


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = (len(ys) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ys[int(k)]
    return ys[f] * (c - k) + ys[c] * (k - f)


def bootstrap_means(vals: list[float], B: int, rng: random.Random) -> tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = []
    for _ in range(B):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * B)]
    hi = means[int(0.975 * B)]
    return statistics.fmean(vals), lo, hi


def aggregate(runs_out: list[dict], tip: int, p_cpu: float) -> dict:
    acts = [r["act"] for r in runs_out]
    vms = [r["vm_s"] for r in runs_out]
    costs = [
        cost(r["vm_s"], r["wall"], r["resumes"], tip, p_cpu, n_light=r.get("n_light", 0))
        for r in runs_out
    ]
    # per-run latency p95, then mean of those; also global p95
    all_lats = []
    run_p95 = []
    for r in runs_out:
        all_lats.extend(r["lats"])
        run_p95.append(percentile(r["lats"], 95) if r["lats"] else 0.0)
    busy = [r["vm_busy_frac"] for r in runs_out]
    mean_busy = statistics.fmean(busy) if busy else 0.0
    cap = HOST_MEM_GIB / (GUEST_RSS_GIB * mean_busy) if mean_busy > 1e-12 else float("inf")
    return {
        "n": len(runs_out),
        "act_mean": statistics.fmean(acts) if acts else 0.0,
        "vm_s_mean": statistics.fmean(vms) if vms else 0.0,
        "cost_mean": statistics.fmean(costs) if costs else 0.0,
        "lat_p95_global_ms": percentile(all_lats, 95) * 1000.0,
        "lat_p95_runmean_ms": statistics.fmean(run_p95) * 1000.0 if run_p95 else 0.0,
        "busy_frac_mean": mean_busy,
        "sessions_per_host": cap,
        "_acts": acts,
        "_vms": vms,
        "_costs": costs,
        "_lat_p95_runs": run_p95,
    }


def reduce_vs(base: dict, other: dict, rng: random.Random, B: int = 2000) -> dict:
    """Relative reductions other vs base on paired run lists."""
    def red(a, b):
        return (a - b) / a if a > 1e-15 else 0.0

    act_r = [red(a, b) for a, b in zip(base["_acts"], other["_acts"])]
    vm_r = [red(a, b) for a, b in zip(base["_vms"], other["_vms"])]
    cost_r = [red(a, b) for a, b in zip(base["_costs"], other["_costs"])]
    # latency delta ms (other - base); gate: increase ≤ 50ms
    lat_d = [(o - b) * 1000.0 for b, o in zip(base["_lat_p95_runs"], other["_lat_p95_runs"])]

    def boot(xs):
        m, lo, hi = bootstrap_means(xs, B, rng)
        return {"mean": m, "ci95": [lo, hi]}

    return {
        "act_reduction": boot(act_r),
        "vm_s_reduction": boot(vm_r),
        "cost_reduction": boot(cost_r),
        "lat_p95_delta_ms": boot(lat_d),
        "lat_p95_delta_global_ms": other["lat_p95_global_ms"] - base["lat_p95_global_ms"],
    }


def run_policy_all(traces, heavy_secs, policy, resume_s, think_mode, rate, fixed, tip, p_cpu, seed):
    out = []
    for i, tr in enumerate(traces):
        rng = random.Random(seed + i * 10007)
        seq = tr["seq"]
        tok = tr.get("tok")
        thinks = think_gaps(tok, len(seq), think_mode, rate, fixed)
        out.append(sim_run(seq, thinks, heavy_secs, rng, policy, resume_s))
    return aggregate(out, tip, p_cpu)


def strip_private(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    ap.add_argument("--p2", type=Path, default=DEFAULT_P2)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--resume-ms", type=float, default=55.0)
    ap.add_argument("--tok-rate", type=float, default=40.0)
    args = ap.parse_args()

    if not args.traces.is_file():
        print("missing traces", args.traces, file=sys.stderr)
        sys.exit(2)

    light_cost_meta = load_light_cost_overrides()
    traces = load_traces(args.traces)
    heavy_secs = load_heavy_secs(args.p2)
    resume_s = args.resume_ms / 1000.0
    rng = random.Random(args.seed)

    policies = ["B1", "B2", "B*", "Bstar_ts", "IC3"]
    # Primary
    primary = {}
    for p in policies:
        primary[p] = run_policy_all(
            traces, heavy_secs, p, resume_s, "tok", args.tok_rate, None, TIP_BYTES, P_CPU_RESUME, args.seed
        )

    cmp_star = {
        "IC3_vs_B*": reduce_vs(primary["B*"], primary["IC3"], random.Random(args.seed), args.boot),
        "IC3_vs_B1": reduce_vs(primary["B1"], primary["IC3"], random.Random(args.seed + 1), args.boot),
        "IC3_vs_B2": reduce_vs(primary["B2"], primary["IC3"], random.Random(args.seed + 2), args.boot),
        "B*_vs_B1": reduce_vs(primary["B1"], primary["B*"], random.Random(args.seed + 3), args.boot),
        # novel part: IC3 vs B* (B* ≈ TideSand lights still in guest + immediate pause)
        "novel_vm_less_vs_Bstar_ts": reduce_vs(primary["Bstar_ts"], primary["IC3"], random.Random(args.seed + 4), args.boot),
    }

    # GO gates vs B*
    g = cmp_star["IC3_vs_B*"]
    act_ok = g["act_reduction"]["mean"] >= 0.50
    econ_ok = g["vm_s_reduction"]["mean"] >= 0.30 or g["cost_reduction"]["mean"] >= 0.30
    lat_ok = g["lat_p95_delta_ms"]["mean"] <= 50.0

    # Sensitivity: fixed think 2–20s
    sens = {}
    sens_ok = True
    for fixed in (2.0, 5.0, 10.0, 20.0):
        P = {}
        for p in ("B*", "IC3"):
            P[p] = run_policy_all(
                traces, heavy_secs, p, resume_s, "fixed", args.tok_rate, fixed, TIP_BYTES, P_CPU_RESUME, args.seed
            )
        r = reduce_vs(P["B*"], P["IC3"], random.Random(args.seed + int(fixed * 10)), args.boot)
        sens[f"think_{fixed:g}s"] = {
            "act_reduction_mean": r["act_reduction"]["mean"],
            "vm_s_reduction_mean": r["vm_s_reduction"]["mean"],
            "cost_reduction_mean": r["cost_reduction"]["mean"],
            "lat_p95_delta_ms_mean": r["lat_p95_delta_ms"]["mean"],
        }
        if r["act_reduction"]["mean"] < 0.50 or (
            r["vm_s_reduction"]["mean"] < 0.30 and r["cost_reduction"]["mean"] < 0.30
        ):
            sens_ok = False

    # resume / tip / cpu sensitivity (primary think)
    extra = {}
    for rms in (41.0, 55.0, 65.0):
        P = {
            p: run_policy_all(
                traces, heavy_secs, p, rms / 1000.0, "tok", args.tok_rate, None, TIP_BYTES, P_CPU_RESUME, args.seed
            )
            for p in ("B*", "IC3")
        }
        r = reduce_vs(P["B*"], P["IC3"], random.Random(args.seed + int(rms)), min(args.boot, 500))
        extra[f"resume_{rms:g}ms"] = {
            "act_reduction_mean": r["act_reduction"]["mean"],
            "vm_s_reduction_mean": r["vm_s_reduction"]["mean"],
            "lat_delta_ms": r["lat_p95_delta_ms"]["mean"],
        }
    for tip in (11 * 1024, 229 * 1024, 12 * 1024 * 1024):
        P = {
            p: run_policy_all(
                traces, heavy_secs, p, resume_s, "tok", args.tok_rate, None, tip, P_CPU_RESUME, args.seed
            )
            for p in ("B*", "IC3")
        }
        r = reduce_vs(P["B*"], P["IC3"], random.Random(args.seed + tip), min(args.boot, 500))
        extra[f"tip_{tip}"] = {"cost_reduction_mean": r["cost_reduction"]["mean"]}
    for mult in (0.1, 1.0, 10.0):
        pc = P_CPU_RESUME * mult
        P = {
            p: run_policy_all(
                traces, heavy_secs, p, resume_s, "tok", args.tok_rate, None, TIP_BYTES, pc, args.seed
            )
            for p in ("B*", "IC3")
        }
        r = reduce_vs(P["B*"], P["IC3"], random.Random(args.seed + int(mult * 100)), min(args.boot, 500))
        extra[f"pcpu_x{mult:g}"] = {"cost_reduction_mean": r["cost_reduction"]["mean"]}

    go = bool(act_ok and econ_ok and lat_ok and sens_ok)
    # Attribution
    auto_pause_gain = cmp_star["B*_vs_B1"]  # think-time eviction alone
    novel_gain = cmp_star["IC3_vs_B*"]  # VM-less lights on top of B*

    summary = {
        "prereg": "notes/08_EXPERIMENT_PREREGISTRATION.md#IC3-sim",
        "n_runs": len(traces),
        "fw_counts": {
            "oh": sum(1 for t in traces if t.get("fw") == "oh"),
            "swe": sum(1 for t in traces if t.get("fw") == "swe"),
        },
        "light_frac": (
            sum(t["seq"].count("L") for t in traces) / max(1, sum(len(t["seq"]) for t in traces))
        ),
        "heavy_secs_n": len(heavy_secs),
        "heavy_secs_mean": statistics.fmean(heavy_secs),
        "primary": {k: strip_private(v) for k, v in primary.items()},
        "comparisons": cmp_star,
        "sensitivity_think": sens,
        "sensitivity_extra": extra,
        "gates": {
            "act_reduction_ge_50": act_ok,
            "vm_or_cost_reduction_ge_30": econ_ok,
            "lat_p95_increase_le_50ms": lat_ok,
            "sensitivity_think_holds": sens_ok,
        },
        "verdict": "GO" if go else "NO-GO",
        "attribution": {
            "auto_pause_Bstar_vs_B1_vm_s_reduction": auto_pause_gain["vm_s_reduction"]["mean"],
            "auto_pause_Bstar_vs_B1_act_reduction": auto_pause_gain["act_reduction"]["mean"],
            "novel_IC3_vs_Bstar_act_reduction": novel_gain["act_reduction"]["mean"],
            "novel_IC3_vs_Bstar_vm_s_reduction": novel_gain["vm_s_reduction"]["mean"],
            "note": (
                "B* already equals TideSand-in-guest + immediate pause (TenonAgent/E2B-class). "
                "Almost all activation/VM-s gain of IC3 vs B* is the VM-less light path; "
                "B* vs B1 is the prior-art auto-pause/think-eviction gain."
            ),
        },
        "cost_model": {
            "P_vm_per_hour": 0.030,
            "P_store_per_GB_hour": 0.000023,
            "P_cpu_per_resume": P_CPU_RESUME,
            "P_light_per_call": P_LIGHT_PER_CALL,
            "light_lat_s": LIGHT_LAT_S,
            "light_cost_meta": light_cost_meta,
            "tip_bytes_default": TIP_BYTES,
            "resume_ms_primary": args.resume_ms,
            "tok_rate_primary": args.tok_rate,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # JSON-serialize (nested may have lists)
    def conv(o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(x) for x in o]
        return o

    args.out.write_text(json.dumps(conv(summary), indent=2))
    print(json.dumps({"verdict": summary["verdict"], "gates": summary["gates"],
                      "IC3_vs_B*": {k: summary["comparisons"]["IC3_vs_B*"][k] for k in
                                   ("act_reduction", "vm_s_reduction", "cost_reduction", "lat_p95_delta_ms")},
                      "n_runs": summary["n_runs"], "light_frac": summary["light_frac"]}, indent=2))


if __name__ == "__main__":
    main()
