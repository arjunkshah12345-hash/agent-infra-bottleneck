#!/usr/bin/env python3
"""Recompute IC3 economics with measured held-out light-path coverage.

Reads results/ic3_sim/ic3_traces.jsonl, remaps each run's L/H sequence so the
global light fraction equals the measured held-out eligible share of ALL tool
calls, then re-runs bench/ic3_sim/ic3_sim.py logic.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "ic3_sim"))

import ic3_sim  # noqa: E402

TRACES = ROOT / "results" / "ic3_sim" / "ic3_traces.jsonl"
HELDOUT_SUMMARY_CANDIDATES = [
    ROOT / "results" / "lightpath_coverage_r6" / "coverage_for_economics.json",
    ROOT / "results" / "lightpath_coverage_r5" / "coverage_for_economics.json",
    ROOT / "results" / "lightpath_coverage_r4" / "coverage_for_economics.json",
    ROOT / "results" / "lightpath_coverage_r3" / "coverage_for_economics.json",
    ROOT / "results" / "heldout" / "coverage_for_economics.json",
    ROOT / "results" / "heldout" / "kaggle_summary.json",
    ROOT / "results" / "heldout" / "local_summary.json",
]
OUT = ROOT / "results" / "ic3_sim_r6_cov" / "summary.json"
SEED = 0


def load_measured_coverage() -> tuple[float, dict]:
    for p in HELDOUT_SUMMARY_CANDIDATES:
        if p.is_file():
            s = json.loads(p.read_text())
            frac = s.get("coverage_all_tools")
            if frac is None:
                # local/kaggle field variants
                elig = s.get("eligible_all_tools") or s.get("eligible")
                total = s.get("all_tool_calls") or s.get("total_rows") or s.get("total_comparisons")
                if elig is not None and total:
                    frac = elig / total
            if frac is not None:
                return float(frac), {"source": str(p), **{k: s.get(k) for k in (
                    "coverage_all_tools", "coverage_bash", "eligible_all_tools",
                    "eligible_bash", "all_tool_calls", "bash_calls", "platform",
                    "exact_match_rate", "n_mismatches", "compared",
                ) if k in s or True}}
    raise SystemExit("no held-out summary found; run heldout first")


def remap_seq(seq: str, target_light_frac: float, rng: random.Random) -> str:
    """Preserve order structure: keep a random subset of L's so mean ≈ target.

    If target >= original frac, leave as-is (cannot invent lights safely).
    If target < original, demote excess L → H uniformly.
    """
    n = len(seq)
    if n == 0:
        return seq
    nL = seq.count("L")
    cur = nL / n
    if target_light_frac >= cur - 1e-15:
        return seq
    keep = int(round(target_light_frac * n))
    keep = max(0, min(keep, nL))
    l_idxs = [i for i, c in enumerate(seq) if c == "L"]
    rng.shuffle(l_idxs)
    demote = set(l_idxs[keep:])
    chars = list(seq)
    for i in demote:
        chars[i] = "H"
    return "".join(chars)


def main() -> None:
    light_meta = ic3_sim.load_light_cost_overrides()
    measured, meta = load_measured_coverage()
    # Route output by coverage round when present
    global OUT
    rnd = meta.get("round")
    if rnd == 6 or "lightpath_coverage_r6" in str(meta.get("source") or ""):
        OUT = ROOT / "results" / "ic3_sim_r6_cov" / "summary.json"
    elif rnd == 5 or "lightpath_coverage_r5" in str(meta.get("source") or ""):
        OUT = ROOT / "results" / "ic3_sim_r5_cov" / "summary.json"
    traces = ic3_sim.load_traces(TRACES)
    orig_frac = sum(t["seq"].count("L") for t in traces) / max(
        1, sum(len(t["seq"]) for t in traces)
    )
    remapped = []
    for i, tr in enumerate(traces):
        rng = random.Random(SEED + i * 17)
        seq2 = remap_seq(tr["seq"], measured, rng)
        tr2 = dict(tr)
        tr2["seq"] = seq2
        tr2["nL"] = seq2.count("L")
        tr2["nH"] = seq2.count("H")
        remapped.append(tr2)

    new_frac = sum(t["seq"].count("L") for t in remapped) / max(
        1, sum(len(t["seq"]) for t in remapped)
    )

    # write temp traces and invoke sim core
    tmp = OUT.parent / "traces_remapped.jsonl"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w") as f:
        for t in remapped:
            f.write(json.dumps(t) + "\n")

    heavy = ic3_sim.load_heavy_secs(ic3_sim.DEFAULT_P2)
    resume_s = 0.055
    rng = random.Random(SEED)
    policies = ["B1", "B2", "B*", "Bstar_ts", "IC3"]
    primary = {}
    for p in policies:
        primary[p] = ic3_sim.run_policy_all(
            remapped, heavy, p, resume_s, "tok", 40.0, None,
            ic3_sim.TIP_BYTES, ic3_sim.P_CPU_RESUME, SEED,
        )
    cmp_star = {
        "IC3_vs_B*": ic3_sim.reduce_vs(
            primary["B*"], primary["IC3"], random.Random(SEED), 2000
        ),
        "IC3_vs_B1": ic3_sim.reduce_vs(
            primary["B1"], primary["IC3"], random.Random(SEED + 1), 2000
        ),
        "B*_vs_B1": ic3_sim.reduce_vs(
            primary["B1"], primary["B*"], random.Random(SEED + 3), 2000
        ),
    }
    g = cmp_star["IC3_vs_B*"]
    act_ok = g["act_reduction"]["mean"] >= 0.50
    econ_ok = g["vm_s_reduction"]["mean"] >= 0.30 or g["cost_reduction"]["mean"] >= 0.30
    lat_ok = g["lat_p95_delta_ms"]["mean"] <= 50.0
    go = bool(act_ok and econ_ok and lat_ok)

    # Think-time sensitivity (prereg decision rule)
    sens = {}
    sens_ok = True
    for fixed in (2.0, 5.0, 10.0, 20.0):
        P = {
            p: ic3_sim.run_policy_all(
                remapped, heavy, p, resume_s, "fixed", 40.0, fixed,
                ic3_sim.TIP_BYTES, ic3_sim.P_CPU_RESUME, SEED,
            )
            for p in ("B*", "IC3")
        }
        r = ic3_sim.reduce_vs(P["B*"], P["IC3"], random.Random(SEED + int(fixed * 10)), 2000)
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
    go = bool(act_ok and econ_ok and lat_ok and sens_ok)

    # P_light sensitivity
    light_sens = {}
    base_pl = ic3_sim.P_LIGHT_PER_CALL
    for mult in (0.1, 1.0, 10.0):
        ic3_sim.P_LIGHT_PER_CALL = base_pl * mult
        P = {
            p: ic3_sim.run_policy_all(
                remapped, heavy, p, resume_s, "tok", 40.0, None,
                ic3_sim.TIP_BYTES, ic3_sim.P_CPU_RESUME, SEED,
            )
            for p in ("B*", "IC3")
        }
        r = ic3_sim.reduce_vs(P["B*"], P["IC3"], random.Random(SEED + int(mult * 100)), 500)
        light_sens[f"p_light_x{mult:g}"] = {
            "cost_reduction_mean": r["cost_reduction"]["mean"],
            "P_light": ic3_sim.P_LIGHT_PER_CALL,
        }
    ic3_sim.P_LIGHT_PER_CALL = base_pl

    summary = {
        "prereg": "notes/08_EXPERIMENT_PREREGISTRATION.md#IC3-sim",
        "light_frac_original_q1": orig_frac,
        "light_frac_measured_heldout_all_tools": measured,
        "light_frac_remapped": new_frac,
        "heldout_coverage_meta": meta,
        "light_cost_meta": light_meta,
        "n_runs": len(remapped),
        "primary": {k: ic3_sim.strip_private(v) for k, v in primary.items()},
        "comparisons": cmp_star,
        "sensitivity_think": sens,
        "sensitivity_p_light": light_sens,
        "gates": {
            "act_reduction_ge_50": act_ok,
            "vm_or_cost_reduction_ge_30": econ_ok,
            "lat_p95_increase_le_50ms": lat_ok,
            "sensitivity_think_holds": sens_ok,
        },
        "verdict": "GO" if go else "NO-GO",
        "vs_Bstar": {
            "IC3_act_mean": primary["IC3"]["act_mean"],
            "Bstar_act_mean": primary["B*"]["act_mean"],
            "IC3_vm_s_mean": primary["IC3"]["vm_s_mean"],
            "Bstar_vm_s_mean": primary["B*"]["vm_s_mean"],
            "IC3_cost_mean": primary["IC3"]["cost_mean"],
            "Bstar_cost_mean": primary["B*"]["cost_mean"],
            "act_reduction": g["act_reduction"]["mean"],
            "vm_s_reduction": g["vm_s_reduction"]["mean"],
            "cost_reduction": g["cost_reduction"]["mean"],
            "lat_p95_delta_ms": g["lat_p95_delta_ms"]["mean"],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({
        "verdict": summary["verdict"],
        "light_frac_original_q1": orig_frac,
        "light_frac_measured": measured,
        "light_frac_remapped": new_frac,
        "vs_Bstar": summary["vs_Bstar"],
        "gates": summary["gates"],
    }, indent=2))


if __name__ == "__main__":
    main()
