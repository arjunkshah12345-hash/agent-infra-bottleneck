#!/usr/bin/env python3
"""r6 proven-only coverage from fidelity exact-match + audited denom 415,995.

Light numerator = only operation types with **zero mismatches** on the FRESH
held-out editor fidelity run (≥10k compares/framework target) **and** bash
ops already proven in CoFS differential (r4: 43,424/43,424).

Uses results/lightpath_coverage_r5/coverage_runs.jsonl totals (same EVAL
sha1-odd runs; denom stable) and zeros editor lights when no editor category
is proven. Bootstrap CIs over runs (B=2000, seed=0).
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "lightpath_coverage_r5" / "coverage_runs.jsonl"
FID_OH = ROOT / "results" / "editor_fidelity_r6" / "fresh_oh.json"
FID_SWE = ROOT / "results" / "editor_fidelity_r6" / "fresh_swe.json"
# Fall back to r5 fresh artifacts if r6 not yet written
FID_OH_FALLBACK = ROOT / "results" / "editor_fidelity_r5" / "fresh_oh.json"
FID_SWE_FALLBACK = ROOT / "results" / "editor_fidelity_r5" / "fresh_swe.json"
OUT = ROOT / "results" / "lightpath_coverage_r6"
DENOM = 415_995
BOOT_B = 2000
SEED = 0
MIN_COMPARES = 10_000


def load_fid(path: Path, fallback: Path) -> dict:
    p = path if path.is_file() else fallback
    if not p.is_file():
        return {}
    return json.loads(p.read_text())


def proven_editor_categories(fid: dict, fw_key: str) -> dict:
    """Return categories with zero mismatches and enough compares."""
    fw = (fid.get("frameworks") or {}).get(fw_key) or {}
    by = fw.get("by_category") or {}
    proven = {}
    for cat, d in by.items():
        mism = int(d.get("mismatch") or 0)
        n = int(d.get("compared") or 0)
        if mism == 0 and n >= MIN_COMPARES:
            proven[cat] = {"compared": n, "match": d.get("match"), "exact_match_rate": 1.0}
    return proven


def bootstrap_mean(vals: list[float], B: int, rng: random.Random) -> dict:
    if not vals:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    means = []
    n = len(vals)
    for _ in range(B):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "mean": statistics.fmean(vals),
        "ci95": [means[int(0.025 * B)], means[int(0.975 * B)]],
        "n": n,
    }


def main() -> None:
    oh_fid = load_fid(FID_OH, FID_OH_FALLBACK)
    swe_fid = load_fid(FID_SWE, FID_SWE_FALLBACK)
    proven_oh = proven_editor_categories(oh_fid, "openhands")
    proven_swe = proven_editor_categories(swe_fid, "swe-agent")

    # Shell evidence (r4 CoFS): bash light remains; editor only if proven above.
    shell_proven = {
        "bash_cofs_r4": {
            "eligible": 43424,
            "exact_match": 43424,
            "exact_match_rate": 1.0,
            "source": "results/lightpath_diff_r4/summary.json",
        }
    }

    # If no editor category is proven at ≥10k zero-mismatch, drop all editor lights.
    editor_proven = bool(proven_oh or proven_swe)

    runs = []
    with RUNS.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            runs.append(json.loads(line))

    # Recompute per-run fractions with editor lights zeroed when unproven.
    # coverage_runs fields: n, n_editor, n_bash, light_editor, light_bash, light_all
    by_fw = {"oh": [], "swe": [], "pooled": []}
    light_all_sum = 0
    bash_sum = 0
    editor_sum = 0
    n_sum = 0
    light_bash_sum = 0
    light_editor_sum = 0

    for r in runs:
        fw = r["fw"]
        n = int(r["n"])
        n_bash = int(r["n_bash"])
        n_editor = int(r["n_editor"])
        lb = int(r["light_bash"])
        le = int(r["light_editor"]) if editor_proven else 0
        # When some but not all editor cats proven we cannot split from aggregates
        # without a re-stream; r6 rule: require zero-mismatch types only, and
        # current fidelity shows no such type → le=0.
        la = lb + le
        frac_all = la / n if n else 0.0
        frac_bash = lb / n_bash if n_bash else None
        frac_editor = le / n_editor if n_editor else None
        row = {
            **r,
            "light_editor_proven": le,
            "light_all_proven": la,
            "frac_all_proven": frac_all,
            "frac_bash": frac_bash,
            "frac_editor_proven": frac_editor,
        }
        by_fw[fw].append(row)
        by_fw["pooled"].append(row)
        light_all_sum += la
        light_bash_sum += lb
        light_editor_sum += le
        bash_sum += n_bash
        editor_sum += n_editor
        n_sum += n

    assert n_sum == DENOM, f"denom drift: {n_sum} != {DENOM}"

    def pack(fw: str, rows: list) -> dict:
        rng = random.Random(SEED)
        fracs = [r["frac_all_proven"] for r in rows]
        bash_fracs = [r["frac_bash"] for r in rows if r["frac_bash"] is not None]
        ed_fracs = [
            r["frac_editor_proven"]
            for r in rows
            if r["frac_editor_proven"] is not None
        ]
        n_calls = sum(r["n"] for r in rows)
        n_bash = sum(r["n_bash"] for r in rows)
        n_ed = sum(r["n_editor"] for r in rows)
        la = sum(r["light_all_proven"] for r in rows)
        lb = sum(r["light_bash"] for r in rows)
        le = sum(r["light_editor_proven"] for r in rows)
        return {
            "framework": fw,
            "n_runs": len(rows),
            "sandbox_calls": n_calls,
            "bash_calls": n_bash,
            "editor_calls": n_ed,
            "light_all_micro": la / n_calls if n_calls else 0.0,
            "light_bash_micro": lb / n_bash if n_bash else 0.0,
            "light_editor_micro": le / n_ed if n_ed else 0.0,
            "light_all_per_run": bootstrap_mean(fracs, BOOT_B, rng),
            "light_bash_per_run": bootstrap_mean(bash_fracs, BOOT_B, random.Random(SEED + 1)),
            "light_editor_per_run": bootstrap_mean(ed_fracs, BOOT_B, random.Random(SEED + 2)),
            "coverage_all_tools": la / n_calls if n_calls else 0.0,
            "coverage_bash": lb / n_bash if n_bash else 0.0,
            "coverage_editor": le / n_ed if n_ed else 0.0,
        }

    summary = {
        "round": 6,
        "eval_rule": "sha1(instance_id) odd",
        "audited_denominator": DENOM,
        "all_tool_calls": n_sum,
        "bash_calls": bash_sum,
        "editor_calls": editor_sum,
        "eligible_all_tools": light_all_sum,
        "coverage_all_tools": light_all_sum / n_sum,
        "coverage_bash": light_bash_sum / bash_sum if bash_sum else 0.0,
        "coverage_editor": light_editor_sum / editor_sum if editor_sum else 0.0,
        "proven_editor_categories": {"openhands": proven_oh, "swe-agent": proven_swe},
        "shell_proven": shell_proven,
        "editor_proven_any": editor_proven,
        "fidelity_sources": {
            "openhands": str(FID_OH if FID_OH.is_file() else FID_OH_FALLBACK),
            "swe-agent": str(FID_SWE if FID_SWE.is_file() else FID_SWE_FALLBACK),
        },
        "openhands": pack("oh", by_fw["oh"]),
        "swe_agent": pack("swe", by_fw["swe"]),
        "pooled": pack("pooled", by_fw["pooled"]),
        "notes": {
            "rule": (
                "Light only if op type has zero mismatches on FRESH fidelity "
                f"(≥{MIN_COMPARES}/fw) or is in bash CoFS 100% exact set."
            ),
            "bootstrap": f"B={BOOT_B} over runs, 95% CI",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2))
    econ = {
        "source": "proven-only r6",
        "round": 6,
        "eval_rule": "sha1(instance_id) odd",
        "coverage_all_tools": summary["coverage_all_tools"],
        "coverage_bash": summary["coverage_bash"],
        "coverage_editor": summary["coverage_editor"],
        "eligible_all_tools": light_all_sum,
        "all_tool_calls": DENOM,
        "bash_calls": bash_sum,
        "editor_calls": editor_sum,
        "audited_denominator": DENOM,
        "openhands": {
            "coverage_all_tools": summary["openhands"]["coverage_all_tools"],
            "coverage_bash": summary["openhands"]["coverage_bash"],
            "coverage_editor": summary["openhands"]["coverage_editor"],
            "sandbox_calls": summary["openhands"]["sandbox_calls"],
            "n_runs": summary["openhands"]["n_runs"],
        },
        "swe_agent": {
            "coverage_all_tools": summary["swe_agent"]["coverage_all_tools"],
            "coverage_bash": summary["swe_agent"]["coverage_bash"],
            "coverage_editor": summary["swe_agent"]["coverage_editor"],
            "sandbox_calls": summary["swe_agent"]["sandbox_calls"],
            "n_runs": summary["swe_agent"]["n_runs"],
        },
        "pooled": {
            "coverage_all_tools": summary["coverage_all_tools"],
            "coverage_bash": summary["coverage_bash"],
            "coverage_editor": summary["coverage_editor"],
            "sandbox_calls": DENOM,
            "n_runs": summary["pooled"]["n_runs"],
        },
        "proven_editor_categories": summary["proven_editor_categories"],
    }
    (OUT / "coverage_for_economics.json").write_text(json.dumps(econ, indent=2))
    print(json.dumps({
        "coverage_all_tools": summary["coverage_all_tools"],
        "coverage_bash": summary["coverage_bash"],
        "coverage_editor": summary["coverage_editor"],
        "proven_oh": proven_oh,
        "proven_swe": proven_swe,
        "pooled_ci": summary["pooled"]["light_all_per_run"],
    }, indent=2))


if __name__ == "__main__":
    main()
