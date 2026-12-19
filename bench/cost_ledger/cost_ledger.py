"""Per-run Cost Ledger over real public coding-agent trajectories.

Streams nebius/SWE-rebench-openhands-trajectories and nebius/SWE-agent-trajectories
(8,000 runs per framework; OpenHands filtered to tasks with >= 5 runs).
Splits per-run dollars and wall-clock time into:
  (1) LLM input tokens, (2) LLM output tokens, (3) sandbox compute-seconds,
  (4) environment setup, (5) idle/think time while sandbox is held.
"""
import collections
import json
import os
import shutil
import subprocess as sp
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")

T0 = time.time()
OUT = Path(os.environ.get("CL_OUT", "/kaggle/working"))
if os.environ.get("CL_OUT") or Path("/kaggle/working").exists():
    OUT.mkdir(parents=True, exist_ok=True)

MAX_RUNS_OH = int(os.environ.get("MAX_RUNS_OH", "8000"))
MAX_RUNS_SWE = int(os.environ.get("MAX_RUNS_SWE", "8000"))
OH_MIN_RUNS_PER_TASK = int(os.environ.get("OH_MIN_RUNS_PER_TASK", "5"))


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


sp.run("pip install -q pyarrow huggingface_hub tiktoken", shell=True, check=False)
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")

DEFAULT_PRICES = {
    "metadata": {
        "checked_date": "2026-12-17",
        "currency": "USD",
        "notes": "All rates are public list prices as of Dec 2026 or measured internal baselines from notes/FACTS.md and 15_FINAL_VERDICT.md.",
    },
    "llm_schedules": {
        "frontier_sonnet_nocache": {
            "label": "Frontier Sonnet-class ($3/$15, no cache)",
            "input_per_mtok": 3.0,
            "output_per_mtok": 15.0,
            "prompt_caching": False,
            "cache_read_mult": 1.0,
            "cache_write_mult": 1.0,
            "citation_url": "https://docs.anthropic.com/en/docs/about-claude/pricing",
        },
        "frontier_sonnet_cached": {
            "label": "Frontier Sonnet-class ($3/$15, 0.1x cache)",
            "input_per_mtok": 3.0,
            "output_per_mtok": 15.0,
            "prompt_caching": True,
            "cache_read_mult": 0.1,
            "cache_write_mult": 1.25,
            "citation_url": "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
        },
        "cheap_025_125_nocache": {
            "label": "Cheap model ($0.25/$1.25, no cache)",
            "input_per_mtok": 0.25,
            "output_per_mtok": 1.25,
            "prompt_caching": False,
            "cache_read_mult": 1.0,
            "cache_write_mult": 1.0,
            "citation_url": "https://docs.anthropic.com/en/docs/about-claude/pricing",
        },
        "cheap_025_125_cached": {
            "label": "Cheap model ($0.25/$1.25, 0.1x cache)",
            "input_per_mtok": 0.25,
            "output_per_mtok": 1.25,
            "prompt_caching": True,
            "cache_read_mult": 0.1,
            "cache_write_mult": 1.25,
            "citation_url": "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
        },
    },
    "sandbox_schedules": {
        "e2b_2vcpu_4gib": {
            "label": "E2B (2 vCPU, 4 GiB, always-on)",
            "vcpu": 2,
            "gib": 4.0,
            "usd_per_vcpu_s": 0.000014,
            "usd_per_gib_s": 0.0000045,
            "usd_per_s": 0.000046,
            "pause_on_idle": False,
            "setup_s": 7.8,
            "resume_cost_usd": 0.0,
            "paused_storage_usd_per_s": 0.0,
            "citation_url": "https://docs.e2b.dev/faq/calculate-sandbox-price",
        },
        "modal_2vcpu_4gib": {
            "label": "Modal Sandbox (1 core/2 vCPU, 4 GiB, always-on)",
            "vcpu": 2,
            "gib": 4.0,
            "usd_per_vcpu_s": 0.00001971,
            "usd_per_gib_s": 0.00000667,
            "usd_per_s": 0.0000661,
            "pause_on_idle": False,
            "setup_s": 7.8,
            "resume_cost_usd": 0.0,
            "paused_storage_usd_per_s": 0.0,
            "citation_url": "https://modal.com/pricing",
        },
        "jasmine_pause_on_idle": {
            "label": "Jasmine on-demand ($0.03/h, pause-on-idle)",
            "vcpu": 4,
            "gib": 8.0,
            "usd_per_vcpu_s": None,
            "usd_per_gib_s": None,
            "usd_per_s": 0.000008333333333333334,
            "pause_on_idle": True,
            "setup_s": 1.95,
            "resume_cost_usd": 0.00001,
            "paused_storage_usd_per_s": 1.2777777777777778e-10,
            "citation_url": "internal:bench/ic3_sim/ic3_sim.py (P_VM_PER_S=0.03/3600, B1 setup=1.95s, P_CPU_RESUME=1e-5)",
        },
    },
    "latency_assumptions": {
        "output_tok_per_s": 60.0,
        "ttft_s": 1.0,
        "tool_exec_min_s": 1.0,
        "tool_exec_max_s": 6.0,
        "tool_exec_s_per_call": 0.15,
        "tool_exec_source": "notes/FACTS.md E3 measured 460 s over 72 runs (1-6 s/run)",
    },
}


def load_prices():
    p = Path(__file__).resolve().parent / "prices.json"
    if p.is_file():
        return json.loads(p.read_text())
    return DEFAULT_PRICES


def msg_full_text(m) -> str:
    parts = []
    t = m.get("content")
    if isinstance(t, list):
        for x in t:
            if isinstance(x, dict):
                parts.append(str(x.get("text") or ""))
            elif isinstance(x, str):
                parts.append(x)
    elif isinstance(t, str):
        parts.append(t)
    elif t is not None:
        parts.append(str(t))
    else:
        txt = m.get("text")
        if txt:
            parts.append(str(txt))

    tcs = m.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    parts.append(str(fn.get("name") or ""))
                    parts.append(str(fn.get("arguments") or ""))
    return "\n".join(p for p in parts if p)


def count_toks(text: str) -> int:
    if not text:
        return 0
    return len(ENC.encode(text, disallowed_special=()))


def extract_run_metrics(traj, fw: str, lat_cfg: dict):
    """Extract per-run token and latency metrics from a trajectory."""
    if not traj or not isinstance(traj, (list, tuple)):
        return None

    cum_tokens = 0
    prev_step_in = 0
    total_in = 0
    total_out = 0
    total_cached_in = 0
    total_new_in = 0
    n_llm_steps = 0
    n_tool_calls = 0
    has_real_usage = False
    has_timestamps = False

    ttft_s = lat_cfg["ttft_s"]
    out_tps = lat_cfg["output_tok_per_s"]
    idle_think_s = 0.0

    for m in traj:
        if not isinstance(m, dict):
            continue
        # Check for real usage / timestamp fields
        if any(k in m for k in ("usage", "token_usage", "prompt_tokens", "input_tokens")):
            has_real_usage = True
        if any(k in m for k in ("timestamp", "created_at", "latency", "elapsed")):
            has_timestamps = True

        role = str(m.get("role") or "").lower()
        toks = count_toks(msg_full_text(m))

        if role in ("assistant", "ai"):
            step_in = cum_tokens
            step_out = toks
            cached_in = prev_step_in
            new_in = max(0, step_in - prev_step_in)

            total_in += step_in
            total_out += step_out
            total_cached_in += cached_in
            total_new_in += new_in
            n_llm_steps += 1
            idle_think_s += ttft_s + (step_out / out_tps)

            if fw == "oh" and isinstance(m.get("tool_calls"), list):
                n_tool_calls += len(m["tool_calls"])
            elif fw == "swe":
                n_tool_calls += 1

            prev_step_in = step_in
            cum_tokens += step_out
        else:
            cum_tokens += toks

    if n_llm_steps == 0 or (total_in + total_out) == 0:
        return None

    tool_exec_s = min(
        lat_cfg["tool_exec_max_s"],
        max(lat_cfg["tool_exec_min_s"], lat_cfg["tool_exec_s_per_call"] * max(1, n_tool_calls)),
    )

    return {
        "n_llm_steps": n_llm_steps,
        "n_tool_calls": n_tool_calls,
        "total_in": total_in,
        "total_out": total_out,
        "total_cached_in": total_cached_in,
        "total_new_in": total_new_in,
        "idle_think_s": idle_think_s,
        "tool_exec_s": tool_exec_s,
        "has_real_usage": has_real_usage,
        "has_timestamps": has_timestamps,
    }


def pct(sorted_vals, p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_dist(vals):
    if not vals:
        return {"p10": 0.0, "median": 0.0, "p90": 0.0, "mean": 0.0}
    s = sorted(vals)
    return {
        "p10": round(pct(s, 0.10), 6),
        "median": round(pct(s, 0.50), 6),
        "p90": round(pct(s, 0.90), 6),
        "mean": round(sum(s) / len(s), 6),
    }


def ingest_oh(max_runs: int, min_runs_per_task: int, lat_cfg: dict):
    log("downloading nebius/SWE-rebench-openhands-trajectories ...")
    p = hf_hub_download(
        "nebius/SWE-rebench-openhands-trajectories",
        "trajectories.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(p)
    schema_names = pf.schema_arrow.names
    log("oh schema:", schema_names)

    # Pass 1: count runs per instance_id to filter tasks with >= min_runs_per_task
    task_counts = collections.Counter()
    for b in pf.iter_batches(batch_size=4096, columns=["instance_id"]):
        for iid in b.to_pydict()["instance_id"]:
            task_counts[str(iid)] += 1
    eligible_iids = {iid for iid, c in task_counts.items() if c >= min_runs_per_task}
    log(
        f"oh total tasks={len(task_counts)}, eligible(>={min_runs_per_task} runs)={len(eligible_iids)}, "
        f"eligible_runs={sum(c for iid, c in task_counts.items() if iid in eligible_iids)}"
    )

    runs = []
    seen_tasks = collections.Counter()
    for b in pf.iter_batches(batch_size=64, columns=["instance_id", "trajectory"]):
        d = b.to_pydict()
        for i in range(len(d["instance_id"])):
            if len(runs) >= max_runs:
                break
            iid = str(d["instance_id"][i])
            if iid not in eligible_iids:
                continue
            m = extract_run_metrics(d["trajectory"][i], "oh", lat_cfg)
            if m is None:
                continue
            runs.append(m)
            seen_tasks[iid] += 1
            if len(runs) % 1000 == 0:
                log("oh processed", len(runs), "tasks", len(seen_tasks))
        if len(runs) >= max_runs:
            break

    log(f"oh done: runs={len(runs)}, unique_tasks={len(seen_tasks)}")
    return runs, {
        "schema_columns": schema_names,
        "total_tasks_in_dataset": len(task_counts),
        "eligible_tasks_ge5": len(eligible_iids),
        "sampled_runs": len(runs),
        "sampled_unique_tasks": len(seen_tasks),
        "real_usage_runs": sum(1 for r in runs if r["has_real_usage"]),
        "timestamp_runs": sum(1 for r in runs if r["has_timestamps"]),
    }


def ingest_swe(max_runs: int, lat_cfg: dict):
    runs = []
    seen_tasks = collections.Counter()
    schema_names = []
    for si in range(12):
        if len(runs) >= max_runs:
            break
        spath = hf_hub_download(
            "nebius/SWE-agent-trajectories",
            f"data/train-{si:05d}-of-00012.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(spath)
        names = pf.schema_arrow.names
        if not schema_names:
            schema_names = names
            log("swe schema:", schema_names)
        idc = "instance_id" if "instance_id" in names else names[0]
        for b in pf.iter_batches(batch_size=64, columns=[idc, "trajectory"]):
            d = b.to_pydict()
            for j in range(len(d[idc])):
                if len(runs) >= max_runs:
                    break
                iid = str(d[idc][j])
                m = extract_run_metrics(d["trajectory"][j], "swe", lat_cfg)
                if m is None:
                    continue
                runs.append(m)
                seen_tasks[iid] += 1
                if len(runs) % 1000 == 0:
                    log("swe processed", len(runs), "tasks", len(seen_tasks))
            if len(runs) >= max_runs:
                break
        log(f"swe shard {si} done, runs={len(runs)}")

    log(f"swe done: runs={len(runs)}, unique_tasks={len(seen_tasks)}")
    return runs, {
        "schema_columns": schema_names,
        "sampled_runs": len(runs),
        "sampled_unique_tasks": len(seen_tasks),
        "real_usage_runs": sum(1 for r in runs if r["has_real_usage"]),
        "timestamp_runs": sum(1 for r in runs if r["has_timestamps"]),
    }


def analyze_framework(runs: list, prices: dict):
    llm_scheds = prices["llm_schedules"]
    sb_scheds = prices["sandbox_schedules"]

    # Base workload stats
    workload = {
        "n_runs": len(runs),
        "llm_steps": summarize_dist([r["n_llm_steps"] for r in runs]),
        "tool_calls": summarize_dist([r["n_tool_calls"] for r in runs]),
        "input_tokens": summarize_dist([r["total_in"] for r in runs]),
        "output_tokens": summarize_dist([r["total_out"] for r in runs]),
        "cached_input_tokens": summarize_dist([r["total_cached_in"] for r in runs]),
        "new_input_tokens": summarize_dist([r["total_new_in"] for r in runs]),
        "tool_exec_s": summarize_dist([r["tool_exec_s"] for r in runs]),
        "idle_think_s": summarize_dist([r["idle_think_s"] for r in runs]),
    }

    # Latency breakdown per sandbox schedule (setup_s differs between always-on vs Jasmine warm)
    latency_by_sandbox = {}
    for sb_key, sb in sb_scheds.items():
        setup_s = sb["setup_s"]
        wall_s_list = []
        llm_share_list = []
        setup_share_list = []
        tool_share_list = []
        for r in runs:
            w = setup_s + r["tool_exec_s"] + r["idle_think_s"]
            wall_s_list.append(w)
            llm_share_list.append(r["idle_think_s"] / w)
            setup_share_list.append(setup_s / w)
            tool_share_list.append(r["tool_exec_s"] / w)
        latency_by_sandbox[sb_key] = {
            "setup_s": setup_s,
            "wall_s": summarize_dist(wall_s_list),
            "llm_time_share": summarize_dist(llm_share_list),
            "setup_time_share": summarize_dist(setup_share_list),
            "tool_time_share": summarize_dist(tool_share_list),
        }

    # Cost ledger for every (llm_schedule, sandbox_schedule)
    cost_matrix = {}
    for llm_key, llm in llm_scheds.items():
        in_p = llm["input_per_mtok"]
        out_p = llm["output_per_mtok"]
        caching = llm["prompt_caching"]
        c_read = llm["cache_read_mult"]
        c_write = llm["cache_write_mult"]

        for sb_key, sb in sb_scheds.items():
            rate_s = sb["usd_per_s"]
            setup_s = sb["setup_s"]
            pause = sb["pause_on_idle"]
            res_usd = sb["resume_cost_usd"]
            p_store = sb["paused_storage_usd_per_s"]

            llm_in_list = []
            llm_out_list = []
            sb_comp_list = []
            sb_setup_list = []
            sb_idle_list = []
            infra_list = []
            total_list = []
            infra_share_list = []

            for r in runs:
                if caching:
                    c_in = (
                        (r["total_cached_in"] / 1e6) * (in_p * c_read)
                        + (r["total_new_in"] / 1e6) * (in_p * c_write)
                    )
                else:
                    c_in = (r["total_in"] / 1e6) * in_p
                c_out = (r["total_out"] / 1e6) * out_p

                c_comp = r["tool_exec_s"] * rate_s
                c_setup = setup_s * rate_s
                if pause:
                    c_idle = r["n_llm_steps"] * res_usd + r["idle_think_s"] * p_store
                else:
                    c_idle = r["idle_think_s"] * rate_s

                c_infra = c_comp + c_setup + c_idle
                c_tot = c_in + c_out + c_infra

                llm_in_list.append(c_in)
                llm_out_list.append(c_out)
                sb_comp_list.append(c_comp)
                sb_setup_list.append(c_setup)
                sb_idle_list.append(c_idle)
                infra_list.append(c_infra)
                total_list.append(c_tot)
                infra_share_list.append(c_infra / c_tot if c_tot > 0 else 0.0)

            combo_key = f"{llm_key}__{sb_key}"
            cost_matrix[combo_key] = {
                "llm_schedule": llm_key,
                "sandbox_schedule": sb_key,
                "llm_input_usd": summarize_dist(llm_in_list),
                "llm_output_usd": summarize_dist(llm_out_list),
                "sandbox_compute_usd": summarize_dist(sb_comp_list),
                "env_setup_usd": summarize_dist(sb_setup_list),
                "idle_think_usd": summarize_dist(sb_idle_list),
                "infra_total_usd": summarize_dist(infra_list),
                "total_usd": summarize_dist(total_list),
                "infra_share": summarize_dist(infra_share_list),
                "amdahl_upper_bound_saving": summarize_dist(infra_share_list),
            }

    # Break-even analysis: what LLM price ($/MTok) makes infra >= 30% of total cost?
    # infra / (llm + infra) >= 0.30  <=>  llm <= (7/3) * infra
    breakeven = {}
    for sb_key, sb in sb_scheds.items():
        rate_s = sb["usd_per_s"]
        setup_s = sb["setup_s"]
        pause = sb["pause_on_idle"]
        res_usd = sb["resume_cost_usd"]
        p_store = sb["paused_storage_usd_per_s"]

        p_in_nocache_1to5 = []
        p_in_cached_1to5 = []
        p_blended_total = []

        for r in runs:
            c_comp = r["tool_exec_s"] * rate_s
            c_setup = setup_s * rate_s
            c_idle = (
                (r["n_llm_steps"] * res_usd + r["idle_think_s"] * p_store)
                if pause
                else (r["idle_think_s"] * rate_s)
            )
            c_infra = c_comp + c_setup + c_idle
            llm_budget = (7.0 / 3.0) * c_infra

            # 1:5 input:output ratio, uncached: llm = P_in * (in + 5*out)/1e6
            denom_nc = (r["total_in"] + 5.0 * r["total_out"]) / 1e6
            p_in_nocache_1to5.append(llm_budget / denom_nc if denom_nc > 0 else 0.0)

            # 1:5 input:output ratio, cached (0.1x read, 1.25x write):
            eff_in_c = 0.1 * r["total_cached_in"] + 1.25 * r["total_new_in"]
            denom_c = (eff_in_c + 5.0 * r["total_out"]) / 1e6
            p_in_cached_1to5.append(llm_budget / denom_c if denom_c > 0 else 0.0)

            # Blended $/MTok over all tokens (in + out):
            denom_b = (r["total_in"] + r["total_out"]) / 1e6
            p_blended_total.append(llm_budget / denom_b if denom_b > 0 else 0.0)

        breakeven[sb_key] = {
            "target_infra_share": 0.30,
            "input_per_mtok_1to5_nocache": summarize_dist(p_in_nocache_1to5),
            "input_per_mtok_1to5_cached": summarize_dist(p_in_cached_1to5),
            "blended_per_mtok_all_tokens": summarize_dist(p_blended_total),
        }

    return {
        "workload": workload,
        "latency_by_sandbox": latency_by_sandbox,
        "cost_matrix": cost_matrix,
        "breakeven_30pct_infra": breakeven,
    }


def main():
    prices = load_prices()
    lat_cfg = prices["latency_assumptions"]
    log(
        "Cost Ledger start",
        {"MAX_RUNS_OH": MAX_RUNS_OH, "MAX_RUNS_SWE": MAX_RUNS_SWE, "OH_MIN_RUNS_PER_TASK": OH_MIN_RUNS_PER_TASK},
    )

    oh_runs, oh_meta = ingest_oh(MAX_RUNS_OH, OH_MIN_RUNS_PER_TASK, lat_cfg)
    oh_analysis = analyze_framework(oh_runs, prices)
    del oh_runs

    swe_runs, swe_meta = ingest_swe(MAX_RUNS_SWE, lat_cfg)
    swe_analysis = analyze_framework(swe_runs, prices)
    del swe_runs

    summary = {
        "experiment": "per-run cost ledger",
        "tokenizer": "tiktoken cl100k_base (cumulative context re-sent per step)",
        "prices": prices,
        "ingest": {
            "openhands": oh_meta,
            "swe_agent": swe_meta,
        },
        "openhands": oh_analysis,
        "swe_agent": swe_analysis,
    }

    outp = OUT / "summary.json"
    outp.write_text(json.dumps(summary, indent=2))
    log("wrote", outp)

    # Print compact headline table to kernel log
    for fw_name, fw_data in [("OpenHands", oh_analysis), ("SWE-agent", swe_analysis)]:
        log(f"=== {fw_name} (n={fw_data['workload']['n_runs']}) ===")
        for k, v in fw_data["cost_matrix"].items():
            ish = v["infra_share"]
            tot = v["total_usd"]
            log(
                f"  {k:48s} total_med=${tot['median']:.4f}  "
                f"infra_share med={ish['median']*100:.2f}% (p10={ish['p10']*100:.2f}%, p90={ish['p90']*100:.2f}%)"
            )

    # Scrub working dir + HF cache so `kaggle kernels output` stays tiny.
    shutil.rmtree("/tmp/hf", ignore_errors=True)
    keep = {"summary.json"}
    for p in OUT.iterdir():
        if p.name in keep:
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except Exception:
                pass
    log("scrubbed; keep", sorted(keep))


if __name__ == "__main__":
    main()
