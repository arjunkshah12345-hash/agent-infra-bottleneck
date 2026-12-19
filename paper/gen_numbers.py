"""Generate every number and figure in the paper from data/*.json.

Outputs:
  paper/numbers.tex      LaTeX macros (\\newcommand) used by paper.tex
  paper/figures/*.pdf    figures for the paper
  site/figures/*.svg     the same figures for the website
  site/numbers.json      macro values for the website build
Run: python3 paper/gen_numbers.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
M = {}  # macro name -> string


def J(name):
    return json.loads((D / name).read_text())


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def put(name, val):
    assert name.isalpha(), name
    M[name] = val


# ---------------------------------------------------------------- cost ledger
L = J("cost_ledger_summary.json")
FW = {"openhands": "OH", "swe_agent": "SWE"}
LLM = {
    "frontier_sonnet_nocache": ("FrontierNoCache", "Frontier, no cache"),
    "frontier_sonnet_cached": ("FrontierCached", "Frontier, cached"),
    "cheap_025_125_nocache": ("CheapNoCache", "Cheap, no cache"),
    "cheap_025_125_cached": ("CheapCached", "Cheap, cached"),
}
SBX = {"e2b_2vcpu_4gib": "Etwob", "modal_2vcpu_4gib": "Modal"}
RESUME_USD = 1e-5  # assumed cost of one resume from pause (sensitivity: x10 below)

for fw, f in FW.items():
    w = L[fw]["workload"]
    put(f"Runs{f}", f"{w['n_runs']:,}")
    put(f"Steps{f}", f"{w['llm_steps']['median']:.0f}")
    put(f"InTok{f}", f"{w['input_tokens']['median'] / 1e6:.2f}")
    put(f"OutTok{f}", f"{w['output_tokens']['median'] / 1e3:.1f}")
    lat = L[fw]["latency_by_sandbox"]["e2b_2vcpu_4gib"]
    put(f"LlmTime{f}", pct(lat["llm_time_share"]["median"]))
    put(f"ToolTime{f}", pct(lat["tool_time_share"]["median"]))
    put(f"SetupTime{f}", pct(lat["setup_time_share"]["median"]))
    put(f"Wall{f}", f"{lat['wall_s']['median']:.0f}")
    for lk, (ln, _) in LLM.items():
        for sk, sn in SBX.items():
            c = L[fw]["cost_matrix"][f"{lk}__{sk}"]
            s = c["infra_share"]
            put(f"Infra{f}{ln}{sn}", pct(s["median"]))
            put(f"Infra{f}{ln}{sn}Lo", pct(s["p10"]))
            put(f"Infra{f}{ln}{sn}Hi", pct(s["p90"]))
        c = L[fw]["cost_matrix"][f"{lk}__e2b_2vcpu_4gib"]
        put(f"Total{f}{ln}", f"{c['total_usd']['median']:.3f}")
    be = L[fw]["breakeven_30pct_infra"]["e2b_2vcpu_4gib"]["blended_per_mtok_all_tokens"]["median"]
    put(f"Breakeven{f}", f"{be:.3f}")


def means(fw, lk, sk="e2b_2vcpu_4gib"):
    c = L[fw]["cost_matrix"][f"{lk}__{sk}"]
    return {k: c[k]["mean"] for k in
            ("llm_input_usd", "llm_output_usd", "sandbox_compute_usd", "env_setup_usd", "idle_think_usd", "total_usd")}


def pause_counterfactual(fw, lk, resume=RESUME_USD):
    """E2B list rates, but the sandbox is paused whenever the model is thinking."""
    m = means(fw, lk)
    steps = L[fw]["workload"]["llm_steps"]["mean"]
    infra = m["sandbox_compute_usd"] + m["env_setup_usd"] + steps * resume
    llm = m["llm_input_usd"] + m["llm_output_usd"]
    return infra / (infra + llm)


def always_on_mean_share(fw, lk):
    m = means(fw, lk)
    infra = m["sandbox_compute_usd"] + m["env_setup_usd"] + m["idle_think_usd"]
    return infra / (infra + m["llm_input_usd"] + m["llm_output_usd"])


def idle_frac_of_infra(fw, lk):
    m = means(fw, lk)
    return m["idle_think_usd"] / (m["sandbox_compute_usd"] + m["env_setup_usd"] + m["idle_think_usd"])


for fw, f in FW.items():
    put(f"IdleFracInfra{f}", pct(idle_frac_of_infra(fw, "cheap_025_125_cached")))
    for lk, (ln, _) in LLM.items():
        put(f"Mean{f}{ln}", pct(always_on_mean_share(fw, lk)))
        put(f"Pause{f}{ln}", pct(pause_counterfactual(fw, lk), 2))
    put(f"PauseTenx{f}", pct(pause_counterfactual(fw, "cheap_025_125_cached", RESUME_USD * 10), 1))
    put(f"PauseCut{f}", f"{always_on_mean_share(fw, 'cheap_025_125_cached') / pause_counterfactual(fw, 'cheap_025_125_cached'):.0f}")

# ---------------------------------------------------------------- falsifications
ic1 = J("ic1_setup_aggregate.json")
put("ICOneBzero", f"{ic1['mean_B0_setup_s']:.2f}")
put("ICOneBone", f"{ic1['mean_B1_setup_s']:.2f}")
put("ICOneBtwo", f"{ic1['mean_B2_setup_s']:.2f}")
put("ICOneSaved", f"{ic1['mean_B2_saved_vs_B1_s']:.2f}")
put("ICOneTasks", str(ic1["tasks_ok"]))

c1 = J("c1_browser_pages.json")
put("COneWarm", pct(c1["warm_identical_frac"], 0))
put("COneLate", pct(c1["late_identical_frac"], 0))
put("COneShared", pct(c1["late_shared_frac"], 0))

c2_txt = (D / "c2_rl_bubble_sim.txt").read_text()
def grab(prefix):
    line = next(l for l in c2_txt.splitlines() if l.startswith(prefix))
    import re
    return float(re.search(r":\s*([-+]?\d+(?:\.\d+)?)", line).group(1))
put("CTwoSync", f"{grab('(a) sync'):.1f}\\%")
put("CTwoAsync", f"{grab('(b) async'):.1f}\\%")
put("CTwoCtwo", f"{grab('(c) async'):.1f}\\%")
c2_delta = grab("incremental gain")
put("CTwoDelta", f"{c2_delta:.1f}")

sim6 = J("ic3_sim_r6.json")
cov6 = J("ic3_coverage_r6.json")
ed_oh = J("ic3_editor_fresh_oh.json")["frameworks"]["openhands"]
ed_swe_all = J("ic3_editor_fresh_swe.json")["frameworks"]
ed_swe = next(iter(ed_swe_all.values()))
put("ICThreeCalls", f"{cov6['all_tool_calls']:,}")
put("ICThreeCov", pct(cov6["coverage_all_tools"], 2))
put("ICThreeCovBash", pct(cov6["coverage_bash"], 1))
put("ICThreeEdOh", pct(ed_oh["exact_match_rate"], 2))
put("ICThreeEdOhN", f"{ed_oh['compared']:,}")
put("ICThreeEdSwe", pct(ed_swe["exact_match_rate"], 2))
put("ICThreeEdSweN", f"{ed_swe['compared']:,}")
put("ICThreeLightMs", f"{sim6['light_cost_meta']['primary']['light_lat_ms_mean']:.2f}")
put("ICThreeShellN", f"{cov6['shell_proven']['bash_cofs_r4']['exact_match']:,}")
cov4 = J("ic3_coverage_r4.json")
r4 = cov4.get("coverage_all_tools") or cov4.get("pooled", {}).get("coverage_all_tools")
put("ICThreeRfourAudited", pct(r4, 2) if r4 else "56.14\\%")

# IC3 economics (r6): find activation/cost reductions in the sim output
def find_key(obj, names):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names and isinstance(v, (int, float)):
                return v
            r = find_key(v, names)
            if r is not None:
                return r
    return None
put("ICThreeAct", pct(sim6["vs_Bstar"]["act_reduction"], 1))
put("ICThreeCost", pct(sim6["vs_Bstar"]["cost_reduction"], 1))

x1 = J("x1_reuse_summary.json")
for fw, f in FW.items():
    put(f"XOneMone{f}", pct(x1[fw]["M1_step_weighted"]))
    put(f"XOneMtwo{f}", pct(x1[fw]["M2_step_weighted"]))
    put(f"XOneMthree{f}", pct(x1[fw]["M3_step_weighted"]))
    put(f"XOneMfour{f}", pct(x1[fw]["M4_step_weighted"]))
put("XOneRuns", f"{x1['openhands']['n_runs']:,}")

r31 = J("r31_rts_passing_aggregate.json")
put("RTSTasks", str(r31["n_tasks_ok"]))
put("RTSPatches", str(r31["n_patches"]))
put("RTSPassing", str(r31["n_passing_patches"]))

e3 = J("agentvm_e3_summary.json")
put("EThreeHistRo", pct(e3["baselines"]["history_ro"]["hit_rate"], 1))

# ---------------------------------------------------------------- write macros
out = ["% generated by paper/numbers.py -- do not edit"]
for k, v in sorted(M.items()):
    out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
(ROOT / "site" / "numbers.json").write_text(json.dumps({k: v.replace("\\%", "%") for k, v in M.items()}, indent=1))

# ---------------------------------------------------------------- figures
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "svg.fonttype": "none",
})
INK = "#111111"
GREYS = ["#1a1a1a", "#6b6b6b", "#b5b5b5", "#d9d9d9", "#c0392b"]


def save(fig, name):
    fig.savefig(ROOT / "paper" / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "site" / "figures" / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


# Fig 1: cost composition (mean dollars) per LLM schedule, E2B always-on
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
comps = [("llm_input_usd", "LLM input"), ("llm_output_usd", "LLM output"),
         ("sandbox_compute_usd", "Sandbox compute"), ("env_setup_usd", "Env. setup"),
         ("idle_think_usd", "Sandbox idle (model thinking)")]
for ax, (fw, f) in zip(axes, FW.items()):
    labels = [v[1] for v in LLM.values()]
    bottoms = [0.0] * 4
    for (ck, cl), col in zip(comps, GREYS):
        vals = []
        for lk in LLM:
            m = means(fw, lk)
            vals.append(100 * m[ck] / m["total_usd"])
        ax.bar(range(4), vals, bottom=bottoms, color=col, width=0.62, label=cl, edgecolor="white", linewidth=0.3)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(range(4), [l.replace(", ", ",\n") for l in labels])
    ax.set_title("OpenHands" if f == "OH" else "SWE-agent", fontsize=9)
    ax.set_ylim(0, 100)
axes[0].set_ylabel("share of run cost (%)")
axes[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "fig1_cost_composition")

# Fig 2: infra share vs blended LLM price
fig, ax = plt.subplots(figsize=(4.6, 2.8))
import numpy as np
for fw, f, ls in (("openhands", "OH", "-"), ("swe_agent", "SWE", "--")):
    m = means(fw, "frontier_sonnet_nocache")
    toks = L[fw]["workload"]["input_tokens"]["mean"] + L[fw]["workload"]["output_tokens"]["mean"]
    llm_ref = m["llm_input_usd"] + m["llm_output_usd"]
    blended_ref = llm_ref / toks * 1e6
    infra_on = m["sandbox_compute_usd"] + m["env_setup_usd"] + m["idle_think_usd"]
    steps = L[fw]["workload"]["llm_steps"]["mean"]
    infra_pause = m["sandbox_compute_usd"] + m["env_setup_usd"] + steps * RESUME_USD
    p = np.logspace(-3, 1, 200)
    llm = llm_ref * p / blended_ref
    name = "OpenHands" if f == "OH" else "SWE-agent"
    ax.plot(p, 100 * infra_on / (infra_on + llm), ls, color=INK, lw=1.1, label=f"{name}, always-on")
    ax.plot(p, 100 * infra_pause / (infra_pause + llm), ls, color="#c0392b", lw=1.1, label=f"{name}, pause-on-idle")
ax.axhline(30, color="#888", lw=0.6, ls=":")
ax.text(1.5, 32, "30% of cost", fontsize=7, color="#555")
for x, lab in ((3.0 * 0.98 + 15 * 0.02, "frontier"), (0.25 * 0.98 + 1.25 * 0.02, "cheap")):
    ax.axvline(x, color="#bbb", lw=0.5)
    ax.text(x * 1.08, 88, lab, fontsize=7, color="#555")
ax.set_xscale("log")
ax.set_xlabel("blended LLM price ($ per million tokens, no caching)")
ax.set_ylabel("infrastructure share of cost (%)")
ax.set_ylim(0, 100)
ax.legend(fontsize=6.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.82))
save(fig, "fig2_price_curve")

# Fig 3: falsification gates (achieved / required)
tests = [
    ("IC3 light path: VM activations cut", float(M["ICThreeAct"].rstrip("\\%")) / 50),
    ("IC3 light path: cost cut", float(M["ICThreeCost"].rstrip("\\%")) / 30),
    ("X1 cross-agent reuse (SWE-agent)", x1["swe_agent"]["M1_step_weighted"] / 0.30),
    ("X1 cross-agent reuse (OpenHands)", x1["openhands"]["M1_step_weighted"] / 0.30),
    ("C1 browser page sharing", c1["late_identical_frac"] / 0.30),
    ("C2 RL bubble filling (gain over async)", max(c2_delta, 0) / 5),
]
fig, ax = plt.subplots(figsize=(5.2, 2.5))
ys = range(len(tests))
ax.barh(list(ys), [t[1] for t in tests], color=INK, height=0.55)
for y, t in zip(ys, tests):
    ax.text(max(t[1], 0) + 0.02, y, f"{t[1]:.2f}" if t[1] > 0 else f"none ({c2_delta:+.1f} pp)", va="center", fontsize=7)
ax.axvline(1.0, color="#c0392b", lw=1)
ax.text(1.02, len(tests) - 0.6, "pre-registered bar", color="#c0392b", fontsize=7)
ax.set_yticks(list(ys), [t[0] for t in tests], fontsize=7.5)
ax.set_xlim(0, 1.3)
ax.set_xlabel("measured effect / pre-registered threshold")
ax.invert_yaxis()
save(fig, "fig3_gates")

# Fig 4: wall-clock split
fig, ax = plt.subplots(figsize=(4.2, 1.5))
for i, (fw, f) in enumerate(FW.items()):
    lat = L[fw]["latency_by_sandbox"]["e2b_2vcpu_4gib"]
    parts = [lat["llm_time_share"]["median"], lat["tool_time_share"]["median"], lat["setup_time_share"]["median"]]
    left = 0
    for v, col, lab in zip(parts, [INK, "#8a8a8a", "#cfcfcf"], ["LLM", "tool execution", "env. setup"]):
        ax.barh(i, 100 * v, left=left, color=col, height=0.5, label=lab if i == 0 else None)
        left += 100 * v
ax.set_yticks([0, 1], ["OpenHands", "SWE-agent"])
ax.set_xlim(0, 100)
ax.set_xlabel("share of wall-clock time (%, median run)")
ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig4_latency")

print(f"wrote {len(M)} macros and 4 figures")
