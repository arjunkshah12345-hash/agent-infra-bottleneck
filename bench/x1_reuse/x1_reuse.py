"""X1: cross-agent work reuse falsification (see notes/x1_prereg.md).

Streams nebius OpenHands + SWE-agent trajectories; HF cache under /tmp.
Reuses q1 shell classifier from bench/ic3_sim/extract_traces.py.
"""
import collections, json, os, random, re, time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
T0 = time.time()
OUT = Path(os.environ.get("X1_OUT", "/kaggle/working"))
if os.environ.get("X1_OUT") or Path("/kaggle/working").exists():
    OUT.mkdir(parents=True, exist_ok=True)
MAX_RUNS_OH = int(os.environ.get("MAX_RUNS_OH", "8000"))
MAX_RUNS_SWE = int(os.environ.get("MAX_RUNS_SWE", "8000"))
SEED = int(os.environ.get("SEED", "0"))
# Cap tasks with many siblings to bound RAM; still process all runs until MAX.
MAX_RUNS_PER_TASK = int(os.environ.get("MAX_RUNS_PER_TASK", "40"))


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


import subprocess as sp

sp.run("pip install -q pyarrow huggingface_hub", shell=True, check=False)
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# --- classifier (q1 / extract_traces.py) ---
Q = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n.*?\n\1\b", re.S)
SAFE_REDIR = re.compile(r"\d?>&\d|&?\d?>>?\s*/dev/null")
RO = set(
    """ls cat head tail grep egrep fgrep rg find wc pwd echo printf tree which file stat du df sort uniq cut awk sed
nl less more diff cmp basename dirname realpath readlink true false history date id whoami uname type test [ env printenv
hostname tr column xxd od hexdump md5sum sha256sum sha1sum jq yq locate whereis apropos man help ps top free uptime nproc
lsof netstat ss sleep clear set""".split()
)
GIT_RO = set(
    "status log diff show branch grep ls-files blame rev-parse describe shortlog remote config tag reflog ls-tree cat-file stash-list".split()
)
PY_RO = re.compile(r"^(python3?|pip3?)\s+(--version|-V|list|show|freeze|-c\s+''\s*$)")


def segs(c):
    return [s.strip() for s in re.split(r"&&|\|\||;|\||\n", c) if s.strip()]


def classify_shell(cmd):
    if re.match(r"^\s*(C-c|C-d|C-z)\s*$", cmd):
        return "interrupt", None
    c = HEREDOC.sub(" HEREDOC ", cmd)
    c = Q.sub("''", c)
    cd = None
    if ">" in SAFE_REDIR.sub("", c):
        return "mut", None
    for s in segs(c):
        w = s.split()
        while w and re.match(r"^\w+=", w[0]):
            w = w[1:]
        while w and w[0] in ("sudo", "time", "timeout", "nice", "command", "builtin"):
            w = w[2:] if w[0] == "timeout" and len(w) > 1 else w[1:]
        if not w:
            continue
        p = w[0].split("/")[-1]
        if p == "cd":
            cd = w[1] if len(w) > 1 else "~"
            continue
        if p == "git" and len(w) > 1 and w[1] in GIT_RO and not (
            w[1] in ("branch", "tag", "remote", "config", "stash")
            and len(w) > 2
            and not w[2].startswith("-")
        ):
            continue
        if p == "sed" and any(x.startswith("-i") or x == "--in-place" for x in w[1:]):
            return "mut", None
        if p == "find" and any(x in ("-delete", "-exec", "-execdir", "-ok", "-fprint") for x in w):
            return "mut", None
        if p == "awk" and "system" in s:
            return "mut", None
        if p in RO:
            continue
        if PY_RO.match(" ".join(w)):
            continue
        return "mut", None
    return "ro", cd


def msg_text(m):
    t = m.get("content")
    if isinstance(t, list):
        return " ".join(x.get("text", "") for x in t if isinstance(x, dict))
    if t is None:
        t = m.get("text") or ""
    return t if isinstance(t, str) else str(t)


def collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


# editor view line-range: path + optional start/end ints at end of arg list / command
LINE_RANGE_TAIL = re.compile(
    r"(?:,\s*|\s+)(?:start[_ ]?line|view[_ ]?range|line[_ ]?range)?\s*[:=]?\s*\d+(?:\s*[,\-–]\s*\d+)?\s*$",
    re.I,
)
TRAILING_INTS = re.compile(r"(?:\s+\d+){1,2}\s*$")


def normalize_editor_view(path_or_cmd: str) -> str:
    s = collapse_ws(path_or_cmd)
    s2 = LINE_RANGE_TAIL.sub("", s)
    if s2 != s:
        return collapse_ws(s2)
    # bare: "view path/to/file.py 10 40" or "path/to/file.py 10 40"
    parts = s.split(" ")
    while len(parts) >= 2 and parts[-1].isdigit():
        parts.pop()
    return " ".join(parts)


def is_env_probe(kind: str, text: str) -> bool:
    """ls/find/tree, test discovery, reproduce-script style exact commands."""
    c = collapse_ws(text).lower()
    if not c:
        return False
    if kind == "shell":
        # directory probes
        if re.match(r"^(ls|find|tree|dir|ll)\b", c):
            return True
        # test discovery
        if re.search(
            r"\b(pytest\s+--collect-only|pytest\s+-q\s+--collect|python\s+-m\s+unittest\s+discover|"
            r"nosetests\s+-l|tox\s+--listenvs|find\b.*\btest_.*\.py)\b",
            c,
        ):
            return True
        # reproduce scripts often named reproduce*.py / run_reproduce / reproduce.sh
        if re.search(r"\b(reproduce|repro)(_|\.|$|\s)", c) and re.search(
            r"\b(python3?|bash|sh|\./)\b", c
        ):
            return True
        if re.match(r"^(\./)?reproduce(\.sh|\.py)?(\s|$)", c):
            return True
    return False


def repo_from_iid(iid: str) -> str:
    # SWE-bench style: owner__repo-issue_num → owner/repo
    s = str(iid)
    if "__" in s:
        owner, rest = s.split("__", 1)
        # strip trailing -digits issue id: repo-name may contain hyphens
        m = re.match(r"^(.+)-\d+$", rest)
        repo = m.group(1) if m else rest
        return f"{owner}/{repo}"
    return s


# Step record: dict with keys used in analysis
# key, eligible_a (pre-edit RO), eligible_b (env probe), is_explore, is_write, tok


def oh_steps(traj):
    pending = {}
    steps = []
    last_asst_chars = 0
    for m in traj:
        role = m.get("role")
        if role == "assistant":
            last_asst_chars = len(msg_text(m))
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    name = tc["function"]["name"]
                    try:
                        a = json.loads(tc["function"]["arguments"] or "{}")
                    except Exception:
                        a = {}
                    pending[tc["id"]] = (name, a, last_asst_chars)
        elif role == "tool" and m.get("tool_call_id") in pending:
            name, a, chars = pending.pop(m["tool_call_id"])
            tok = min(65535, max(0, chars // 4))
            if name == "str_replace_editor":
                sub = a.get("command", "") or ""
                path = a.get("path", "") or a.get("file_text", "") or ""
                if sub == "view":
                    key = "view:" + normalize_editor_view(str(path) or json.dumps(a, sort_keys=True))
                    steps.append(
                        {
                            "key": key,
                            "ro": True,
                            "write": False,
                            "probe": False,
                            "tok": tok,
                        }
                    )
                else:
                    # create / str_replace / insert / undo — write
                    key = f"edit:{sub}:{collapse_ws(str(path))}"
                    steps.append(
                        {
                            "key": key,
                            "ro": False,
                            "write": True,
                            "probe": False,
                            "tok": tok,
                        }
                    )
            elif name == "execute_bash":
                cmd = a.get("command", "") or ""
                if str(a.get("is_input", "")).lower() == "true":
                    steps.append(
                        {"key": "stdin:" + collapse_ws(cmd), "ro": False, "write": True, "probe": False, "tok": tok}
                    )
                    continue
                k, _ = classify_shell(cmd)
                probe = is_env_probe("shell", cmd)
                steps.append(
                    {
                        "key": "sh:" + collapse_ws(cmd),
                        "ro": k == "ro",
                        "write": k == "mut",
                        "probe": probe,
                        "tok": tok,
                    }
                )
            # else meta skip
    return steps


ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
SWE_R = re.compile(r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file)\b")
SWE_W = re.compile(r"^\s*(edit|create|insert|append)\b")


def swe_steps(traj):
    steps = []
    last = None
    last_ai_chars = 0
    for m in traj:
        role = m.get("role")
        text = msg_text(m)
        if role == "ai":
            last_ai_chars = len(text)
            acts = ACT.findall(text)
            last = acts[-1].strip() if acts else None
        elif last is not None and role in ("user", "tool", "human"):
            cmd = last
            last = None
            tok = min(65535, max(0, last_ai_chars // 4))
            if re.match(r"^\s*submit\b", cmd):
                continue
            if SWE_R.match(cmd):
                # strip command name + line ranges for open/goto etc.
                body = SWE_R.sub("", cmd, count=1).strip()
                key = "view:" + normalize_editor_view(body if body else cmd)
                steps.append({"key": key, "ro": True, "write": False, "probe": False, "tok": tok})
            elif SWE_W.match(cmd):
                key = "edit:" + collapse_ws(cmd.split("\n", 1)[0][:200])
                steps.append({"key": key, "ro": False, "write": True, "probe": False, "tok": tok})
            else:
                k, _ = classify_shell(cmd)
                probe = is_env_probe("shell", cmd)
                steps.append(
                    {
                        "key": "sh:" + collapse_ws(cmd),
                        "ro": k == "ro",
                        "write": k == "mut",
                        "probe": probe,
                        "tok": tok,
                    }
                )
    return steps


def annotate_explore(steps):
    """Mark explore phase (strictly before first write) and coverage eligibility."""
    first_w = next((i for i, s in enumerate(steps) if s["write"]), len(steps))
    fixed = []
    for i, s in enumerate(steps):
        is_explore = i < first_w
        elig_a = is_explore and s["ro"]
        elig_b = bool(s["probe"])
        fixed.append({**s, "explore": is_explore, "elig": elig_a or elig_b})
    return fixed


class Agg:
    def __init__(self):
        self.n_runs = 0
        self.m1_num = 0
        self.m1_den = 0
        self.m2_num = 0
        self.m2_den = 0
        self.m3_num = 0
        self.m3_den = 0
        self.m4_num = 0
        self.m4_den = 0
        self.m1_tok_num = 0
        self.m1_tok_den = 0
        self.run_m1 = []
        self.run_m2 = []
        self.run_m3 = []
        self.run_m4 = []

    def add_run(self, m1n, m1d, m2n, m2d, m3n, m3d, m4n, m4d, t1n, t1d):
        self.n_runs += 1
        self.m1_num += m1n
        self.m1_den += m1d
        self.m2_num += m2n
        self.m2_den += m2d
        self.m3_num += m3n
        self.m3_den += m3d
        self.m4_num += m4n
        self.m4_den += m4d
        self.m1_tok_num += t1n
        self.m1_tok_den += t1d
        if m1d:
            self.run_m1.append(m1n / m1d)
        if m2d:
            self.run_m2.append(m2n / m2d)
        if m3d:
            self.run_m3.append(m3n / m3d)
        if m4d:
            self.run_m4.append(m4n / m4d)

    def summary(self):
        def mean(xs):
            return sum(xs) / len(xs) if xs else 0.0

        def ratio(n, d):
            return n / d if d else 0.0

        return {
            "n_runs": self.n_runs,
            "M1_run_weighted": mean(self.run_m1),
            "M1_step_weighted": ratio(self.m1_num, self.m1_den),
            "M2_run_weighted": mean(self.run_m2),
            "M2_step_weighted": ratio(self.m2_num, self.m2_den),
            "M3_run_weighted": mean(self.run_m3),
            "M3_step_weighted": ratio(self.m3_num, self.m3_den),
            "M4_run_weighted": mean(self.run_m4),
            "M4_step_weighted": ratio(self.m4_num, self.m4_den),
            "M1_token_weighted": ratio(self.m1_tok_num, self.m1_tok_den),
            "counts": {
                "m1": [self.m1_num, self.m1_den],
                "m2": [self.m2_num, self.m2_den],
                "m3": [self.m3_num, self.m3_den],
                "m4": [self.m4_num, self.m4_den],
                "m1_tok": [self.m1_tok_num, self.m1_tok_den],
            },
        }


def score_framework(runs_by_task, runs_by_repo):
    """runs_by_task: iid -> list of annotated step lists
    runs_by_repo: repo -> list of (iid, steps) in collection order (will reshuffle)
    """
    rng = random.Random(SEED)
    agg = Agg()

    # --- M1/M2/M3: same-task order ---
    task_items = list(runs_by_task.items())
    # also need M4: for each run, keys from earlier other-task runs in same repo
    # Build global per-repo order
    repo_runs = collections.defaultdict(list)  # repo -> [(iid, steps)]
    for iid, run_list in task_items:
        repo = repo_from_iid(iid)
        for steps in run_list:
            repo_runs[repo].append((iid, steps))

    # Precompute M4 pools: process each repo in seeded order
    # For each (repo, position), store set of keys from other-task earlier runs
    # We'll score M4 while walking same-task, looking up from a structure:
    # For each repo, shuffle runs, build cumulative keys_by_other.
    m4_covered_flags = {}  # id(steps) -> list[bool] per step  (use index key)
    m4_key = {}  # (repo, iid, run_idx_in_task) awkward — use object id

    for repo, pairs in repo_runs.items():
        order = list(range(len(pairs)))
        rng.shuffle(order)
        # cumulative keys from each task separately for "other task"
        keys_seen_by_task = collections.defaultdict(set)
        keys_all_prior_other = set()
        # Actually: when processing run of task T, pool = union of keys from all earlier runs with iid != T
        # Maintain: for each completed run, add its keys to that task's set; pool for T = union of all tasks != T
        task_key_sets = collections.defaultdict(set)
        for oi in order:
            iid, steps = pairs[oi]
            # pool = all keys from other tasks collected so far
            pool = set()
            for t, ks in task_key_sets.items():
                if t != iid:
                    pool |= ks
            flags = []
            for s in steps:
                covered = s["elig"] and s["key"] in pool
                flags.append(covered)
            m4_key[id(steps)] = flags
            # add this run's keys to task set
            for s in steps:
                task_key_sets[iid].add(s["key"])

    for iid, run_list in task_items:
        idxs = list(range(len(run_list)))
        rng.shuffle(idxs)
        seen_keys = set()
        for j, ri in enumerate(idxs):
            steps = run_list[ri]
            n = len(steps)
            if n == 0:
                continue
            m1n = m2n = m3n = m4n = 0
            m3d = 0
            t1n = t1d = 0
            m4_flags = m4_key.get(id(steps), [False] * n)
            for si, s in enumerate(steps):
                t1d += s["tok"]
                if s["explore"]:
                    m2n += 1
                    m3d += 1
                covered = s["elig"] and s["key"] in seen_keys
                if covered:
                    m1n += 1
                    t1n += s["tok"]
                    if s["explore"]:
                        m3n += 1
                if m4_flags[si]:
                    m4n += 1
            # after scoring, add keys from this run to pool
            for s in steps:
                seen_keys.add(s["key"])
            agg.add_run(m1n, n, m2n, n, m3n, m3d if m3d else 0, m4n, n, t1n, t1d)
    return agg.summary()


def ingest_oh(max_runs):
    """Return runs_by_task: iid -> [steps,...]"""
    log("download openhands trajectories.parquet")
    p = hf_hub_download(
        "nebius/SWE-rebench-openhands-trajectories", "trajectories.parquet", repo_type="dataset"
    )
    pf = pq.ParquetFile(p)
    log("oh schema", pf.schema_arrow.names)
    cols = [c for c in ("instance_id", "trajectory") if c in pf.schema_arrow.names]
    by_task = collections.defaultdict(list)
    kept = 0
    for b in pf.iter_batches(batch_size=32, columns=cols):
        d = b.to_pydict()
        for i in range(len(d["instance_id"])):
            if kept >= max_runs:
                break
            iid = str(d["instance_id"][i])
            if len(by_task[iid]) >= MAX_RUNS_PER_TASK:
                continue
            steps = annotate_explore(oh_steps(d["trajectory"][i]))
            if not steps:
                continue
            by_task[iid].append(steps)
            kept += 1
            if kept % 500 == 0:
                log("oh runs", kept, "tasks", len(by_task))
        if kept >= max_runs:
            break
    # drop singleton tasks (no sibling → M1 always 0; still useful for M4 / M2)
    # Keep all; first run in order contributes 0 covered by definition.
    log("oh done", kept, "tasks", len(by_task))
    return by_task, kept


def ingest_swe(max_runs):
    by_task = collections.defaultdict(list)
    kept = 0
    for si in range(12):
        if kept >= max_runs:
            break
        spath = hf_hub_download(
            "nebius/SWE-agent-trajectories",
            f"data/train-{si:05d}-of-00012.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(spath)
        names = pf.schema_arrow.names
        idc = "instance_id" if "instance_id" in names else names[0]
        log("swe shard", si, "cols", names[:8])
        for b in pf.iter_batches(batch_size=32, columns=[idc, "trajectory"]):
            d = b.to_pydict()
            for j in range(len(d[idc])):
                if kept >= max_runs:
                    break
                iid = str(d[idc][j])
                if len(by_task[iid]) >= MAX_RUNS_PER_TASK:
                    continue
                steps = annotate_explore(swe_steps(d["trajectory"][j]))
                if not steps:
                    continue
                by_task[iid].append(steps)
                kept += 1
                if kept % 500 == 0:
                    log("swe runs", kept, "tasks", len(by_task))
            if kept >= max_runs:
                break
        log("swe shard done", si, "kept", kept)
    log("swe done", kept, "tasks", len(by_task))
    return by_task, kept


def multi_run_stats(by_task):
    counts = [len(v) for v in by_task.values()]
    if not counts:
        return {}
    counts.sort()
    return {
        "tasks": len(counts),
        "runs": sum(counts),
        "median_runs_per_task": counts[len(counts) // 2],
        "mean_runs_per_task": sum(counts) / len(counts),
        "tasks_with_ge2_runs": sum(1 for c in counts if c >= 2),
        "frac_runs_in_ge2_tasks": sum(c for c in counts if c >= 2) / sum(counts),
    }


def main():
    log("X1 start", {"MAX_RUNS_OH": MAX_RUNS_OH, "MAX_RUNS_SWE": MAX_RUNS_SWE, "SEED": SEED})
    oh_by, oh_n = ingest_oh(MAX_RUNS_OH)
    log("scoring oh")
    oh_sum = score_framework(oh_by, None)
    oh_sum["ingest"] = multi_run_stats(oh_by)
    # free OH RAM before SWE
    del oh_by

    swe_by, swe_n = ingest_swe(MAX_RUNS_SWE)
    log("scoring swe")
    swe_sum = score_framework(swe_by, None)
    swe_sum["ingest"] = multi_run_stats(swe_by)
    del swe_by

    def gate(s):
        m1 = s.get("M1_step_weighted", 0)
        m3 = s.get("M3_step_weighted", 0)
        return m1 >= 0.30 and m3 >= 0.50

    oh_go = gate(oh_sum)
    swe_go = gate(swe_sum)
    verdict = "GO" if (oh_go or swe_go) else "NO-GO"

    summary = {
        "experiment": "X1 cross-agent work reuse",
        "seed": SEED,
        "max_runs": {"oh": MAX_RUNS_OH, "swe": MAX_RUNS_SWE},
        "openhands": oh_sum,
        "swe_agent": swe_sum,
        "gate": {
            "rule": "step-weighted M1 >= 30% in >=1 framework AND M3 >= 50%",
            "openhands_pass": oh_go,
            "swe_agent_pass": swe_go,
            "verdict": verdict,
        },
        "caveat": (
            "Covered steps are an UPPER bound on removable LLM calls; "
            "an agent given shared knowledge might still re-check it."
        ),
    }
    outp = OUT / "summary.json"
    outp.write_text(json.dumps(summary, indent=2))
    log("wrote", outp)
    log("VERDICT", verdict, "oh_M1", oh_sum["M1_step_weighted"], "oh_M3", oh_sum["M3_step_weighted"],
        "swe_M1", swe_sum["M1_step_weighted"], "swe_M3", swe_sum["M3_step_weighted"])

    import shutil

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
