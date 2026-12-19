"""emit compact per-run light/heavy sequences for IC3 sim.

Streams nebius OpenHands + SWE-agent trajectories; does not download full
corpora to the laptop. Output: /kaggle/working/ic3_traces.jsonl (+ summary).
Classifier mirrors agentvm-research/q1/q1.py (light = file_r/file_w/sh_ro).
"""
import collections, json, os, random, re, time
from pathlib import Path

# Keep HF cache off /kaggle/working so kernels output stays tiny.
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
T0 = time.time()
OUT = Path("/kaggle/working")
MAX_RUNS_OH = int(os.environ.get("MAX_RUNS_OH", "4000"))
MAX_RUNS_SWE = int(os.environ.get("MAX_RUNS_SWE", "4000"))
SEED = int(os.environ.get("SEED", "0"))

def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# --- deps ---
import subprocess as sp
sp.run("pip install -q pyarrow huggingface_hub", shell=True, check=False)
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# --- classifier (q1.py) ---
Q = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n.*?\n\1\b", re.S)
SAFE_REDIR = re.compile(r"\d?>&\d|&?\d?>>?\s*/dev/null")
RO = set("""ls cat head tail grep egrep fgrep rg find wc pwd echo printf tree which file stat du df sort uniq cut awk sed
nl less more diff cmp basename dirname realpath readlink true false history date id whoami uname type test [ env printenv
hostname tr column xxd od hexdump md5sum sha256sum sha1sum jq yq locate whereis apropos man help ps top free uptime nproc
lsof netstat ss sleep clear set""".split())
GIT_RO = set("status log diff show branch grep ls-files blame rev-parse describe shortlog remote config tag reflog ls-tree cat-file stash-list".split())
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

def shell_category(cmd):
    c = cmd
    if re.search(r"\b(pytest|py\.test|nosetests|tox|unittest|manage\.py\s+test|nox)\b", c):
        return "test"
    if re.search(r"\b(pip3?|conda|apt(-get)?|npm|yarn|poetry|uv)\s+(install|add|update|upgrade)\b", c):
        return "install"
    if re.search(r"\bpython3?\b", c):
        return "python"
    if re.search(r"\bgit\b", c):
        return "git"
    if re.search(r"\b(sed\s+-i|mv|rm|cp|mkdir|touch|chmod|ln|tee|patch)\b|>", c):
        return "fs"
    return "other"

def msg_text(m):
    t = m.get("content")
    if isinstance(t, list):
        return " ".join(x.get("text", "") for x in t if isinstance(x, dict))
    if t is None:
        t = m.get("text") or ""
    return t if isinstance(t, str) else str(t)

def has_timing_fields(messages, n=20):
    keys = set()
    for m in messages[:n]:
        if isinstance(m, dict):
            keys.update(m.keys())
    timing = sorted(k for k in keys if any(x in k.lower() for x in ("time", "token", "usage", "latency", "created")))
    return timing

def oh_seq(traj):
    """-> (calls, think_chars_before_each_call, timing_keys)"""
    pending = {}
    calls = []
    thinks = []
    last_asst_chars = 0
    timing = has_timing_fields(traj)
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
            if name == "str_replace_editor":
                sub = a.get("command", "")
                kind = "L" if sub == "view" else "L"  # view + edit are light
                calls.append(kind)
                thinks.append(chars)
            elif name == "execute_bash":
                cmd = a.get("command", "") or ""
                if str(a.get("is_input", "")).lower() == "true":
                    calls.append("H")
                    thinks.append(chars)
                    continue
                k, _ = classify_shell(cmd)
                if k == "ro":
                    calls.append("L")
                else:
                    calls.append("H")
                thinks.append(chars)
            # else meta: skip
    return "".join(calls), thinks, timing

ACT = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
SWE_R = re.compile(r"^\s*(open|goto|scroll_up|scroll_down|search_file|search_dir|find_file)\b")
SWE_W = re.compile(r"^\s*(edit|create|insert|append)\b")

def swe_seq(traj):
    calls = []
    thinks = []
    last = None
    last_ai_chars = 0
    timing = has_timing_fields(traj)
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
            if re.match(r"^\s*submit\b", cmd):
                continue
            if SWE_R.match(cmd) or SWE_W.match(cmd):
                calls.append("L")
            else:
                k, _ = classify_shell(cmd)
                calls.append("L" if k == "ro" else "H")
            thinks.append(last_ai_chars)
    return "".join(calls), thinks, timing

def emit(fw, iid, seq, thinks, timing_keys, fout, stats):
    if not seq:
        return
    # compact thinks: store as uint16 chars//4 tokens estimate, cap
    tok = [min(65535, max(0, c // 4)) for c in thinks]
    row = {
        "fw": fw,
        "iid": iid,
        "seq": seq,  # L/H string
        "tok": tok,  # estimated tokens of assistant msg before each call
        "n": len(seq),
        "nL": seq.count("L"),
        "nH": seq.count("H"),
    }
    fout.write(json.dumps(row, separators=(",", ":")) + "\n")
    stats["runs"] += 1
    stats["calls"] += len(seq)
    stats["L"] += row["nL"]
    stats["H"] += row["nH"]
    if timing_keys:
        stats["timing_keys"].update(timing_keys)

# --- OpenHands ---
stats = {
    "oh": collections.Counter(),
    "swe": collections.Counter(),
    "timing_keys": collections.Counter(),
}
rng = random.Random(SEED)
log("download openhands trajectories.parquet (stream batches)")
p = hf_hub_download("nebius/SWE-rebench-openhands-trajectories", "trajectories.parquet", repo_type="dataset")
pf = pq.ParquetFile(p)
log("oh schema", pf.schema_arrow.names)
cols = [c for c in ("instance_id", "trajectory") if c in pf.schema_arrow.names]
oh_path = OUT / "ic3_traces.jsonl"
# reservoir sample run indices if many — stream and keep first MAX after shuffle by iid hash
kept_oh = 0
with oh_path.open("w") as fout:
    for b in pf.iter_batches(batch_size=64, columns=cols):
        d = b.to_pydict()
        for i in range(len(d["instance_id"])):
            if kept_oh >= MAX_RUNS_OH:
                break
            iid = d["instance_id"][i]
            # deterministic subsample ~ keep if hash bucket
            if (hash(iid) & 0xFFFF) % 17 != 0 and MAX_RUNS_OH < 20000:
                # denser sample: keep ~1/17 unless we need fill — actually keep all until cap
                pass
            seq, thinks, timing = oh_seq(d["trajectory"][i])
            emit("oh", iid, seq, thinks, timing, fout, stats["oh"])
            kept_oh += 1
            if kept_oh % 500 == 0:
                log("oh", kept_oh, "L", stats["oh"]["L"], "H", stats["oh"]["H"])
        if kept_oh >= MAX_RUNS_OH:
            break
    log("oh done", kept_oh)

    # SWE-agent shards
    kept_swe = 0
    for si in range(12):
        if kept_swe >= MAX_RUNS_SWE:
            break
        spath = hf_hub_download(
            "nebius/SWE-agent-trajectories",
            f"data/train-{si:05d}-of-00012.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(spath)
        names = pf.schema_arrow.names
        idc = "instance_id" if "instance_id" in names else names[0]
        for b in pf.iter_batches(batch_size=64, columns=[idc, "trajectory"]):
            d = b.to_pydict()
            for j in range(len(d[idc])):
                if kept_swe >= MAX_RUNS_SWE:
                    break
                seq, thinks, timing = swe_seq(d["trajectory"][j])
                emit("swe", str(d[idc][j]), seq, thinks, timing, fout, stats["swe"])
                kept_swe += 1
                if kept_swe % 500 == 0:
                    log("swe", kept_swe, "L", stats["swe"]["L"], "H", stats["swe"]["H"])
            if kept_swe >= MAX_RUNS_SWE:
                break
        log("swe shard", si, "kept", kept_swe)

summary = {
    "oh": dict(stats["oh"]),
    "swe": dict(stats["swe"]),
    "timing_key_counts": dict(stats["timing_keys"]),
    "note": "tok = floor(assistant_chars/4); no message timestamps found unless timing_key_counts nonempty",
    "max_runs": {"oh": MAX_RUNS_OH, "swe": MAX_RUNS_SWE},
}
(OUT / "ic3_traces_summary.json").write_text(json.dumps(summary, indent=2))
log("wrote", oh_path, "summary", summary)

# Scrub working dir + HF cache so `kaggle kernels output` stays small.
import shutil
shutil.rmtree("/tmp/hf", ignore_errors=True)
keep = {"ic3_traces.jsonl", "ic3_traces_summary.json"}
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
log("scrubbed working; keep", sorted(keep))
