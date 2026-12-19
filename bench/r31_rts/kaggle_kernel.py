"""R3-1 + R3-3 falsification: DepReward / TipRTS + F2P-AND early-exit on SWE-rebench.

Kaggle CPU. Pip-installable tasks (e3.setup_task filter). Real agent patches
from nebius/SWE-rebench-openhands-trajectories.model_patch.

Pre-stated kill: any binary-reward mismatch, OR mean eval-time savings <30% after
amortized tracing (trace cost / 8 rollouts).
"""
from __future__ import annotations

import ast
import collections
import json
import os
import random
import re
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/kaggle/working/hf")
os.environ.setdefault("UV_CACHE_DIR", "/kaggle/working/uvcache")
os.environ.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

T0 = time.time()
BUDGET = float(os.environ.get("BUDGET_H", "8.5")) * 3600
MIN_TASKS = int(os.environ.get("MIN_TASKS", "30"))
MAX_PATCHES = int(os.environ.get("MAX_PATCHES", "4"))
MAX_P2P = int(os.environ.get("MAX_P2P", "40"))  # cap P2P list size for wall budget
TEST_TO = float(os.environ.get("TEST_TO", "60"))
INSTALL_TO = int(os.environ.get("INSTALL_TO", "900"))
CLONE_TO = int(os.environ.get("CLONE_TO", "600"))
AMORT_N = int(os.environ.get("AMORT_N", "8"))  # rollouts for amortizing trace
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
WS = Path("/kaggle/working/repo")
VENV = Path("/kaggle/working/venv")
GOLDEN = Path("/kaggle/working/golden")


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def left():
    return BUDGET - (time.time() - T0)


def run(cmd, env=None, timeout=None, cwd=None, capture=True):
    e = dict(os.environ)
    if env:
        e.update({k: v for k, v in env.items() if v is not None})
    return sp.run(
        cmd,
        shell=True,
        env=e,
        timeout=timeout,
        cwd=cwd,
        capture_output=capture,
        text=True,
    )


# --- deps ---
run("pip install -q uv pyarrow huggingface_hub", timeout=300, capture=False)
run("apt-get install -y -q strace >/dev/null 2>&1 || true", timeout=180, capture=False)
log("uv", run("uv --version").stdout.strip())
log("strace", run("strace -V 2>&1 | head -1").stdout.strip() or run("strace -V 2>&1 | head -1").stderr.strip())

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# --- load SWE-rebench meta ---
cols = [
    "instance_id",
    "repo",
    "base_commit",
    "install_config",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "test_patch",
]
meta = {}
for f in ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"]:
    p = hf_hub_download("nebius/SWE-rebench", f, repo_type="dataset")
    for r in pq.read_table(p, columns=cols).to_pylist():
        meta[r["instance_id"]] = r
log("loaded tasks", len(meta))


def ic_of(m):
    try:
        ic = (
            ast.literal_eval(m["install_config"])
            if isinstance(m["install_config"], str)
            else m["install_config"]
        )
    except Exception:
        return None
    inst = (ic or {}).get("install") or ""
    if (ic or {}).get("env_yml_path") or "conda" in inst or not inst.startswith("pip install"):
        return None
    return ic


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return list(x)
    if isinstance(x, str):
        try:
            v = ast.literal_eval(x)
            return list(v) if isinstance(v, list) else [x]
        except Exception:
            return [x] if x.strip() else []
    return list(x)


# --- load model_patch only (avoid full trajectory bytes) ---
log("downloading trajectories parquet (model_patch columns)…")
TP = hf_hub_download(
    "nebius/SWE-rebench-openhands-trajectories",
    "trajectories.parquet",
    repo_type="dataset",
)
patches_by = collections.defaultdict(list)  # iid -> list of unique model_patch
seen_hash = collections.defaultdict(set)
n_rows = 0
for b in pq.ParquetFile(TP).iter_batches(
    batch_size=2000, columns=["instance_id", "model_patch", "resolved"]
):
    for r in b.to_pylist():
        n_rows += 1
        iid = r["instance_id"]
        if iid not in meta:
            continue
        mp = (r.get("model_patch") or "").strip()
        if not mp or mp in ("", "None"):
            continue
        h = hash(mp)
        if h in seen_hash[iid]:
            continue
        if len(patches_by[iid]) >= MAX_PATCHES:
            continue
        seen_hash[iid].add(h)
        patches_by[iid].append({"patch": mp, "resolved": int(r.get("resolved") or 0)})
log("traj rows scanned", n_rows, "| tasks with ≥1 patch", sum(1 for v in patches_by.values() if v))


def eligible(iid):
    m = meta[iid]
    if ic_of(m) is None:
        return False
    f2p, p2p = as_list(m["FAIL_TO_PASS"]), as_list(m["PASS_TO_PASS"])
    if not f2p or not p2p:
        return False
    if len(p2p) > MAX_P2P:
        return False
    if not patches_by.get(iid):
        return False
    return True


cands = [iid for iid in patches_by if eligible(iid)]
random.Random(31).shuffle(cands)
# diversify repos
picked, repo_n = [], collections.Counter()
for iid in cands:
    repo = meta[iid]["repo"]
    if repo_n[repo] >= 4:
        continue
    picked.append(iid)
    repo_n[repo] += 1
    if len(picked) >= max(MIN_TASKS, 36):
        break
if len(picked) < MIN_TASKS:
    for iid in cands:
        if iid not in picked:
            picked.append(iid)
        if len(picked) >= MIN_TASKS:
            break
log("plan tasks", len(picked), "repos", len(repo_n))


DIFF_FILE = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)
NEW_FILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(.+)$", re.M)
DEL_FILE = re.compile(r"^--- a/(.+)\n\+\+\+ /dev/null$", re.M)
OPEN_RE = re.compile(r'(?:openat|open)\([^\"]*\"((?:\\.|[^\"\\])*)\"')


def parse_patch(patch: str):
    """Return (touched_files, new_files, deleted_files) as repo-relative paths."""
    touched = set()
    for a, b in DIFF_FILE.findall(patch):
        if a != "/dev/null":
            touched.add(a)
        if b != "/dev/null":
            touched.add(b)
    new_files = set(NEW_FILE.findall(patch))
    deleted = set(DEL_FILE.findall(patch))
    touched |= new_files | deleted
    return touched, new_files, deleted


def could_affect_collection(new_files: set[str]) -> bool:
    """Conservative: any new .py / conftest / data-ish file may change imports/collection."""
    for f in new_files:
        fl = f.lower()
        if fl.endswith((".py", ".pyi", ".so", ".pth")):
            return True
        if "conftest" in fl or fl.endswith((".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".txt", ".csv", ".dat")):
            return True
    return bool(new_files)  # any new file → fail-closed (no P2P skip)


def venv_env():
    return {
        "PATH": f"{VENV}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "VIRTUAL_ENV": str(VENV),
        "HOME": "/kaggle/working/home",
        "LANG": "C.UTF-8",
        "TERM": "xterm",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def setup_task(iid) -> bool:
    m = meta[iid]
    ic = ic_of(m)
    for d in (WS, VENV, GOLDEN, Path("/kaggle/working/home")):
        shutil.rmtree(d, ignore_errors=True)
    Path("/kaggle/working/home").mkdir(parents=True, exist_ok=True)
    repo = m["repo"]
    commit = m["base_commit"]
    try:
        r = run(f"git clone -q https://github.com/{repo}.git {WS}", timeout=CLONE_TO)
        if r.returncode != 0:
            log("clone fail", iid, (r.stderr or "")[:200])
            return False
        r = run(f"cd {WS} && git checkout -q {commit}", timeout=CLONE_TO)
        if r.returncode != 0:
            log("checkout fail", iid, commit[:12], (r.stderr or "")[:200])
            return False
    except sp.TimeoutExpired:
        log("clone timeout", iid)
        return False

    # apply test_patch so F2P tests exist (SWE-bench convention)
    tp = m.get("test_patch") or ""
    if tp:
        p = Path("/kaggle/working/test.patch")
        p.write_text(tp if isinstance(tp, str) else str(tp))
        r = run(f"cd {WS} && git apply --whitespace=nowarn {p} || patch -p1 < {p}", timeout=120)
        if r.returncode != 0:
            log("test_patch apply warn", iid, (r.stderr or "")[:160])

    run(f"uv venv -q -p 3.11 {VENV} || uv venv -q {VENV}", timeout=120)
    env = venv_env()
    pk = " ".join(ic.get("pip_packages") or [])
    inst = (ic.get("install") or "").replace("pip install", "uv pip install", 1)
    try:
        cmd = f"cd {WS} && "
        if pk:
            cmd += f"uv pip install -q {pk} ; "
        cmd += f"{inst} -q ; uv pip install -q pytest coverage"
        run(cmd, env=dict(os.environ, **env), timeout=INSTALL_TO)
    except sp.TimeoutExpired:
        log("install timeout", iid)
        return False
    run(f"cd {WS} && git config user.email a@b && git config user.name a && git add -A && git commit -qm base_with_tests || true")
    GOLDEN.mkdir(parents=True, exist_ok=True)
    run(f"cp -a {WS}/. {GOLDEN}/")
    run(f"cp -a {VENV}/. {GOLDEN}_venv/ 2>/dev/null || (mkdir -p {GOLDEN}_venv && cp -a {VENV}/. {GOLDEN}_venv/)")
    return True


def restore_base():
    run(f"rsync -a --delete {GOLDEN}/ {WS}/")
    # keep venv


def apply_model_patch(patch: str) -> bool:
    restore_base()
    p = Path("/kaggle/working/model.patch")
    p.write_text(patch)
    r = run(f"cd {WS} && git apply --whitespace=nowarn {p}", timeout=60)
    if r.returncode != 0:
        r = run(f"cd {WS} && patch -p1 < {p}", timeout=60)
    return r.returncode == 0


STRACE_OUT = Path("/kaggle/working/strace.log")
IGNORE_PREFIX = ("/proc", "/sys", "/dev", "/run", "/var", "/usr", "/lib", "/lib64", "/bin", "/sbin", "/opt", "/tmp", "/kaggle/working/venv", "/kaggle/working/hf", "/kaggle/working/uvcache", "/kaggle/working/home", "/root")


def normalize_read(path: str) -> str | None:
    if not path:
        return None
    try:
        path = path.encode("utf-8").decode("unicode_escape")
    except Exception:
        pass
    if not path.startswith("/"):
        path = str((WS / path).resolve())
    try:
        rp = str(Path(path).resolve())
    except Exception:
        rp = path
    if any(rp.startswith(p) for p in IGNORE_PREFIX):
        return None
    ws = str(WS.resolve())
    if rp.startswith(ws + "/") or rp == ws:
        rel = rp[len(ws) + 1 :] if rp.startswith(ws + "/") else ""
        if not rel:
            return None
        if "__pycache__" in rel or rel.endswith(".pyc") or ".pytest_cache" in rel:
            return None
        return rel
    return None


TRACE_HELPER = Path("/kaggle/working/trace_one.py")


def ensure_trace_helper():
    """Coverage + open-hook file-level read sets (faster than full strace; fail-closed if empty)."""
    if TRACE_HELPER.exists():
        return
    TRACE_HELPER.write_text(
        r'''
import builtins, json, os, sys, time
from pathlib import Path
ws = Path(os.environ["RTS_WS"]).resolve()
nodeid = os.environ["RTS_NODEID"]
out_path = Path(os.environ["RTS_OUT"])
reads = set()
_real_open = builtins.open

def _rec(p):
    try:
        rp = Path(p).resolve()
    except Exception:
        return
    try:
        rel = rp.relative_to(ws)
    except Exception:
        return
    s = str(rel)
    if "__pycache__" in s or s.endswith(".pyc") or ".pytest_cache" in s:
        return
    reads.add(s)

def open_hook(file, *a, **k):
    if isinstance(file, (str, bytes, os.PathLike)):
        _rec(file)
    return _real_open(file, *a, **k)

builtins.open = open_hook
import coverage
cov = coverage.Coverage(data_file=None, source=[str(ws)], branch=False)
cov.start()
t0 = time.time()
import pytest
rc = pytest.main(["-q", "--tb=no", "-p", "no:cacheprovider", nodeid])
secs = time.time() - t0
cov.stop()
try:
    for f in cov.get_data().measured_files():
        _rec(f)
except Exception:
    pass
outcome = "pass" if rc == 0 else ("missing" if rc == 5 else "fail")
out_path.write_text(json.dumps({"outcome": outcome, "secs": secs, "reads": sorted(reads), "rc": rc}))
sys.exit(0)
'''
    )


def run_one_test(nodeid: str, trace: bool = False) -> dict:
    """Run a single pytest node; optionally record file-level read set."""
    env = venv_env()
    py = f"{VENV}/bin/python"
    nid = nodeid.replace("'", "'\\''")
    t0 = time.time()
    reads: set[str] = set()
    try:
        if trace:
            ensure_trace_helper()
            outp = Path("/kaggle/working/trace_result.json")
            outp.unlink(missing_ok=True)
            e = dict(os.environ, **env)
            e["RTS_WS"] = str(WS)
            e["RTS_NODEID"] = nodeid
            e["RTS_OUT"] = str(outp)
            r = run(
                f"cd {WS} && {py} {TRACE_HELPER}",
                env=e,
                timeout=TEST_TO + 30,
            )
            secs = time.time() - t0
            if outp.exists():
                data = json.loads(outp.read_text())
                return {
                    "nodeid": nodeid,
                    "outcome": data.get("outcome", "fail"),
                    "secs": float(data.get("secs") or secs),
                    "reads": list(data.get("reads") or []),
                    "rc_out": "",
                }
            # fallback strace if helper failed
            STRACE_OUT.unlink(missing_ok=True)
            base_cmd = f"cd {WS} && {py} -m pytest -q --tb=no -p no:cacheprovider '{nid}'"
            r = run(
                f"strace -f -e trace=openat,open -o {STRACE_OUT} {base_cmd}",
                env=dict(os.environ, **env),
                timeout=TEST_TO + 30,
            )
            secs = time.time() - t0
            outcome = "pass" if r.returncode == 0 else ("missing" if r.returncode == 5 else "fail")
            if STRACE_OUT.exists():
                text = STRACE_OUT.read_text(errors="replace")
                for m in OPEN_RE.finditer(text):
                    rel = normalize_read(m.group(1))
                    if rel:
                        reads.add(rel)
            return {"nodeid": nodeid, "outcome": outcome, "secs": secs, "reads": sorted(reads), "rc_out": ""}
        else:
            base_cmd = f"cd {WS} && {py} -m pytest -q --tb=no -p no:cacheprovider '{nid}'"
            r = run(base_cmd, env=dict(os.environ, **env), timeout=TEST_TO + 5)
            secs = time.time() - t0
            outcome = "pass" if r.returncode == 0 else ("missing" if r.returncode == 5 else "fail")
            return {"nodeid": nodeid, "outcome": outcome, "secs": secs, "reads": [], "rc_out": (r.stdout or "")[-200:]}
    except sp.TimeoutExpired:
        return {"nodeid": nodeid, "outcome": "timeout", "secs": time.time() - t0, "reads": sorted(reads), "rc_out": "TIMEOUT"}


def run_all_tests_batch(nodeids: list[str]) -> tuple[dict, dict, float]:
    """Ground-truth: one pytest invocation; return outcomes, per-test secs, wall."""
    env = venv_env()
    py = f"{VENV}/bin/python"
    junit = Path("/kaggle/working/gt_junit.xml")
    junit.unlink(missing_ok=True)
    args = " ".join("'" + n.replace("'", "'\\''") + "'" for n in nodeids)
    t0 = time.time()
    try:
        run(
            f"cd {WS} && {py} -m pytest -q --tb=no -p no:cacheprovider --junitxml={junit} {args}",
            env=dict(os.environ, **env),
            timeout=max(120.0, TEST_TO * max(1, len(nodeids))),
        )
    except sp.TimeoutExpired:
        pass
    wall = time.time() - t0
    outcomes = {n: "missing" for n in nodeids}
    secs = {n: 0.0 for n in nodeids}
    if junit.exists():
        import xml.etree.ElementTree as ET

        try:
            root = ET.parse(junit).getroot()
            for case in root.iter("testcase"):
                classname = case.get("classname") or ""
                name = case.get("name") or ""
                # pytest junit: classname ~ tests.test_utils, name ~ test_foo
                # nodeid ~ tests/test_utils.py::test_foo
                mod_as_path = classname.replace(".", "/")
                node = None
                exact = [
                    n
                    for n in nodeids
                    if n.split("::")[-1] == name
                    and (mod_as_path in n.replace(".py", "") or mod_as_path.split("/")[-1] in n)
                ]
                if len(exact) == 1:
                    node = exact[0]
                else:
                    cands = [n for n in nodeids if n.split("::")[-1] == name]
                    if len(cands) == 1:
                        node = cands[0]
                    elif cands:
                        # prefer path overlap
                        scored = sorted(
                            cands,
                            key=lambda n: -sum(1 for p in mod_as_path.split("/") if p and p in n),
                        )
                        node = scored[0]
                if node is None:
                    continue
                tsec = float(case.get("time") or 0.0)
                secs[node] = tsec
                if case.find("failure") is not None or case.find("error") is not None:
                    outcomes[node] = "fail"
                elif case.find("skipped") is not None:
                    outcomes[node] = "fail"  # skip ≠ pass for reward AND
                else:
                    outcomes[node] = "pass"
        except Exception:
            pass
    # any still unmatched: run individually so GT is reliable
    for n in nodeids:
        if outcomes[n] == "missing":
            res = run_one_test(n, trace=False)
            outcomes[n] = res["outcome"]
            secs[n] = res["secs"]
            wall += res["secs"]
    return outcomes, secs, wall


def bootstrap_ci(xs, n_boot=2000, seed=0):
    if not xs:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(n_boot):
        s = [xs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"mean": sum(xs) / n, "lo": lo, "hi": hi, "n": n}


rows = []
summary = {
    "tasks_attempted": 0,
    "tasks_ok": 0,
    "patches": 0,
    "reward_mismatch": 0,
    "outcome_mismatch_tests": 0,
    "outcome_compared_tests": 0,
}


def process_task(iid: str):
    if left() < 600:
        return False
    m = meta[iid]
    f2p = as_list(m["FAIL_TO_PASS"])
    p2p = as_list(m["PASS_TO_PASS"])[:MAX_P2P]
    all_tests = list(dict.fromkeys(f2p + p2p))
    patches = patches_by[iid][:MAX_PATCHES]
    log("TASK", iid, "f2p", len(f2p), "p2p", len(p2p), "patches", len(patches))
    summary["tasks_attempted"] += 1
    if not setup_task(iid):
        return False

    # --- base: outcomes + read sets ---
    restore_base()
    t_trace0 = time.time()
    base = {}
    for nid in all_tests:
        if left() < 300:
            break
        base[nid] = run_one_test(nid, trace=True)
        log("  base", nid, base[nid]["outcome"], f"{base[nid]['secs']:.2f}s", "reads", len(base[nid]["reads"]))
    t_trace = time.time() - t_trace0
    if len(base) < len(all_tests):
        log("  incomplete base trace; skip task")
        return False

    # fail-closed: empty read set ⇒ never skip that test
    empty_reads = [k for k, v in base.items() if not v["reads"]]
    if empty_reads:
        log("  empty reads (fail-closed always-run):", len(empty_reads))

    task_ok = False
    for pi, pdata in enumerate(patches):
        if left() < 240:
            break
        patch = pdata["patch"]
        touched, new_files, deleted = parse_patch(patch)
        if not apply_model_patch(patch):
            log("  patch apply fail", pi)
            continue

        # (1) ground truth: all F2P+P2P in one pytest invocation
        gt_outcomes, gt_secs, t_gt = run_all_tests_batch(all_tests)
        gt_reward = int(
            all(gt_outcomes[n] == "pass" for n in f2p)
            and all(gt_outcomes[n] == "pass" for n in p2p)
        )

        # (2) RTS + F2P-first early exit
        # Re-apply already applied; restore not needed between gt and rts — but gt may have
        # polluted state. Re-apply cleanly.
        if not apply_model_patch(patch):
            continue

        block_new = could_affect_collection(new_files)
        rts_outcomes = {}
        rts_secs = {}
        skipped = []
        ran = []
        early = False
        t_rts0 = time.time()

        # F2P first
        for nid in f2p:
            res = run_one_test(nid, trace=False)
            rts_outcomes[nid] = res["outcome"]
            rts_secs[nid] = res["secs"]
            ran.append(nid)
            if res["outcome"] != "pass":
                early = True
                # remaining F2P/P2P unused; for reward we know R=0
                break

        if not early:
            for nid in p2p:
                reads = set(base[nid]["reads"])
                base_ok = base[nid]["outcome"] == "pass"
                # skip only if: non-empty reads, base pass, no new-file collection risk,
                # and read-set disjoint from touched/deleted files
                if (
                    reads
                    and base_ok
                    and not block_new
                    and reads.isdisjoint(touched)
                    and reads.isdisjoint(deleted)
                ):
                    rts_outcomes[nid] = base[nid]["outcome"]
                    rts_secs[nid] = 0.0
                    skipped.append(nid)
                else:
                    res = run_one_test(nid, trace=False)
                    rts_outcomes[nid] = res["outcome"]
                    rts_secs[nid] = res["secs"]
                    ran.append(nid)
                    if res["outcome"] != "pass":
                        early = True
                        break

        t_rts_wall = time.time() - t_rts0
        # Exact AND: early failure ⇒ R=0; else all F2P+P2P must be assigned and pass.
        if early:
            rts_reward = 0
        else:
            rts_reward = int(
                all(rts_outcomes.get(n) == "pass" for n in f2p)
                and all(rts_outcomes.get(n) == "pass" for n in p2p)
                and all(n in rts_outcomes for n in f2p + p2p)
            )
        # Amortized savings: compare gt wall vs rts wall + trace/AMORT_N
        amort_trace = t_trace / AMORT_N
        # Time saved vs full eval for this patch
        saved_frac = 1.0 - (t_rts_wall + amort_trace) / t_gt if t_gt > 0 else 0.0

        # Reward agreement
        reward_match = int(gt_reward == rts_reward)
        if not reward_match:
            summary["reward_mismatch"] += 1
            log("  REWARD MISMATCH", iid, pi, "gt", gt_reward, "rts", rts_reward)

        # Per-test outcome agreement on tests that RTS assigned
        for n, o in rts_outcomes.items():
            if n in gt_outcomes:
                summary["outcome_compared_tests"] += 1
                if o != gt_outcomes[n]:
                    summary["outcome_mismatch_tests"] += 1

        row = {
            "instance_id": iid,
            "repo": m["repo"],
            "patch_i": pi,
            "resolved_label": pdata["resolved"],
            "n_f2p": len(f2p),
            "n_p2p": len(p2p),
            "n_touched": len(touched),
            "n_new_files": len(new_files),
            "block_new": block_new,
            "t_trace": t_trace,
            "t_gt": t_gt,
            "t_rts_wall": t_rts_wall,
            "amort_trace": amort_trace,
            "saved_frac": saved_frac,
            "gt_reward": gt_reward,
            "rts_reward": rts_reward,
            "reward_match": reward_match,
            "n_skipped_p2p": len(skipped),
            "n_ran": len(ran),
            "early_exit": early,
            "skip_rate_p2p": (len(skipped) / len(p2p)) if p2p else 0.0,
            "gt_outcomes": gt_outcomes,
            "rts_outcomes": rts_outcomes,
            "skipped": skipped,
            "touched": sorted(touched)[:50],
        }
        rows.append(row)
        summary["patches"] += 1
        task_ok = True
        log(
            "  patch",
            pi,
            "gtR",
            gt_reward,
            "rtsR",
            rts_reward,
            f"save={saved_frac:.2%}",
            f"skipP2P={len(skipped)}/{len(p2p)}",
            "early" if early else "full",
        )

        # Kill switch: stop entire job on reward mismatch? continue to measure rate, but flag
        # Brief: ANY mismatch is a kill for the candidate — still collect remaining for report.

    if task_ok:
        summary["tasks_ok"] += 1
    return task_ok


for iid in picked:
    if left() < 600:
        log("budget stop")
        break
    if summary["tasks_ok"] >= MIN_TASKS and summary["patches"] >= MIN_TASKS:
        # keep going a bit for more patches if time
        if summary["patches"] >= MIN_TASKS * 2 or left() < 1200:
            if summary["tasks_ok"] >= MIN_TASKS:
                pass
    try:
        process_task(iid)
    except Exception as e:
        log("task exception", iid, type(e).__name__, e)
    # write incremental
    (OUT / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
    if summary["tasks_ok"] >= MIN_TASKS and left() < 900:
        break

# --- aggregates ---
saves = [r["saved_frac"] for r in rows]
skip_rates = [r["skip_rate_p2p"] for r in rows]
early_frac = sum(1 for r in rows if r["early_exit"]) / len(rows) if rows else 0.0
reward_agree = (
    sum(1 for r in rows if r["reward_match"]) / len(rows) if rows else None
)
ci = bootstrap_ci(saves, seed=31)
mean_save = ci["mean"]
kill_reward = summary["reward_mismatch"] > 0
kill_save = (mean_save is None) or (mean_save < 0.30)
verdict = "KILL" if (kill_reward or kill_save) else "SURVIVE"

aggregate = {
    "verdict": verdict,
    "kill_reward_mismatch": kill_reward,
    "kill_mean_save_lt_30pct": kill_save,
    "n_tasks_ok": summary["tasks_ok"],
    "n_tasks_attempted": summary["tasks_attempted"],
    "n_patches": summary["patches"],
    "reward_agreement": reward_agree,
    "reward_mismatches": summary["reward_mismatch"],
    "per_test_outcome_agreement": (
        1.0
        - (
            summary["outcome_mismatch_tests"] / summary["outcome_compared_tests"]
            if summary["outcome_compared_tests"]
            else 0.0
        )
    ),
    "outcome_compared_tests": summary["outcome_compared_tests"],
    "outcome_mismatch_tests": summary["outcome_mismatch_tests"],
    "mean_saved_frac": mean_save,
    "saved_frac_ci95": {"lo": ci["lo"], "hi": ci["hi"]},
    "mean_p2p_skip_rate": (sum(skip_rates) / len(skip_rates)) if skip_rates else None,
    "early_exit_frac": early_frac,
    "amort_n": AMORT_N,
    "per_task_mean_save": {
        iid: sum(r["saved_frac"] for r in rows if r["instance_id"] == iid)
        / max(1, sum(1 for r in rows if r["instance_id"] == iid))
        for iid in {r["instance_id"] for r in rows}
    },
    "wall_s": time.time() - T0,
}

(OUT / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
(OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
log("DONE", json.dumps(aggregate, indent=2))
print("VERDICT", verdict)
