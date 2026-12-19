"""R3-1 TipRTS on PASSING / near-passing patches (resolved + gold).

Kaggle CPU kernel id placeholder: KAGGLE_USER/jp-reward-rts2.

Fixes empty read-sets from r31 round-1 by combining:
  - structural deps (test file, conftest chain, pytest/pyproject/setup/tox configs)
  - sys.setprofile on co_filename
  - builtins.open + importlib file hooks
  - coverage measured files
  - sys.modules __file__ sweep with site-packages→repo remapping

Patches: resolved==1 model_patch from nebius/SWE-rebench-openhands-trajectories
plus gold `patch` from nebius/SWE-rebench. >=40 tasks, >=2 passing patches/task
where available.

Kill: any reward mismatch OR any false skip under synthetic mutations OR
mean amort×8 savings <30% on passing patches.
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
BUDGET = float(os.environ.get("BUDGET_H", "10.5")) * 3600
MIN_TASKS = int(os.environ.get("MIN_TASKS", "40"))
MAX_CANDIDATES = int(os.environ.get("MAX_CANDIDATES", "180"))  # try many; gold-gate filters
MAX_PATCHES = int(os.environ.get("MAX_PATCHES", "4"))
MAX_P2P = int(os.environ.get("MAX_P2P", "40"))
TEST_TO = float(os.environ.get("TEST_TO", "60"))
INSTALL_TO = int(os.environ.get("INSTALL_TO", "900"))
CLONE_TO = int(os.environ.get("CLONE_TO", "600"))
AMORT_N = int(os.environ.get("AMORT_N", "8"))
MUTATION_N = int(os.environ.get("MUTATION_N", "200"))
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


run("pip install -q uv pyarrow huggingface_hub", timeout=300, capture=False)
log("uv", run("uv --version").stdout.strip())

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

cols = [
    "instance_id",
    "repo",
    "base_commit",
    "install_config",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "test_patch",
    "patch",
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


# --- resolved==1 model patches only ---
log("downloading trajectories (resolved==1 model_patch)…")
TP = hf_hub_download(
    "nebius/SWE-rebench-openhands-trajectories",
    "trajectories.parquet",
    repo_type="dataset",
)
patches_by = collections.defaultdict(list)  # iid -> [{patch, resolved, source}]
seen_hash = collections.defaultdict(set)
n_rows = n_res = 0
for b in pq.ParquetFile(TP).iter_batches(
    batch_size=2000, columns=["instance_id", "model_patch", "resolved"]
):
    for r in b.to_pylist():
        n_rows += 1
        if int(r.get("resolved") or 0) != 1:
            continue
        iid = r["instance_id"]
        if iid not in meta:
            continue
        mp = (r.get("model_patch") or "").strip()
        if not mp:
            continue
        h = hash(mp)
        if h in seen_hash[iid]:
            continue
        if sum(1 for x in patches_by[iid] if x["source"] == "resolved") >= MAX_PATCHES - 1:
            continue
        seen_hash[iid].add(h)
        patches_by[iid].append({"patch": mp, "resolved": 1, "source": "resolved"})
        n_res += 1
log("traj rows", n_rows, "resolved unique patches kept", n_res)

# attach gold patches (pass by construction)
for iid, m in meta.items():
    gold = (m.get("patch") or "").strip()
    if not gold:
        continue
    h = hash(gold)
    if h in seen_hash[iid]:
        # still label as available gold if identical to a resolved patch
        continue
    seen_hash[iid].add(h)
    patches_by[iid].append({"patch": gold, "resolved": 1, "source": "gold"})


def eligible(iid):
    m = meta[iid]
    if ic_of(m) is None:
        return False
    f2p, p2p = as_list(m["FAIL_TO_PASS"]), as_list(m["PASS_TO_PASS"])
    if not f2p or not p2p:
        return False
    if len(p2p) > MAX_P2P:
        return False
    plist = patches_by.get(iid) or []
    # need at least one resolved or gold; prefer tasks with >=2 total
    if not plist:
        return False
    # require at least one resolved==1 trajectory OR gold (gold always resolved-by-construction)
    if not any(p["source"] in ("resolved", "gold") for p in plist):
        return False
    return True


cands = [iid for iid in patches_by if eligible(iid)]
# prefer tasks with >=2 passing patches and at least one resolved traj
cands.sort(
    key=lambda iid: (
        -int(any(p["source"] == "resolved" for p in patches_by[iid])),
        -len(patches_by[iid]),
        iid,
    )
)
random.Random(31).shuffle(cands)
# re-sort after shuffle within tiers via stable key on a seeded order
order = {iid: i for i, iid in enumerate(cands)}
cands.sort(
    key=lambda iid: (
        -int(any(p["source"] == "resolved" for p in patches_by[iid])),
        -min(len(patches_by[iid]), 2),
        order[iid],
    )
)

picked, repo_n = [], collections.Counter()
for iid in cands:
    repo = meta[iid]["repo"]
    if repo_n[repo] >= 4:
        continue
    if len(patches_by[iid]) < 2:
        continue
    picked.append(iid)
    repo_n[repo] += 1
    if len(picked) >= MAX_CANDIDATES:
        break
log("plan candidates", len(picked), "repos", len({meta[i]['repo'] for i in picked}),
    "(gold-gate will keep ≥", MIN_TASKS, "if env faithful)")


DIFF_FILE = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)
NEW_FILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(.+)$", re.M)
DEL_FILE = re.compile(r"^--- a/(.+)\n\+\+\+ /dev/null$", re.M)
RENAME_HINT = re.compile(r"^rename (?:from|to) (.+)$", re.M)
CONFIG_BASENAMES = {
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "setup.py",
    "conftest.py",
    ".coveragerc",
}


def parse_patch(patch: str):
    touched = set()
    for a, b in DIFF_FILE.findall(patch):
        if a != "/dev/null":
            touched.add(a)
        if b != "/dev/null":
            touched.add(b)
    new_files = set(NEW_FILE.findall(patch))
    deleted = set(DEL_FILE.findall(patch))
    renames = set(RENAME_HINT.findall(patch))
    touched |= new_files | deleted | renames
    return touched, new_files, deleted, renames


def touches_config(touched: set[str]) -> bool:
    for f in touched:
        base = Path(f).name.lower()
        if base in CONFIG_BASENAMES or base.endswith(".ini"):
            return True
        if base in ("pyproject.toml", "setup.cfg", "setup.py"):
            return True
    return False


def structural_deps(nodeid: str) -> set[str]:
    """Test file + conftest chain + root/ancestor configs. Always non-empty if test path exists."""
    deps: set[str] = set()
    path = nodeid.split("::", 1)[0]
    if path:
        deps.add(path)
        p = Path(path)
        # conftest chain
        cur = p.parent
        while True:
            c = cur / "conftest.py"
            deps.add(str(c))
            if cur == Path(".") or str(cur) in ("", "."):
                break
            if cur.parent == cur:
                break
            cur = cur.parent
        # configs at ancestors
        cur = p.parent
        while True:
            for name in (
                "pytest.ini",
                "pyproject.toml",
                "setup.cfg",
                "tox.ini",
                "setup.py",
                ".coveragerc",
            ):
                deps.add(str(cur / name) if str(cur) not in ("", ".") else name)
            if cur == Path(".") or str(cur) in ("", "."):
                break
            if cur.parent == cur:
                break
            cur = cur.parent
    # root configs always
    for name in (
        "pytest.ini",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "setup.py",
        "conftest.py",
        ".coveragerc",
    ):
        deps.add(name)
    # keep only paths that exist under WS (configs may not); always keep test file path
    existing = set()
    for d in deps:
        if d == path or (WS / d).exists():
            existing.add(d)
    if path:
        existing.add(path)
    return existing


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
    for d in (WS, VENV, GOLDEN, Path("/kaggle/working/home"), Path("/kaggle/working/golden_venv")):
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
    # Prefer editable install when recipe is plain `pip install .` so co_filename stays in WS
    if re.search(r"uv pip install(\s+-q)?\s+\.\s*$", inst.strip()) or inst.strip() in (
        "uv pip install .",
        "uv pip install -q .",
    ):
        inst = "uv pip install -e ."
    elif "pip install ." in (ic.get("install") or "") and "-e" not in (ic.get("install") or ""):
        inst = inst.replace("uv pip install .", "uv pip install -e .", 1)
    try:
        cmd = f"cd {WS} && "
        if pk:
            cmd += f"uv pip install -q {pk} ; "
        cmd += f"{inst} -q ; uv pip install -q pytest coverage"
        run(cmd, env=dict(os.environ, **env), timeout=INSTALL_TO)
    except sp.TimeoutExpired:
        log("install timeout", iid)
        return False
    run(
        f"cd {WS} && git config user.email a@b && git config user.name a && git add -A && git commit -qm base_with_tests || true"
    )
    GOLDEN.mkdir(parents=True, exist_ok=True)
    run(f"cp -a {WS}/. {GOLDEN}/")
    run(
        f"cp -a {VENV}/. {GOLDEN}_venv/ 2>/dev/null || (mkdir -p {GOLDEN}_venv && cp -a {VENV}/. {GOLDEN}_venv/)"
    )
    return True


def restore_base():
    run(f"rsync -a --delete {GOLDEN}/ {WS}/")


def apply_model_patch(patch: str) -> bool:
    restore_base()
    p = Path("/kaggle/working/model.patch")
    p.write_text(patch)
    r = run(f"cd {WS} && git apply --whitespace=nowarn {p}", timeout=60)
    if r.returncode != 0:
        r = run(f"cd {WS} && patch -p1 < {p}", timeout=60)
    return r.returncode == 0


TRACE_HELPER = Path("/kaggle/working/trace_one.py")


def ensure_trace_helper():
    """File-level per-test read-set tracer (profile + open + importlib + coverage + modules)."""
    TRACE_HELPER.write_text(
        r'''
import builtins, importlib, importlib.abc, importlib.machinery, json, os, sys, time
from pathlib import Path

ws = Path(os.environ["RTS_WS"]).resolve()
nodeid = os.environ["RTS_NODEID"]
out_path = Path(os.environ["RTS_OUT"])
reads = set()
_real_open = builtins.open

def _map_to_repo(rp: Path):
    s0 = str(rp)
    if s0.startswith("<") or "<frozen" in s0 or s0 in ("<string>", "<stdin>"):
        return None
    try:
        rel = rp.relative_to(ws)
        s = str(rel)
        if s.startswith("<"):
            return None
        if "__pycache__" in s or s.endswith((".pyc", ".pyo")) or ".pytest_cache" in s:
            return None
        # require real file under repo (or declared structural path)
        if not (ws / s).exists() and not s.endswith((".py", ".pyi", ".ini", ".toml", ".cfg")):
            return None
        return s
    except Exception:
        pass
    s = str(rp)
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in s:
            tail = s.split(marker, 1)[1]
            if ".." in tail or tail.startswith("<"):
                return None
            cand = ws / tail
            if cand.exists():
                return tail
            parts = Path(tail).parts
            for i in range(len(parts)):
                sub = Path(*parts[i:])
                if (ws / sub).exists() and str(sub).endswith((".py", ".pyi")):
                    return str(sub)
            return None
    return None

def _rec(p):
    if not p:
        return
    try:
        if isinstance(p, bytes):
            p = p.decode("utf-8", "replace")
        ps = p if isinstance(p, str) else str(p)
        if ps.startswith("<") or "<frozen" in ps:
            return
        rp = Path(ps).resolve()
    except Exception:
        return
    m = _map_to_repo(rp)
    if m:
        reads.add(m)

def open_hook(file, *a, **k):
    if isinstance(file, (str, bytes, os.PathLike)):
        _rec(file)
    return _real_open(file, *a, **k)

builtins.open = open_hook

# importlib file hook via PathFinder wrapper
_orig_path_finder = importlib.machinery.PathFinder.find_spec
_orig_path_finder_func = getattr(_orig_path_finder, "__func__", _orig_path_finder)

def _find_spec_hook(cls, fullname, path=None, target=None):
    spec = _orig_path_finder_func(cls, fullname, path, target)
    try:
        if spec is not None:
            origin = getattr(spec, "origin", None)
            if origin and origin not in ("built-in", "frozen") and not str(origin).startswith("<"):
                _rec(origin)
            locs = getattr(spec, "submodule_search_locations", None) or []
            for loc in locs:
                _rec(loc)
    except Exception:
        pass
    return spec

importlib.machinery.PathFinder.find_spec = classmethod(_find_spec_hook)

def _profiler(frame, event, arg):
    if event == "call":
        try:
            _rec(frame.f_code.co_filename)
        except Exception:
            pass
    return _profiler

sys.setprofile(_profiler)

# structural deps
test_path = nodeid.split("::", 1)[0]
if test_path:
    _rec(ws / test_path)
    cur = (ws / test_path).parent
    for _ in range(32):
        _rec(cur / "conftest.py")
        for name in ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini", "setup.py", ".coveragerc"):
            _rec(cur / name)
        if cur == ws:
            break
        nxt = cur.parent
        if nxt == cur:
            break
        cur = nxt
for name in ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini", "setup.py", "conftest.py", ".coveragerc"):
    _rec(ws / name)

cov = None
try:
    import coverage
    cov = coverage.Coverage(data_file=None, branch=False)
    cov.start()
except Exception:
    cov = None

t0 = time.time()
import pytest
rc = pytest.main(["-q", "--tb=no", "-p", "no:cacheprovider", nodeid])
secs = time.time() - t0

sys.setprofile(None)

if cov is not None:
    try:
        cov.stop()
        for f in cov.get_data().measured_files():
            _rec(f)
    except Exception:
        pass

# modules loaded during this process = collection + test deps
for _n, mod in list(sys.modules.items()):
    try:
        f = getattr(mod, "__file__", None)
        if f:
            _rec(f)
    except Exception:
        pass

# ensure test file present even if missing on disk mapping
if test_path:
    reads.add(test_path)

outcome = "pass" if rc == 0 else ("missing" if rc == 5 else "fail")
out_path.write_text(json.dumps({"outcome": outcome, "secs": secs, "reads": sorted(reads), "rc": rc}))
sys.exit(0)
'''
    )


def run_one_test(nodeid: str, trace: bool = False) -> dict:
    env = venv_env()
    py = f"{VENV}/bin/python"
    nid = nodeid.replace("'", "'\\''")
    t0 = time.time()
    try:
        if trace:
            ensure_trace_helper()
            outp = Path("/kaggle/working/trace_result.json")
            outp.unlink(missing_ok=True)
            e = dict(os.environ, **env)
            e["RTS_WS"] = str(WS)
            e["RTS_NODEID"] = nodeid
            e["RTS_OUT"] = str(outp)
            run(f"cd {WS} && {py} {TRACE_HELPER}", env=e, timeout=TEST_TO + 45)
            secs = time.time() - t0
            if outp.exists():
                data = json.loads(outp.read_text())
                reads = set(data.get("reads") or [])
                reads |= structural_deps(nodeid)
                return {
                    "nodeid": nodeid,
                    "outcome": data.get("outcome", "fail"),
                    "secs": float(data.get("secs") or secs),
                    "reads": sorted(reads),
                    "rc_out": "",
                }
            # fallback: structural only + pytest outcome
            r = run(
                f"cd {WS} && {py} -m pytest -q --tb=no -p no:cacheprovider '{nid}'",
                env=dict(os.environ, **env),
                timeout=TEST_TO + 5,
            )
            secs = time.time() - t0
            outcome = "pass" if r.returncode == 0 else ("missing" if r.returncode == 5 else "fail")
            return {
                "nodeid": nodeid,
                "outcome": outcome,
                "secs": secs,
                "reads": sorted(structural_deps(nodeid)),
                "rc_out": "trace_helper_missing",
            }
        else:
            r = run(
                f"cd {WS} && {py} -m pytest -q --tb=no -p no:cacheprovider '{nid}'",
                env=dict(os.environ, **env),
                timeout=TEST_TO + 5,
            )
            secs = time.time() - t0
            outcome = "pass" if r.returncode == 0 else ("missing" if r.returncode == 5 else "fail")
            return {"nodeid": nodeid, "outcome": outcome, "secs": secs, "reads": [], "rc_out": (r.stdout or "")[-200:]}
    except sp.TimeoutExpired:
        return {
            "nodeid": nodeid,
            "outcome": "timeout",
            "secs": time.time() - t0,
            "reads": sorted(structural_deps(nodeid)) if trace else [],
            "rc_out": "TIMEOUT",
        }


def run_all_tests_batch(nodeids: list[str]) -> tuple[dict, dict, float]:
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
                    outcomes[node] = "fail"
                else:
                    outcomes[node] = "pass"
        except Exception:
            pass
    for n in nodeids:
        if outcomes[n] == "missing":
            res = run_one_test(n, trace=False)
            outcomes[n] = res["outcome"]
            secs[n] = res["secs"]
            wall += res["secs"]
    return outcomes, secs, wall


def select_p2p(nid, base, touched, new_files, deleted, renames, block_structural):
    """Return True if test should be SKIPPED (reuse base outcome)."""
    reads = set(base[nid]["reads"])
    base_ok = base[nid]["outcome"] == "pass"
    if not reads or not base_ok:
        return False
    if block_structural:
        return False
    if not reads.isdisjoint(touched):
        return False
    if not reads.isdisjoint(deleted):
        return False
    if not reads.isdisjoint(renames):
        return False
    if not reads.isdisjoint(new_files):
        return False
    return True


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
mutation_rows = []
summary = {
    "tasks_attempted": 0,
    "tasks_ok": 0,
    "patches": 0,
    "passing_patches": 0,
    "reward_mismatch": 0,
    "outcome_mismatch_tests": 0,
    "outcome_compared_tests": 0,
    "false_skips": 0,
    "mutations_done": 0,
    "empty_read_tests": 0,
    "traced_tests": 0,
}


def process_task(iid: str):
    if left() < 900:
        return False
    m = meta[iid]
    f2p = as_list(m["FAIL_TO_PASS"])
    p2p = as_list(m["PASS_TO_PASS"])[:MAX_P2P]
    all_tests = list(dict.fromkeys(f2p + p2p))
    # prefer resolved first, then gold; cap MAX_PATCHES; ensure gold included if room
    raw = patches_by[iid]
    resolved = [p for p in raw if p["source"] == "resolved"]
    gold = [p for p in raw if p["source"] == "gold"]
    patches = (resolved + gold)[:MAX_PATCHES]
    if gold and not any(p["source"] == "gold" for p in patches):
        patches = (patches[:-1] if len(patches) >= MAX_PATCHES else patches) + gold[:1]
    log("TASK", iid, "f2p", len(f2p), "p2p", len(p2p), "patches", len(patches),
        "sources", [p["source"] for p in patches])
    summary["tasks_attempted"] += 1
    if not setup_task(iid):
        return False

    restore_base()
    t_trace0 = time.time()
    base = {}
    for nid in all_tests:
        if left() < 400:
            break
        base[nid] = run_one_test(nid, trace=True)
        summary["traced_tests"] += 1
        if not base[nid]["reads"]:
            summary["empty_read_tests"] += 1
        log(
            "  base",
            nid,
            base[nid]["outcome"],
            f"{base[nid]['secs']:.2f}s",
            "reads",
            len(base[nid]["reads"]),
        )
    t_trace = time.time() - t_trace0
    if len(base) < len(all_tests):
        log("  incomplete base trace; skip task")
        return False

    empty_reads = [k for k, v in base.items() if not v["reads"]]
    if empty_reads:
        log("  empty reads (fail-closed always-run):", len(empty_reads))

    # union of all read sets for mutation outside-set pool
    all_reads = set()
    for v in base.values():
        all_reads |= set(v["reads"])

    task_ok = False
    task_skipped_tests = []  # accumulate skips for mutation phase
    last_passing_patch = None

    for pi, pdata in enumerate(patches):
        if left() < 300:
            break
        patch = pdata["patch"]
        touched, new_files, deleted, renames = parse_patch(patch)
        structural_block = bool(new_files or deleted or renames) or touches_config(touched)
        if not apply_model_patch(patch):
            log("  patch apply fail", pi, pdata["source"])
            continue

        gt_outcomes, gt_secs, t_gt = run_all_tests_batch(all_tests)
        gt_reward = int(
            all(gt_outcomes[n] == "pass" for n in f2p)
            and all(gt_outcomes[n] == "pass" for n in p2p)
        )

        if not apply_model_patch(patch):
            continue

        rts_outcomes = {}
        rts_secs = {}
        skipped = []
        ran = []
        early = False
        t_rts0 = time.time()

        for nid in f2p:
            res = run_one_test(nid, trace=False)
            rts_outcomes[nid] = res["outcome"]
            rts_secs[nid] = res["secs"]
            ran.append(nid)
            if res["outcome"] != "pass":
                early = True
                break

        if not early:
            for nid in p2p:
                if select_p2p(nid, base, touched, new_files, deleted, renames, structural_block):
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
        if early:
            rts_reward = 0
        else:
            rts_reward = int(
                all(rts_outcomes.get(n) == "pass" for n in f2p)
                and all(rts_outcomes.get(n) == "pass" for n in p2p)
                and all(n in rts_outcomes for n in f2p + p2p)
            )

        amort_trace_8 = t_trace / AMORT_N
        amort_trace_1 = t_trace / 1.0
        saved_frac_8 = 1.0 - (t_rts_wall + amort_trace_8) / t_gt if t_gt > 0 else 0.0
        saved_frac_1 = 1.0 - (t_rts_wall + amort_trace_1) / t_gt if t_gt > 0 else 0.0

        reward_match = int(gt_reward == rts_reward)
        if not reward_match:
            summary["reward_mismatch"] += 1
            log("  REWARD MISMATCH", iid, pi, "gt", gt_reward, "rts", rts_reward)

        for n, o in rts_outcomes.items():
            if n in gt_outcomes:
                summary["outcome_compared_tests"] += 1
                if o != gt_outcomes[n]:
                    summary["outcome_mismatch_tests"] += 1

        row = {
            "instance_id": iid,
            "repo": m["repo"],
            "patch_i": pi,
            "source": pdata["source"],
            "resolved_label": pdata["resolved"],
            "n_f2p": len(f2p),
            "n_p2p": len(p2p),
            "n_touched": len(touched),
            "n_new_files": len(new_files),
            "structural_block": structural_block,
            "t_trace": t_trace,
            "t_gt": t_gt,
            "t_rts_wall": t_rts_wall,
            "amort_trace_8": amort_trace_8,
            "amort_trace_1": amort_trace_1,
            "saved_frac_8": saved_frac_8,
            "saved_frac_1": saved_frac_1,
            "gt_reward": gt_reward,
            "rts_reward": rts_reward,
            "reward_match": reward_match,
            "n_skipped_p2p": len(skipped),
            "n_ran": len(ran),
            "early_exit": early,
            "skip_rate_p2p": (len(skipped) / len(p2p)) if p2p else 0.0,
            "mean_reads": (
                sum(len(base[n]["reads"]) for n in all_tests) / max(1, len(all_tests))
            ),
            "skipped": skipped,
            "touched": sorted(touched)[:50],
        }
        rows.append(row)
        summary["patches"] += 1
        if gt_reward == 1:
            summary["passing_patches"] += 1
            last_passing_patch = {
                "patch": patch,
                "skipped": list(skipped),
                "touched": set(touched),
                "new_files": set(new_files),
                "deleted": set(deleted),
                "renames": set(renames),
                "structural_block": structural_block,
                "gt_outcomes": dict(gt_outcomes),
            }
            task_skipped_tests.extend(skipped)
        task_ok = True
        log(
            "  patch",
            pi,
            pdata["source"],
            "gtR",
            gt_reward,
            "rtsR",
            rts_reward,
            f"save8={saved_frac_8:.2%}",
            f"save1={saved_frac_1:.2%}",
            f"skipP2P={len(skipped)}/{len(p2p)}",
            "early" if early else "full",
        )

    # --- synthetic mutation false-skip check (per task, budgeted globally) ---
    if last_passing_patch and summary["mutations_done"] < MUTATION_N and left() > 400:
        skipped_set = list(dict.fromkeys(task_skipped_tests))
        if skipped_set:
            # neighbors: other P2P in same test file or adjacent indices
            neighbors = []
            for s in skipped_set:
                sfile = s.split("::", 1)[0]
                for j, n in enumerate(p2p):
                    if n == s:
                        for k in (j - 1, j + 1):
                            if 0 <= k < len(p2p) and p2p[k] not in skipped_set:
                                neighbors.append(p2p[k])
                    elif n.split("::", 1)[0] == sfile and n not in skipped_set:
                        neighbors.append(n)
            neighbors = list(dict.fromkeys(neighbors))
            neighbor_deps = set()
            for n in neighbors:
                neighbor_deps |= set(base[n]["reads"])
            # also include deps of skipped tests themselves for positive controls
            skipped_deps = set()
            for n in skipped_set:
                skipped_deps |= set(base[n]["reads"])

            # files outside any traced read set (repo .py files)
            outside = []
            try:
                for p in WS.rglob("*.py"):
                    rel = str(p.relative_to(WS))
                    if "__pycache__" in rel or rel.startswith("."):
                        continue
                    if rel not in all_reads:
                        outside.append(rel)
            except Exception:
                pass

            rng = random.Random(hash(iid) & 0xFFFFFFFF)
            pool_neighbor = [f for f in sorted(neighbor_deps) if (WS / f).is_file()]
            pool_outside = [f for f in outside if (WS / f).is_file()]
            # mix: 70% neighbor-deps, 30% outside (user asked both)
            n_left = MUTATION_N - summary["mutations_done"]
            # share mutations across remaining tasks roughly
            tasks_left = max(1, MIN_TASKS - summary["tasks_ok"])
            take = min(n_left, max(4, MUTATION_N // max(MIN_TASKS, 1)))
            take = min(take, n_left, 12)  # cap per task for wall
            targets = []
            n_n = int(take * 0.7)
            n_o = take - n_n
            if pool_neighbor:
                targets += [("neighbor_dep", x) for x in rng.sample(pool_neighbor, min(n_n, len(pool_neighbor)))]
            if pool_outside:
                targets += [("outside", x) for x in rng.sample(pool_outside, min(n_o, len(pool_outside)))]
            # fill from skipped_deps if short (positive: should force re-run)
            if len(targets) < take and skipped_deps:
                extra = [f for f in sorted(skipped_deps) if (WS / f).is_file() and f not in {t[1] for t in targets}]
                targets += [("skipped_dep", x) for x in rng.sample(extra, min(take - len(targets), len(extra)))]

            patch = last_passing_patch["patch"]
            for kind, fpath in targets:
                if summary["mutations_done"] >= MUTATION_N or left() < 240:
                    break
                if not apply_model_patch(patch):
                    break
                fp = WS / fpath
                if not fp.is_file():
                    continue
                try:
                    original = fp.read_text(errors="replace")
                except Exception:
                    continue
                # breaking mutation
                if fpath.endswith(".py"):
                    mutated = original + "\n\nraise RuntimeError('RTS_MUTATION_BREAK')\n"
                else:
                    mutated = original + "\nRTS_MUTATION_BREAK\n"
                try:
                    fp.write_text(mutated)
                except Exception:
                    continue

                # Ground truth: re-run skipped tests + any test whose deps include fpath
                check_tests = list(dict.fromkeys(
                    skipped_set + [n for n in p2p if fpath in set(base[n]["reads"])]
                ))
                if not check_tests:
                    check_tests = list(skipped_set)[:5]
                gt_mut = {}
                for n in check_tests:
                    gt_mut[n] = run_one_test(n, trace=False)["outcome"]

                # RTS decision under mutation: treat fpath as touched
                touched_m = set(last_passing_patch["touched"]) | {fpath}
                false_skip_here = []
                for n in skipped_set:
                    would_skip = select_p2p(
                        n,
                        base,
                        touched_m,
                        last_passing_patch["new_files"],
                        last_passing_patch["deleted"],
                        last_passing_patch["renames"],
                        last_passing_patch["structural_block"] or touches_config(touched_m),
                    )
                    base_o = base[n]["outcome"]
                    new_o = gt_mut.get(n, base_o)
                    changed = new_o != base_o
                    if would_skip and changed:
                        false_skip_here.append(n)
                        summary["false_skips"] += 1
                summary["mutations_done"] += 1
                mutation_rows.append(
                    {
                        "instance_id": iid,
                        "kind": kind,
                        "file": fpath,
                        "n_check": len(check_tests),
                        "false_skips": false_skip_here,
                        "any_outcome_change": any(
                            gt_mut.get(n) != base[n]["outcome"] for n in skipped_set if n in gt_mut
                        ),
                    }
                )
                if false_skip_here:
                    log("  FALSE SKIP", iid, kind, fpath, false_skip_here[:3])
                # restore file via re-apply (next loop) — continue

            log("  mutations so far", summary["mutations_done"], "false_skips", summary["false_skips"])

    if task_ok:
        summary["tasks_ok"] += 1
    return task_ok


for iid in picked:
    if left() < 900:
        log("budget stop")
        break
    if summary["tasks_ok"] >= MIN_TASKS and summary["patches"] >= MIN_TASKS * 2:
        if left() < 1500:
            break
    try:
        process_task(iid)
    except Exception as e:
        log("task exception", iid, type(e).__name__, e)
    (OUT / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
    (OUT / "mutations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in mutation_rows) + ("\n" if mutation_rows else "")
    )
    if summary["tasks_ok"] >= MIN_TASKS and left() < 1200:
        break

# --- aggregates ---
passing_rows = [r for r in rows if r["gt_reward"] == 1]
# primary savings on passing patches (where TipRTS matters)
save_rows = passing_rows if passing_rows else rows
saves8 = [r["saved_frac_8"] for r in save_rows]
saves1 = [r["saved_frac_1"] for r in save_rows]
skip_rates = [r["skip_rate_p2p"] for r in save_rows]
skip_rates_all = [r["skip_rate_p2p"] for r in rows]
early_frac = sum(1 for r in rows if r["early_exit"]) / len(rows) if rows else 0.0
reward_agree = sum(1 for r in rows if r["reward_match"]) / len(rows) if rows else None
ci8 = bootstrap_ci(saves8, seed=31)
ci1 = bootstrap_ci(saves1, seed=32)
mean_save8 = ci8["mean"]
mean_save1 = ci1["mean"]
kill_reward = summary["reward_mismatch"] > 0
kill_false = summary["false_skips"] > 0
kill_save = (mean_save8 is None) or (mean_save8 < 0.30)
verdict = "KILL" if (kill_reward or kill_false or kill_save) else "SURVIVE"

aggregate = {
    "verdict": verdict,
    "kill_reward_mismatch": kill_reward,
    "kill_false_skip": kill_false,
    "kill_mean_save_lt_30pct": kill_save,
    "n_tasks_ok": summary["tasks_ok"],
    "n_tasks_attempted": summary["tasks_attempted"],
    "n_patches": summary["patches"],
    "n_passing_patches": summary["passing_patches"],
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
    "mean_saved_frac_amort8": mean_save8,
    "saved_frac_amort8_ci95": {"lo": ci8["lo"], "hi": ci8["hi"]},
    "mean_saved_frac_amort1": mean_save1,
    "saved_frac_amort1_ci95": {"lo": ci1["lo"], "hi": ci1["hi"]},
    "mean_p2p_skip_rate_passing": (sum(skip_rates) / len(skip_rates)) if skip_rates else None,
    "mean_p2p_skip_rate_all": (sum(skip_rates_all) / len(skip_rates_all)) if skip_rates_all else None,
    "early_exit_frac": early_frac,
    "amort_n": AMORT_N,
    "false_skips": summary["false_skips"],
    "mutations_done": summary["mutations_done"],
    "empty_read_tests": summary["empty_read_tests"],
    "traced_tests": summary["traced_tests"],
    "empty_read_frac": (
        summary["empty_read_tests"] / summary["traced_tests"] if summary["traced_tests"] else None
    ),
    "per_task_mean_save8": {
        iid: sum(r["saved_frac_8"] for r in save_rows if r["instance_id"] == iid)
        / max(1, sum(1 for r in save_rows if r["instance_id"] == iid))
        for iid in {r["instance_id"] for r in save_rows}
    },
    "wall_s": time.time() - T0,
}

(OUT / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
(OUT / "mutations.jsonl").write_text(
    "\n".join(json.dumps(r) for r in mutation_rows) + ("\n" if mutation_rows else "")
)
(OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
# Also mirror tiny artifacts at /kaggle/working root for easier download
for name in ("aggregate.json", "summary.json", "rows.jsonl", "mutations.jsonl"):
    src = OUT / name
    if src.exists():
        (Path("/kaggle/working") / name).write_text(src.read_text())
log("DONE", json.dumps(aggregate, indent=2))
print("VERDICT", verdict)
# Drop bulky trees so Kaggle output zip stays small (results only).
for d in (
    WS,
    VENV,
    GOLDEN,
    Path("/kaggle/working/golden_venv"),
    Path("/kaggle/working/hf"),
    Path("/kaggle/working/uvcache"),
    Path("/kaggle/working/home"),
    Path("/kaggle/working/repo"),
):
    shutil.rmtree(d, ignore_errors=True)
