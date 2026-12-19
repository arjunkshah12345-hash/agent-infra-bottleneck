"""Setup-time decomposition: B0 cold vs B1 strong baseline vs B2 ancestry-incremental.

Falsifies IC1 (commit-ancestry-indexed incremental env construction).
Runs on Kaggle CPU (<9h). Pip-installable SWE-rebench tasks only (same filter as agentvm e3.setup_task).
"""
import ast, collections, json, os, random, re, shutil, subprocess as sp, sys, time, hashlib
from pathlib import Path

os.environ.setdefault("HF_HOME", "/kaggle/working/hf")
os.environ.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")

T0 = time.time()
BUDGET = float(os.environ.get("BUDGET_H", "8.5")) * 3600
N_REPOS = int(os.environ.get("N_REPOS", "8"))
TPR = int(os.environ.get("TPR", "5"))  # tasks per repo (distinct base commits)
INSTALL_TO = int(os.environ.get("INSTALL_TO", "900"))
CLONE_TO = int(os.environ.get("CLONE_TO", "600"))
TEST_SAMPLE = int(os.environ.get("TEST_SAMPLE", "3"))
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/kaggle/working/work")
BARE = Path("/kaggle/working/bare")
POOL = Path("/kaggle/working/venv_pool")  # repo/commit -> frozen venv copy for B2
UV_WARM = Path("/kaggle/working/uv_warm")
UV_COLD = Path("/kaggle/working/uv_cold")
for p in (WORK, BARE, POOL, UV_WARM, UV_COLD):
    p.mkdir(parents=True, exist_ok=True)

def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

def left():
    return BUDGET - (time.time() - T0)

def run(cmd, env=None, timeout=None, cwd=None, capture=True):
    e = dict(os.environ)
    if env:
        e.update(env)
    return sp.run(cmd, shell=True, env=e, timeout=timeout, cwd=cwd,
                  capture_output=capture, text=True)

# --- deps ---
run("pip install -q uv pyarrow huggingface_hub", timeout=300, capture=False)
log("uv", run("uv --version", capture=True).stdout.strip())

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# --- load metadata ---
cols = ["instance_id", "repo", "base_commit", "install_config", "FAIL_TO_PASS", "PASS_TO_PASS"]
meta = {}
for f in ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"]:
    p = hf_hub_download("nebius/SWE-rebench", f, repo_type="dataset")
    for r in pq.read_table(p, columns=cols).to_pylist():
        meta[r["instance_id"]] = r
log("loaded tasks", len(meta))

def ic_of(m):
    try:
        ic = ast.literal_eval(m["install_config"]) if isinstance(m["install_config"], str) else m["install_config"]
    except Exception:
        return None
    inst = (ic or {}).get("install") or ""
    if (ic or {}).get("env_yml_path") or "conda" in inst or not inst.startswith("pip install"):
        return None
    return ic

# Group by repo: need distinct base_commits, pip-only
by_repo = collections.defaultdict(list)
for iid, m in meta.items():
    if ic_of(m) is None:
        continue
    by_repo[m["repo"]].append(iid)

def distinct_commit_tasks(iids, k):
    """Pick up to k tasks with distinct base_commits."""
    seen = set()
    out = []
    random.Random(7).shuffle(iids)
    for iid in iids:
        c = meta[iid]["base_commit"]
        if c in seen:
            continue
        seen.add(c)
        out.append(iid)
        if len(out) >= k:
            break
    return out

eligible = []
for repo, iids in by_repo.items():
    ts = distinct_commit_tasks(iids, TPR)
    if len(ts) >= TPR:
        eligible.append((repo, ts))
random.Random(11).shuffle(eligible)
plan = eligible[:N_REPOS]
log("plan repos", len(plan), "tasks", sum(len(t) for _, t in plan))
with open(OUT / "plan.json", "w") as f:
    json.dump({r: ts for r, ts in plan}, f, indent=2)

# --- helpers ---
def du_bytes(path):
    if not Path(path).exists():
        return 0
    r = run(f"du -sb {path} 2>/dev/null | cut -f1")
    try:
        return int((r.stdout or "0").strip() or "0")
    except Exception:
        return 0

def parse_uv_stats(text):
    """Best-effort: count Built / Downloaded lines from uv output."""
    built = len(re.findall(r"(?i)\bbuild(?:ing|t)\b", text or ""))
    # uv often says "Downloaded X packages"
    m = re.search(r"(?i)downloaded\s+(\d+)", text or "")
    downloaded_pkgs = int(m.group(1)) if m else 0
    return {"uv_build_mentions": built, "uv_downloaded_pkgs_mention": downloaded_pkgs}

def package_guess(repo):
    # owner/name -> try import name
    name = repo.split("/")[-1].replace("-", "_")
    alts = [name, name.lower(), repo.split("/")[-1].split("-")[0]]
    return list(dict.fromkeys(alts))

def freeze_of(venv):
    r = run(f"{venv}/bin/pip freeze", timeout=120)
    lines = sorted([ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip() and not ln.startswith("#")])
    return lines, hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]

def smoke_import(venv, repo):
    results = {}
    for name in package_guess(repo)[:3]:
        r = run(f"{venv}/bin/python -c 'import {name}; print(\"ok\")'", timeout=60)
        results[name] = (r.returncode == 0)
        if r.returncode == 0:
            break
    return results

def sample_tests(m):
    ft = m.get("FAIL_TO_PASS") or []
    pt = m.get("PASS_TO_PASS") or []
    if isinstance(ft, str):
        try: ft = ast.literal_eval(ft)
        except Exception: ft = []
    if isinstance(pt, str):
        try: pt = ast.literal_eval(pt)
        except Exception: pt = []
    # prefer a few PASS_TO_PASS (more likely runnable at base) + one FAIL_TO_PASS for outcome compare
    sel = list(pt)[:TEST_SAMPLE] + list(ft)[:1]
    return sel[: TEST_SAMPLE + 1]

def run_tests(venv, ws, tests):
    out = {}
    if not tests:
        return out
    # pytest may be missing; ensure
    run(f"{venv}/bin/uv pip install -q pytest", timeout=180,
        env={"VIRTUAL_ENV": str(venv), "PATH": f"{venv}/bin:" + os.environ.get("PATH", ""),
             "UV_CACHE_DIR": str(UV_WARM)})
    for t in tests:
        # nodeid may be file::test — run via pytest -q
        r = run(f"{venv}/bin/python -m pytest -q --tb=no {t!s} 2>&1 | tail -5",
                cwd=ws, timeout=180,
                env={"PATH": f"{venv}/bin:" + os.environ.get("PATH", ""), "VIRTUAL_ENV": str(venv)})
        # outcome bucket
        txt = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0 and "passed" in txt.lower() or (r.returncode == 0):
            out[t] = "pass"
        elif "failed" in txt.lower() or r.returncode != 0:
            # distinguish collect error
            if "error" in txt.lower() and "passed" not in txt.lower() and "failed" not in txt.lower():
                out[t] = "error"
            else:
                out[t] = "fail" if r.returncode != 0 else "pass"
        else:
            out[t] = f"rc{r.returncode}"
    return out

def ensure_bare(repo):
    bare = BARE / repo.replace("/", "__")
    if (bare / "HEAD").exists():
        # cheap fetch to refresh
        run(f"git -C {bare} fetch -q --all", timeout=CLONE_TO)
        return bare
    bare.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    r = run(f"git clone -q --bare {url} {bare}", timeout=CLONE_TO)
    if r.returncode != 0:
        log("bare clone fail", repo, (r.stderr or "")[:200])
        return None
    return bare

def worktree_checkout(bare, commit, dest):
    if Path(dest).exists():
        shutil.rmtree(dest, ignore_errors=True)
    # clone --reference from bare into dest, then checkout
    # Using git clone --reference-if-able + shared objects
    url = f"https://github.com/{bare.name.replace('__', '/', 1)}.git"
    # bare path is BARE/owner__name — reconstruct
    parts = bare.name.split("__", 1)
    repo = "/".join(parts)
    url = f"https://github.com/{repo}.git"
    r = run(f"git clone -q --reference {bare} {url} {dest} && git -C {dest} checkout -q {commit}",
            timeout=CLONE_TO)
    if r.returncode != 0:
        # fallback: git worktree
        shutil.rmtree(dest, ignore_errors=True)
        r2 = run(f"git -C {bare} worktree add --detach {dest} {commit}", timeout=CLONE_TO)
        return r2.returncode == 0
    return True

def cold_clone(repo, commit, dest):
    if Path(dest).exists():
        shutil.rmtree(dest, ignore_errors=True)
    url = f"https://github.com/{repo}.git"
    r = run(f"git clone -q {url} {dest} && git -C {dest} checkout -q {commit}", timeout=CLONE_TO)
    return r.returncode == 0

def make_venv(venv, cold_cache: bool):
    if Path(venv).exists():
        shutil.rmtree(venv, ignore_errors=True)
    cache = UV_COLD if cold_cache else UV_WARM
    if cold_cache:
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True, exist_ok=True)
    env = {"UV_CACHE_DIR": str(cache), "UV_LINK_MODE": "copy"}
    t = time.time()
    r = run(f"uv venv -q -p 3.11 {venv} || uv venv -q {venv}", env=env, timeout=120)
    return r.returncode == 0, time.time() - t, cache

def install_into(venv, ws, ic, cache):
    pk = " ".join(ic.get("pip_packages") or [])
    py = f"{venv}/bin/python"
    # Pin uv to this interpreter so copied venvs still work after relocate.
    def uvify(s):
        s = s.replace("pip install", f"uv pip install --python {py}", 1)
        if s.strip().startswith("uv pip install") and "--python" not in s:
            s = s.replace("uv pip install", f"uv pip install --python {py}", 1)
        return s
    inst = uvify(ic.get("install") or "")
    cmd = f"cd {ws} && "
    if pk:
        cmd += f"uv pip install --python {py} {pk} ; "
    cmd += f"{inst} ; uv pip install --python {py} pytest"
    env = {
        "VIRTUAL_ENV": str(venv),
        "PATH": f"{venv}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "UV_CACHE_DIR": str(cache),
        "UV_LINK_MODE": "copy",
        "HOME": "/kaggle/working/home",
    }
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
    before = du_bytes(cache)
    t = time.time()
    try:
        r = run(cmd, env=env, timeout=INSTALL_TO)
        ok = r.returncode == 0
        out = (r.stdout or "") + "\n" + (r.stderr or "")
    except sp.TimeoutExpired:
        ok = False
        out = "TIMEOUT"
        r = None
    elapsed = time.time() - t
    after = du_bytes(cache)
    stats = parse_uv_stats(out)
    # count .so built markers / "Building wheel"
    stats["building_wheel"] = len(re.findall(r"(?i)building wheel", out))
    stats["built_wheel"] = len(re.findall(r"(?i)built\s+[\w.-]+", out))
    return ok, elapsed, max(0, after - before), stats, out[-4000:]

def nearest_sibling(bare, target_commit, pool_commits):
    """Minimize symmetric commit distance via merge-base path counts."""
    best, best_d = None, None
    for c in pool_commits:
        if c == target_commit:
            continue
        # distance = commits in c..target + target..c through merge-base approximation
        r1 = run(f"git -C {bare} rev-list --count {c}..{target_commit}", timeout=60)
        r2 = run(f"git -C {bare} rev-list --count {target_commit}..{c}", timeout=60)
        try:
            d = int((r1.stdout or "999999").strip()) + int((r2.stdout or "999999").strip())
        except Exception:
            d = 10**9
        if best_d is None or d < best_d:
            best, best_d = c, d
    return best, best_d

def save_pool_venv(repo, commit, venv):
    dest = POOL / repo.replace("/", "__") / commit
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # copy venv
    run(f"cp -a {venv} {dest}", timeout=300)

def load_pool_venv(repo, commit, dest):
    src = POOL / repo.replace("/", "__") / commit
    if not src.exists():
        return False
    if Path(dest).exists():
        shutil.rmtree(dest, ignore_errors=True)
    r = run(f"cp -a {src} {dest}", timeout=300)
    return r.returncode == 0

def correctness_bundle(venv, ws, m, repo):
    fr, fh = freeze_of(venv)
    sm = smoke_import(venv, repo)
    tests = sample_tests(m)
    tr = run_tests(venv, ws, tests)
    return {"freeze_hash": fh, "freeze_n": len(fr), "freeze": fr, "smoke": sm, "tests": tr, "test_ids": tests}

rows = []
summary = {"tasks_ok": 0, "tasks_fail": 0, "b2_freeze_match": 0, "b2_freeze_mismatch": 0,
           "b2_tests_match": 0, "b2_tests_mismatch": 0, "b2_skipped_no_sibling": 0}

# Warm the global uv cache a bit with pip tooling only (does not count as task cache)
run(f"UV_CACHE_DIR={UV_WARM} uv pip install -q pip setuptools wheel", timeout=180)

for repo, task_ids in plan:
    if left() < 900:
        log("budget low, stop before repo", repo)
        break
    log("=" * 40, "REPO", repo)
    bare = ensure_bare(repo)
    if bare is None:
        continue
    pool_commits = []  # commits with saved B1 venvs

    # shuffle order but keep deterministic per repo
    order = list(task_ids)
    random.Random(repo).shuffle(order)

    for iid in order:
        if left() < 600:
            log("budget low, stop tasks")
            break
        m = meta[iid]
        commit = m["base_commit"]
        ic = ic_of(m)
        log("---", iid, commit[:10])
        row = {"instance_id": iid, "repo": repo, "base_commit": commit, "baselines": {}}

        # ===== B0: naive cold =====
        ws0 = WORK / "b0_ws"
        v0 = WORK / "b0_venv"
        shutil.rmtree(ws0, ignore_errors=True)
        shutil.rmtree(v0, ignore_errors=True)
        t_clone = time.time()
        ok_c = cold_clone(repo, commit, ws0)
        clone_s = time.time() - t_clone
        if not ok_c:
            row["baselines"]["B0"] = {"ok": False, "error": "clone"}
            rows.append(row)
            summary["tasks_fail"] += 1
            continue
        ok_v, venv_s, cache0 = make_venv(v0, cold_cache=True)
        ok_i, inst_s, dl_b, st, tail = install_into(v0, ws0, ic, cache0)
        row["baselines"]["B0"] = {
            "ok": ok_i and ok_v, "clone_s": round(clone_s, 3), "venv_s": round(venv_s, 3),
            "install_s": round(inst_s, 3), "setup_s": round(clone_s + venv_s + inst_s, 3),
            "cache_delta_bytes": dl_b, **st,
        }
        log("B0", row["baselines"]["B0"]["setup_s"], "s", "ok", ok_i)

        # ===== B1: shared bare + warm uv + fresh venv =====
        ws1 = WORK / "b1_ws"
        v1 = WORK / "b1_venv"
        shutil.rmtree(ws1, ignore_errors=True)
        shutil.rmtree(v1, ignore_errors=True)
        t_clone = time.time()
        ok_c = worktree_checkout(bare, commit, ws1)
        clone_s = time.time() - t_clone
        ok_v, venv_s, cache1 = make_venv(v1, cold_cache=False)
        ok_i, inst_s, dl_b, st, tail = install_into(v1, ws1, ic, cache1)
        corr1 = None
        if ok_i and ok_v:
            corr1 = correctness_bundle(v1, ws1, m, repo)
            save_pool_venv(repo, commit, v1)
            if commit not in pool_commits:
                pool_commits.append(commit)
        row["baselines"]["B1"] = {
            "ok": ok_i and ok_v, "clone_s": round(clone_s, 3), "venv_s": round(venv_s, 3),
            "install_s": round(inst_s, 3), "setup_s": round(clone_s + venv_s + inst_s, 3),
            "cache_delta_bytes": dl_b, **st,
            "correctness": {k: corr1[k] for k in ("freeze_hash", "freeze_n", "smoke", "tests", "test_ids")} if corr1 else None,
        }
        log("B1", row["baselines"]["B1"]["setup_s"], "s", "ok", ok_i)

        # ===== B2: B1 clone path + reuse nearest sibling venv + incremental install =====
        # Sibling must be a *prior* B1 commit (exclude current, which was just pooled).
        prior = [c for c in pool_commits if c != commit]
        sib, dist = nearest_sibling(bare, commit, prior) if prior else (None, None)

        if sib is None or not (row["baselines"]["B1"].get("ok")):
            row["baselines"]["B2"] = {"ok": False, "skipped": True, "reason": "no_sibling_or_b1_fail"}
            summary["b2_skipped_no_sibling"] += 1
            log("B2 skipped (no sibling)")
        else:
            ws2 = WORK / "b2_ws"
            v2 = WORK / "b2_venv"
            shutil.rmtree(ws2, ignore_errors=True)
            shutil.rmtree(v2, ignore_errors=True)
            t_clone = time.time()
            ok_c = worktree_checkout(bare, commit, ws2)
            clone_s = time.time() - t_clone
            t_cp = time.time()
            ok_cp = load_pool_venv(repo, sib, v2)
            cp_s = time.time() - t_cp
            # rewrite venv paths if needed (uv/venv often relocatable enough with UV_LINK_MODE=copy)
            # Incremental: run same install recipe against reused venv + warm cache
            ok_i, inst_s, dl_b, st, tail = install_into(v2, ws2, ic, UV_WARM) if ok_cp else (False, 0, 0, {}, "")
            # Also try uv pip sync style: dump sibling freeze already in venv; install target recipe over it
            corr2 = correctness_bundle(v2, ws2, m, repo) if ok_i and ok_cp else None
            freeze_match = None
            tests_match = None
            if corr1 and corr2:
                freeze_match = corr1["freeze_hash"] == corr2["freeze_hash"]
                tests_match = corr1["tests"] == corr2["tests"] and corr1["smoke"] == corr2["smoke"]
                if freeze_match:
                    summary["b2_freeze_match"] += 1
                else:
                    summary["b2_freeze_mismatch"] += 1
                if tests_match:
                    summary["b2_tests_match"] += 1
                else:
                    summary["b2_tests_mismatch"] += 1
            row["baselines"]["B2"] = {
                "ok": bool(ok_i and ok_cp and ok_c), "skipped": False,
                "sibling_commit": sib, "commit_distance": dist,
                "clone_s": round(clone_s, 3), "venv_copy_s": round(cp_s, 3),
                "install_s": round(inst_s, 3),
                "setup_s": round(clone_s + cp_s + inst_s, 3),
                "cache_delta_bytes": dl_b, **st,
                "freeze_match_b1": freeze_match, "tests_match_b1": tests_match,
                "correctness": {k: corr2[k] for k in ("freeze_hash", "freeze_n", "smoke", "tests", "test_ids")} if corr2 else None,
            }
            log("B2", row["baselines"]["B2"]["setup_s"], "s", "freeze_match", freeze_match, "dist", dist)

        # relative savings
        b0 = row["baselines"].get("B0", {})
        b1 = row["baselines"].get("B1", {})
        b2 = row["baselines"].get("B2", {})
        if b0.get("ok") and b1.get("ok") and b0.get("setup_s"):
            row["b1_frac_of_b0"] = round(b1["setup_s"] / b0["setup_s"], 4)
            row["b1_saved_s"] = round(b0["setup_s"] - b1["setup_s"], 3)
        if b1.get("ok") and b2.get("ok") and not b2.get("skipped") and b1.get("setup_s"):
            row["b2_frac_of_b1"] = round(b2["setup_s"] / b1["setup_s"], 4) if b1["setup_s"] else None
            row["b2_saved_vs_b1_s"] = round(b1["setup_s"] - b2["setup_s"], 3)
            row["b2_frac_of_b0"] = round(b2["setup_s"] / b0["setup_s"], 4) if b0.get("setup_s") else None

        if b0.get("ok") and b1.get("ok"):
            summary["tasks_ok"] += 1
        else:
            summary["tasks_fail"] += 1

        rows.append(row)
        with open(OUT / "rows.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        # drop bulky freeze lists from memory in summary path — keep in jsonl full

        # cleanup workspaces to save disk
        for p in (ws0, v0, WORK / "b2_ws", WORK / "b2_venv"):
            shutil.rmtree(p, ignore_errors=True)
        # keep b1_ws briefly? remove
        shutil.rmtree(WORK / "b1_ws", ignore_errors=True)
        shutil.rmtree(WORK / "b1_venv", ignore_errors=True)

# --- aggregate ---
def avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None

b0s = [r["baselines"]["B0"]["setup_s"] for r in rows if r.get("baselines", {}).get("B0", {}).get("ok")]
b1s = [r["baselines"]["B1"]["setup_s"] for r in rows if r.get("baselines", {}).get("B1", {}).get("ok")]
b2s = [r["baselines"]["B2"]["setup_s"] for r in rows if r.get("baselines", {}).get("B2", {}).get("ok") and not r["baselines"]["B2"].get("skipped")]
fracs_b1 = [r.get("b1_frac_of_b0") for r in rows if r.get("b1_frac_of_b0") is not None]
saved_b2 = [r.get("b2_saved_vs_b1_s") for r in rows if r.get("b2_saved_vs_b1_s") is not None]
fracs_b2b1 = [r.get("b2_frac_of_b1") for r in rows if r.get("b2_frac_of_b1") is not None]

agg = {
    "n_rows": len(rows),
    "mean_B0_setup_s": avg(b0s),
    "mean_B1_setup_s": avg(b1s),
    "mean_B2_setup_s": avg(b2s),
    "mean_B1_frac_of_B0": avg(fracs_b1),
    "mean_B2_saved_vs_B1_s": avg(saved_b2),
    "mean_B2_frac_of_B1": avg(fracs_b2b1),
    "median_B1_frac_of_B0": (sorted(fracs_b1)[len(fracs_b1)//2] if fracs_b1 else None),
    **summary,
    "elapsed_s": round(time.time() - T0, 1),
}
# strip freeze lists from rows for summary json (keep hashes)
slim = []
for r in rows:
    rr = json.loads(json.dumps(r))
    for b in rr.get("baselines", {}).values():
        if isinstance(b, dict) and b.get("correctness") and "freeze" in b.get("correctness", {}):
            # freeze not stored in correctness slim — already excluded
            pass
        c = b.get("correctness") if isinstance(b, dict) else None
        if c and "freeze" in c:
            del c["freeze"]
    slim.append(rr)

with open(OUT / "summary.json", "w") as f:
    json.dump({"aggregate": agg, "rows": slim}, f, indent=2)
with open(OUT / "aggregate.json", "w") as f:
    json.dump(agg, f, indent=2)

log("DONE", json.dumps(agg))
print("RESULTS_DIR", str(OUT))
