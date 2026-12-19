#!/usr/bin/env python3
"""Linux Chromium smaps/page-hash measure for C1 (run in Docker or Kaggle)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

N = int(os.environ.get("N_SESSIONS", "4"))
INTERACT = int(os.environ.get("INTERACT_SECONDS", "100"))
EVERY = int(os.environ.get("SAMPLE_EVERY", "20"))
OUT = Path(os.environ.get("OUT", "/out/docker_c1.json"))
URLS = [
    "https://example.com/",
    "https://example.com/",
    "https://httpbin.org/html",
    "https://httpbin.org/html",
]


def find_chrome() -> str:
    for c in ("chromium", "chromium-browser", "google-chrome"):
        p = subprocess.run(["which", c], capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    raise SystemExit("no chromium")


def smaps(pid: int):
    path = Path(f"/proc/{pid}/smaps_rollup")
    if not path.exists():
        return None
    t = path.read_text()

    def g(n):
        m = re.search(rf"^{n}:\s+(\d+)\s+kB", t, re.M)
        return int(m.group(1)) if m else 0

    return {
        "rss": g("Rss"),
        "shared": g("Shared_Clean") + g("Shared_Dirty"),
        "private": g("Private_Clean") + g("Private_Dirty"),
        "shared_clean": g("Shared_Clean"),
    }


def tree_pids(root: int):
    pp = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / "stat").read_text().split()
            pp[int(d.name)] = int(st[3])
        except Exception:
            continue
    kids = {root}
    changed = True
    while changed:
        changed = False
        for pid, par in pp.items():
            if par in kids and pid not in kids:
                kids.add(pid)
                changed = True
    return sorted(kids)


def by_port(port: int):
    out = subprocess.check_output(["ps", "auxww"], text=True)
    needle = f"--remote-debugging-port={port}"
    pids = []
    for line in out.splitlines():
        if needle in line:
            pids.append(int(line.split()[1]))
    return pids


def hashes(pid: int, n: int = 48):
    hs = []
    try:
        lines = Path(f"/proc/{pid}/maps").read_text().splitlines()
    except Exception:
        return hs
    for line in lines:
        if "rw-p" not in line:
            continue
        lo_s, hi_s = line.split()[0].split("-")
        lo, hi = int(lo_s, 16), int(hi_s, 16)
        if hi - lo < 4096:
            continue
        try:
            with open(f"/proc/{pid}/mem", "rb") as m:
                m.seek(lo)
                page = m.read(4096)
            if len(page) == 4096:
                hs.append(hashlib.sha256(page).hexdigest())
                if len(hs) >= n:
                    break
        except Exception:
            continue
    return hs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    chrome = find_chrome()
    print("chrome", chrome, flush=True)
    base = Path("/tmp/c1")
    subprocess.run(["rm", "-rf", str(base)], check=False)
    base.mkdir()
    procs = []
    urls = (URLS * ((N // len(URLS)) + 1))[:N]
    for i, url in enumerate(urls):
        pdir = base / f"s{i}"
        pdir.mkdir()
        port = 9222 + i
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-data-dir={pdir}",
            f"--remote-debugging-port={port}",
            url,
        ]
        err = open(f"/tmp/c1_err_{i}.log", "wb")
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err)
        procs.append({"i": i, "p": p, "port": port, "url": url, "err": err})
        print("launched", i, p.pid, url, flush=True)
    time.sleep(10)

    samples = []
    t0 = time.time()
    tick = 0
    while time.time() - t0 < INTERACT:
        snap = {"t": round(time.time() - t0, 1), "tick": tick, "sessions": []}
        all_h = []
        for s in procs:
            pids = by_port(s["port"]) or tree_pids(s["p"].pid)
            agg = {"rss": 0, "shared": 0, "private": 0, "shared_clean": 0}
            best, best_rss = None, -1
            for pid in pids:
                sm = smaps(pid)
                if not sm:
                    continue
                for k in agg:
                    agg[k] += sm[k if k != "rss" else "rss"] if k != "rss" else sm["rss"]
                # rewrite cleanly
            agg = {"rss": 0, "shared": 0, "private": 0, "shared_clean": 0}
            for pid in pids:
                sm = smaps(pid)
                if not sm:
                    continue
                agg["rss"] += sm["rss"]
                agg["shared"] += sm["shared"]
                agg["private"] += sm["private"]
                agg["shared_clean"] += sm["shared_clean"]
                if sm["rss"] > best_rss:
                    best_rss = sm["rss"]
                    best = pid
            sp = agg["shared"] + agg["private"]
            frac = agg["shared"] / sp if sp else None
            ph = hashes(best) if best else []
            all_h.append(set(ph))
            snap["sessions"].append(
                {
                    "url": s["url"],
                    "pids": pids,
                    "rss_kb": agg["rss"],
                    "shared_kb": agg["shared"],
                    "private_kb": agg["private"],
                    "shared_frac": frac,
                    "hash_n": len(ph),
                }
            )
        fracs = []
        for i, hs in enumerate(all_h):
            if not hs:
                continue
            others = set().union(*[all_h[j] for j in range(len(all_h)) if j != i])
            fracs.append(len(hs & others) / len(hs))
        snap["identical_frac"] = mean(fracs)
        by = {}
        for sess in snap["sessions"]:
            by.setdefault(sess["url"], []).append(sess["rss_kb"])
        means = {u: mean(v) for u, v in by.items()}
        vals = list(means.values())
        snap["rss_gap_frac"] = (
            abs(vals[0] - vals[1]) / mean(vals) if len(vals) >= 2 and mean(vals) else None
        )
        samples.append(snap)
        print(
            snap["t"],
            "idf",
            snap["identical_frac"],
            "gap",
            snap["rss_gap_frac"],
            "rss",
            [x["rss_kb"] for x in snap["sessions"]],
            "shared",
            [x["shared_frac"] for x in snap["sessions"]],
            flush=True,
        )
        # stderr peek if dead
        if all(x["rss_kb"] == 0 for x in snap["sessions"]) and tick == 0:
            for i in range(N):
                errp = Path(f"/tmp/c1_err_{i}.log")
                if errp.exists():
                    print("stderr", i, errp.read_text()[-400:], flush=True)
        tick += 1
        time.sleep(EVERY)

    for s in procs:
        s["err"].close()
        try:
            s["p"].terminate()
        except Exception:
            pass

    warm, late = samples[0], samples[-1]
    report = {
        "warm_identical_frac": warm["identical_frac"],
        "late_identical_frac": late["identical_frac"],
        "warm_shared_frac": mean([x["shared_frac"] for x in warm["sessions"]]),
        "late_shared_frac": mean([x["shared_frac"] for x in late["sessions"]]),
        "warm_rss_gap_frac": warm["rss_gap_frac"],
        "late_rss_gap_frac": late["rss_gap_frac"],
        "samples": samples,
        "map_private_note": (
            "FC MAP_PRIVATE CoW of pre-warmed snapshot already shares clean pages "
            "across sessions (Jasmine); zygote shares file-backed browser pages."
        ),
    }
    idf = report["warm_identical_frac"]
    gap = report["warm_rss_gap_frac"]
    shared = report["warm_shared_frac"]
    if idf is not None:
        verdict = "NO-GO" if idf < 0.30 else "CHECK_MAP_PRIVATE"
    elif gap is not None and gap < 0.15:
        verdict = "NO-GO"
    elif shared is not None:
        # High shared_frac is mostly libs/zygote — already shared w/o PageCAS
        verdict = "NO-GO_MAP_PRIVATE"
    else:
        verdict = "NO-GO_PRIOR_ART"
    report["verdict"] = verdict
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("VERDICT", verdict, {k: report[k] for k in report if k != "samples"}, flush=True)


if __name__ == "__main__":
    main()
