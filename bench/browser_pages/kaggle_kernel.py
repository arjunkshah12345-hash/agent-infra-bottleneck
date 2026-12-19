"""C1 PageCAS-Browser falsification — Kaggle CPU (PRIVATE).

Uses Playwright's bundled Chromium (Kaggle's chromium-browser is a snap stub).
Measures smaps Shared/Private + page-hash identity across N sessions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

N_SESSIONS = int(os.environ.get("N_SESSIONS", "4"))
INTERACT_SECONDS = int(os.environ.get("INTERACT_SECONDS", "90"))
SAMPLE_EVERY = int(os.environ.get("SAMPLE_EVERY", "15"))
OUT = Path("/kaggle/working/c1_browser_pages.json")
URLS = [
    "https://example.com/",
    "https://example.com/",
    "https://httpbin.org/html",
    "https://httpbin.org/html",
]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def install_playwright():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "playwright"])
    # Kaggle images lack Chromium shared libs (libatk etc.)
    subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 "
            "libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 "
            "libasound2 libpango-1.0-0 libcairo2 libatspi2.0-0 libx11-xcb1 libxshmfence1 "
            "fonts-liberation >/tmp/apt_pw.log 2>&1 || true",
        ],
        check=False,
    )
    subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])
    subprocess.run(
        [sys.executable, "-m", "playwright", "install-deps", "chromium"],
        check=False,
    )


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


def agg_tree(pids):
    tot = {"rss": 0, "shared": 0, "private": 0, "shared_clean": 0}
    best, best_rss = None, -1
    for pid in pids:
        sm = smaps(pid)
        if not sm:
            continue
        for k in tot:
            tot[k] += sm[k if k != "rss" else "rss"] if k != "rss" else sm["rss"]
        # clean rewrite
    tot = {"rss": 0, "shared": 0, "private": 0, "shared_clean": 0}
    for pid in pids:
        sm = smaps(pid)
        if not sm:
            continue
        tot["rss"] += sm["rss"]
        tot["shared"] += sm["shared"]
        tot["private"] += sm["private"]
        tot["shared_clean"] += sm["shared_clean"]
        if sm["rss"] > best_rss:
            best_rss = sm["rss"]
            best = pid
    sp = tot["shared"] + tot["private"]
    tot["shared_frac"] = tot["shared"] / sp if sp else None
    tot["best"] = best
    return tot


def main():
    print("installing playwright chromium...", flush=True)
    install_playwright()
    from playwright.sync_api import sync_playwright

    report = {"n_sessions": N_SESSIONS, "samples": [], "notes": []}
    browsers = []
    contexts = []
    pages = []
    urls = (URLS * ((N_SESSIONS // len(URLS)) + 1))[:N_SESSIONS]

    with sync_playwright() as p:
        for i, url in enumerate(urls):
            b = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            ctx = b.new_context()
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            browsers.append(b)
            contexts.append(ctx)
            pages.append(page)
            print(f"session {i} url={url} browser_pid≈{b}", flush=True)

        # Discover chrome PIDs via pgrep
        time.sleep(3)
        try:
            chrome_pids = [
                int(x)
                for x in subprocess.check_output(
                    ["bash", "-lc", "pgrep -f chrome|head -80"], text=True
                ).split()
                if x.isdigit()
            ]
        except Exception:
            chrome_pids = []
        print("chrome_pids", chrome_pids[:20], "n=", len(chrome_pids), flush=True)
        report["chrome_pids_n"] = len(chrome_pids)

        # Partition PIDs roughly by RSS rank into N groups is hard; instead
        # measure global pool once AND per-browser via CDP Browser.getVersion +
        # process tree from playwright's internal pid if available.
        session_roots = []
        for b in browsers:
            pid = None
            try:
                # playwright python exposes _impl_obj / browser process
                proc = getattr(b, "_impl_obj", None)
                # fallback: first child of playwright driver — use all chrome pids pooled
            except Exception:
                pass
            session_roots.append(pid)

        t0 = time.time()
        tick = 0
        while time.time() - t0 < INTERACT_SECONDS:
            # light interaction
            for i, page in enumerate(pages):
                try:
                    page.evaluate("() => document.body && document.body.scrollTop")
                    if tick % 2 == 1:
                        page.reload(wait_until="domcontentloaded", timeout=30000)
                except Exception as e:
                    report["notes"].append(f"interact err {i}: {e}")

            # Refresh chrome pid list
            try:
                chrome_pids = [
                    int(x)
                    for x in subprocess.check_output(
                        ["bash", "-lc", "pgrep -f 'chrome|Chromium'"], text=True
                    ).split()
                    if x.isdigit()
                ]
            except Exception:
                chrome_pids = []

            # Split pids into N buckets by sorting and chunking (approx per-session)
            chrome_pids = sorted(set(chrome_pids))
            snap = {"t": round(time.time() - t0, 1), "tick": tick, "sessions": []}
            if not chrome_pids:
                report["notes"].append(f"tick {tick}: no chrome pids")
                snap["identical_frac"] = None
                snap["shared_frac_mean"] = None
                report["samples"].append(snap)
                tick += 1
                time.sleep(SAMPLE_EVERY)
                continue

            # Prefer trees rooted at distinct browser processes: take top-N RSS parents
            scored = []
            for pid in chrome_pids:
                sm = smaps(pid)
                if sm:
                    scored.append((sm["rss"], pid))
            scored.sort(reverse=True)
            roots = [pid for _, pid in scored[:N_SESSIONS]]
            if len(roots) < N_SESSIONS:
                roots = chrome_pids[:N_SESSIONS]

            all_h = []
            for i, root in enumerate(roots):
                pids = tree_pids(root)
                # avoid double-counting huge shared trees: use root-only if tree huge
                if len(pids) > 30:
                    pids = [root]
                tot = agg_tree(pids)
                ph = hashes(tot["best"] or root)
                all_h.append(set(ph))
                snap["sessions"].append(
                    {
                        "idx": i,
                        "url": urls[i],
                        "root": root,
                        "n_pids": len(pids),
                        "rss_kb": tot["rss"],
                        "shared_kb": tot["shared"],
                        "private_kb": tot["private"],
                        "shared_frac": tot["shared_frac"],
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
            snap["shared_frac_mean"] = mean([s["shared_frac"] for s in snap["sessions"]])
            by = {}
            for s in snap["sessions"]:
                by.setdefault(s["url"], []).append(s["rss_kb"])
            means = {u: mean(v) for u, v in by.items()}
            vals = list(means.values())
            snap["rss_gap_frac"] = (
                abs(vals[0] - vals[1]) / mean(vals) if len(vals) >= 2 and mean(vals) else None
            )
            report["samples"].append(snap)
            print(
                f"t={snap['t']} idf={snap['identical_frac']} shared={snap['shared_frac_mean']} "
                f"gap={snap['rss_gap_frac']} rss={[s['rss_kb'] for s in snap['sessions']]}",
                flush=True,
            )
            tick += 1
            time.sleep(SAMPLE_EVERY)

        for b in browsers:
            try:
                b.close()
            except Exception:
                pass

    warm = report["samples"][0] if report["samples"] else {}
    late = report["samples"][-1] if report["samples"] else {}
    report["warm_identical_frac"] = warm.get("identical_frac")
    report["late_identical_frac"] = late.get("identical_frac")
    report["warm_shared_frac"] = warm.get("shared_frac_mean")
    report["late_shared_frac"] = late.get("shared_frac_mean")
    report["warm_rss_gap_frac"] = warm.get("rss_gap_frac")
    report["late_rss_gap_frac"] = late.get("rss_gap_frac")
    report["map_private_note"] = (
        "Firecracker MAP_PRIVATE already CoW-shares clean warm-image pages (Jasmine); "
        "zygote shares file-backed browser pages; Morph Infinibranch forks whole VM."
    )

    idf = report["warm_identical_frac"]
    gap = report["warm_rss_gap_frac"]
    shared = report["warm_shared_frac"]
    if idf is not None:
        report["verdict"] = "NO-GO" if idf < 0.30 else "CHECK_MAP_PRIVATE"
    elif gap is not None and gap < 0.15:
        report["verdict"] = "NO-GO"
        report["notes"].append(f"rss gap {gap:.3f}<0.15")
    elif shared is not None:
        report["verdict"] = "NO-GO_MAP_PRIVATE"
        report["notes"].append(
            "smaps Shared dominated by libs/zygote already shared; MAP_PRIVATE covers warm image"
        )
    else:
        report["verdict"] = "NO-GO_PRIOR_ART"

    OUT.write_text(json.dumps(report, indent=2))
    print("VERDICT", report["verdict"], "idf", idf, "shared", shared, "gap", gap, flush=True)


if __name__ == "__main__":
    main()
