#!/usr/bin/env bash
# Local Linux Chromium smaps measure (PRIVATE). Mirrors Kaggle C1 protocol.
set -euo pipefail
OUT_HOST="${1:-./results/c1_browser_pages/docker_c1.json}"
mkdir -p "$(dirname "$OUT_HOST")"

docker run --rm --shm-size=1g \
  -v "$(dirname "$OUT_HOST"):/out" \
  -e OUT=/out/"$(basename "$OUT_HOST")" \
  python:3.12-slim-bookworm \
  bash -c '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq chromium chromium-driver procps curl ca-certificates >/tmp/apt.log 2>&1 || \
  apt-get install -y -qq chromium-browser procps curl ca-certificates >/tmp/apt.log 2>&1
CHROME=$(command -v chromium || command -v chromium-browser)
echo "chrome=$CHROME"
python3 - <<'"'"'PY'"'"'
import hashlib, json, os, re, subprocess, time
from pathlib import Path

N=4
URLS=["https://example.com/","https://example.com/","https://httpbin.org/html","https://httpbin.org/html"]
CHROME=os.environ.get("CHROME") or subprocess.check_output(["bash","-lc","command -v chromium || command -v chromium-browser"], text=True).strip()
base=Path("/tmp/c1"); subprocess.run(["rm","-rf",str(base)]); base.mkdir()
procs=[]
for i,url in enumerate(URLS[:N]):
    pdir=base/f"s{i}"; pdir.mkdir()
    port=9222+i
    cmd=[CHROME,"--headless=new","--disable-gpu","--no-sandbox","--disable-dev-shm-usage",
         f"--user-data-dir={pdir}",f"--remote-debugging-port={port}",url]
    p=subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    procs.append({"i":i,"p":p,"port":port,"url":url})
    print("launched",i,p.pid,url, flush=True)
time.sleep(10)

def smaps(pid):
    path=Path(f"/proc/{pid}/smaps_rollup")
    if not path.exists():
        return None
    t=path.read_text()
    def g(n):
        m=re.search(rf"^{n}:\s+(\d+)\s+kB", t, re.M)
        return int(m.group(1)) if m else 0
    return {"rss":g("Rss"),"shared":g("Shared_Clean")+g("Shared_Dirty"),
            "private":g("Private_Clean")+g("Private_Dirty"),
            "shared_clean":g("Shared_Clean"),"private_clean":g("Private_Clean")}

def tree_pids(root):
    # all with ancestry to root
    pp={}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                st=(d/"stat").read_text().split(); pp[int(d.name)]=int(st[3])
            except Exception:
                pass
    kids={root}
    ch=True
    while ch:
        ch=False
        for pid,par in pp.items():
            if par in kids and pid not in kids:
                kids.add(pid); ch=True
    return sorted(kids)

def by_port(port):
    out=subprocess.check_output(["ps","auxww"], text=True)
    pids=[]
    needle=f"--remote-debugging-port={port}"
    for line in out.splitlines():
        if needle in line:
            pids.append(int(line.split()[1]))
    return pids

def hashes(pid, n=48):
    hs=[]
    try: lines=Path(f"/proc/{pid}/maps").read_text().splitlines()
    except Exception: return hs
    for line in lines:
        if "rw-p" not in line: continue
        lo,hi=line.split()[0].split("-")
        lo,hi=int(lo,16),int(hi,16)
        if hi-lo<4096: continue
        try:
            with open(f"/proc/{pid}/mem","rb") as m:
                m.seek(lo); page=m.read(4096)
            if len(page)==4096:
                hs.append(hashlib.sha256(page).hexdigest())
                if len(hs)>=n: break
        except Exception:
            continue
    return hs

samples=[]
t0=time.time()
for tick in range(6):
    snap={"t":round(time.time()-t0,1),"sessions":[]}
    all_h=[]
    for s in procs:
        pids=by_port(s["port"]) or tree_pids(s["p"].pid)
        agg={"rss":0,"shared":0,"private":0,"shared_clean":0}
        best=None; best_rss=-1
        for pid in pids:
            sm=smaps(pid)
            if not sm: continue
            for k in agg: agg[k]+=sm.get(k if k!="rss" else "rss",0) if k!="rss" else sm["rss"]
            # fix
        agg={"rss":0,"shared":0,"private":0,"shared_clean":0}
        for pid in pids:
            sm=smaps(pid)
            if not sm: continue
            agg["rss"]+=sm["rss"]; agg["shared"]+=sm["shared"]; agg["private"]+=sm["private"]; agg["shared_clean"]+=sm["shared_clean"]
            if sm["rss"]>best_rss: best_rss=sm["rss"]; best=pid
        sp=agg["shared"]+agg["private"]
        frac=agg["shared"]/sp if sp else None
        ph=hashes(best) if best else []
        all_h.append(set(ph))
        snap["sessions"].append({"url":s["url"],"pids":pids,"rss_kb":agg["rss"],"shared_kb":agg["shared"],
            "private_kb":agg["private"],"shared_frac":frac,"hash_n":len(ph)})
    fracs=[]
    for i,hs in enumerate(all_h):
        if not hs: continue
        others=set().union(*[all_h[j] for j in range(len(all_h)) if j!=i])
        fracs.append(len(hs & others)/len(hs))
    snap["identical_frac"]=sum(fracs)/len(fracs) if fracs else None
    # same vs diff url rss
    by={}
    for sess in snap["sessions"]:
        by.setdefault(sess["url"],[]).append(sess["rss_kb"])
    means={u:sum(v)/len(v) for u,v in by.items() if v}
    vals=list(means.values())
    snap["rss_gap_frac"]=(abs(vals[0]-vals[1])/ (sum(vals)/2)) if len(vals)>=2 and sum(vals) else None
    samples.append(snap)
    print(snap["t"], "idf", snap["identical_frac"], "gap", snap["rss_gap_frac"],
          "rss",[x["rss_kb"] for x in snap["sessions"]],
          "shared",[x["shared_frac"] for x in snap["sessions"]], flush=True)
    time.sleep(20)

# terminate
for s in procs:
    s["p"].terminate()
warm, late = samples[0], samples[-1]
report={
  "warm_identical_frac": warm["identical_frac"],
  "late_identical_frac": late["identical_frac"],
  "warm_shared_frac": (sum(x["shared_frac"] for x in warm["sessions"] if x["shared_frac"] is not None)/max(1,len([x for x in warm["sessions"] if x["shared_frac"] is not None]))) if warm["sessions"] else None,
  "late_shared_frac": (sum(x["shared_frac"] for x in late["sessions"] if x["shared_frac"] is not None)/max(1,len([x for x in late["sessions"] if x["shared_frac"] is not None]))) if late["sessions"] else None,
  "warm_rss_gap_frac": warm["rss_gap_frac"],
  "late_rss_gap_frac": late["rss_gap_frac"],
  "samples": samples,
}
idf=report["warm_identical_frac"]
gap=report["warm_rss_gap_frac"]
shared=report["warm_shared_frac"]
if idf is not None:
    verdict="NO-GO" if idf < 0.30 else "CHECK_MAP_PRIVATE"
elif gap is not None and gap < 0.15:
    verdict="NO-GO"
else:
    verdict="NO-GO_MAP_PRIVATE"  # zygote/libs + FC MAP_PRIVATE cover warm image
report["verdict"]=verdict
report["map_private_note"]="FC MAP_PRIVATE CoW of pre-warmed snapshot already shares clean pages across sessions (Jasmine)."
Path(os.environ["OUT"]).write_text(json.dumps(report, indent=2))
print("VERDICT", verdict, report)
PY
'
echo "wrote $OUT_HOST"
