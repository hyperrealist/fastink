"""Memory watchdog + sampler for one engine run.
usage: PAT=pgrep-pattern python3 -I memwatch.py OUT.jsonl   (pattern in the environment, so pgrep -f never matches this process)
Every second: vm_stat pages, swap used, RSS of the engine's processes. Kills (-9) every process matching
the patterns if swap grows 0.5 GB over its start value (swap used, or bytes swapped out by vm_stat's Swapouts: swap
is SSD writes), available memory stays under 1 GB for 3 samples, or free disk falls under
4 GB (a full disk stops swap from growing, and macOS then kills processes instead).
Exits when no process matches for 10 s after having seen one."""
import json, os, re, subprocess, sys, time

out, pats = sys.argv[1], [os.environ["PAT"]]
PAGE = 16384


def vm():
    t = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {k.strip().lower(): int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.?$", t, re.M)}
    return {"free": d.get("pages free", 0), "active": d.get("pages active", 0), "inactive": d.get("pages inactive", 0),
            "spec": d.get("pages speculative", 0), "wired": d.get("pages wired down", 0),
            "purgeable": d.get("pages purgeable", 0), "compressed": d.get("pages occupied by compressor", 0),
            "swapouts": d.get("swapouts", 0)}


def swap():
    t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", t)
    return float(m.group(1)) / 1024 if m else 0.0


def disk_free():
    st = os.statvfs("/System/Volumes/Data")
    return st.f_bavail * st.f_frsize / 2**30


def pids():
    s = set()
    for p in pats:
        r = subprocess.run(["pgrep", "-f", p], capture_output=True, text=True).stdout.split()
        s.update(int(x) for x in r)
    return sorted(s)


def rss(ps):
    if not ps:
        return 0.0
    t = subprocess.run(["ps", "-o", "rss=", "-p", ",".join(map(str, ps))], capture_output=True, text=True).stdout
    return sum(int(x) for x in t.split()) / 1048576


SWAP_KILL_GB = 0.5
swap0 = swap(); so0 = vm()["swapouts"]; low = 0; seen = False; gone = 0
with open(out, "a") as fo:
    while True:
        v = vm(); sw = swap(); ps = pids(); dk = disk_free()
        avail = (v["free"] + v["inactive"] + v["spec"] + v["purgeable"]) * PAGE / 2**30
        rec = {"t": time.time(), "swap_gb": sw, "avail_gb": avail, "wired_gb": v["wired"] * PAGE / 2**30,
               "active_gb": v["active"] * PAGE / 2**30, "compressed_gb": v["compressed"] * PAGE / 2**30,
               "engine_rss_gb": rss(ps), "disk_free_gb": round(dk, 2), "pids": ps,
               "swapouts": v["swapouts"], "swapout_gb": round((v["swapouts"] - so0) * PAGE / 2**30, 4)}
        low = low + 1 if avail < 1.0 else 0
        if ps and (sw - swap0 > SWAP_KILL_GB or rec["swapout_gb"] > SWAP_KILL_GB or low >= 3 or dk < 4.0):
            for p in ps:
                subprocess.run(["kill", "-9", str(p)])
            rec["killed"] = (f"swap {sw:.2f} GB (start {swap0:.2f}), swapped out {rec['swapout_gb']:.2f} GB, "
                             f"avail {avail:.2f} GB, disk free {dk:.1f} GB")
            print("MEMWATCH KILLED ENGINE:", rec["killed"], flush=True)
        try:
            fo.write(json.dumps(rec) + "\n"); fo.flush()
        except OSError as e:   # keep watching even if a sample cannot be written
            print("memwatch: write failed:", e, flush=True)
        if ps:
            seen = True; gone = 0
        elif seen:
            gone += 1
            if gone >= 10:
                break
        time.sleep(1)
