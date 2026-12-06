"""Summarize the mlx-vlm + DSpark run (README.md here): per run, then the pre-registered checks.

usage: python3 -I bench/2026-12-06-mlxvlm-dspark/summary.py [DATA_DIR]
  DATA_DIR (default: data/ next to this file) holds cmp_<run>.jsonl (tools/engine_compare.py),
  power_<run>.jsonl.gz (fastink.telemetry, 1 Hz) and mem_<run>.jsonl.gz (memwatch.py), for the runs
  vlm_ds_1, fink_1, vlm_1, vlm_ds_2. The README's Dec 5 runs are read from bench/2026-12-05-engines.

Per run, over the `agent` replies (the warm-up is not in the files):
  median     median of the per-reply decode tok/s (tools/engine_charts.py's definition; the README's numbers)
  aggregate  sum(completion_tokens - 1) / sum(decode seconds)
  J/tok      energy over each reply's decode window / its tokens - 1. SoC power (gpu_w + cpu_w + dram_w, the
             README's counter): median over replies and over all tokens. Whole-machine power (sys_w, one SMC PSTR
             reading per sample): over all tokens only, because PSTR lags the SoC counters by 1-2 s and a short
             reply's window then misses part of its energy. Two estimates, as tools/engine_charts.py: sys_w read
             at the run's lag (sys_lag(), where its 1 s changes correlate best with the SoC's), and lag-free: SoC
             energy plus the rest of the machine's power (rest_of_machine(): median of sys_w at that lag minus SoC
             inside long decode windows) times decode time. Neither is wall power.
  middle half  q1-q3 as tools/engine_charts.py's spread(): the value at index round(p * (n - 1)) of the sorted list
             (no interpolation), so it matches summary.json and the charts
  accepted   drafted tokens accepted / drafted, from mlx-vlm's own server_timings (draft_n_accepted / draft_n)
  thermal    macOS thermal pressure samples inside decode windows: nominal / moderate / heavy (0 / 1 / 2), and the
             median GPU clock in those windows
Standard library only.
"""
import gzip
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from engine_charts import rest_of_machine, sys_lag  # noqa: E402 (standard library only, as this file)

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
OLD = os.path.join(HERE, "..", "2026-12-05-engines")
RUNS = ["vlm_ds_1", "fink_1", "vlm_1", "vlm_ds_2"]
SOC = ("gpu_w", "cpu_w", "dram_w")


def jsonl(p):
    if os.path.exists(p):
        return [json.loads(l) for l in open(p) if l.strip()]
    if os.path.exists(p + ".gz"):
        return [json.loads(l) for l in gzip.open(p + ".gz", "rt") if l.strip()]
    return []


def integrate(power, a, b, keys, shift=0.0):
    """Energy (J) between wall times a and b. Each sample is the mean power over the second before it, so its
    overlap with [a, b] is pro-rated; shift (s) reads each sample as `shift` seconds earlier (as
    tools/engine_charts.py's energy())."""
    e = 0.0
    for p, q in zip(power, power[1:]):
        lo, hi = max(a, p["t"] - shift), min(b, q["t"] - shift)
        if hi > lo:
            e += (hi - lo) * sum(q.get(k) or 0.0 for k in keys)
    return e


def spread_q(v, p):
    """tools/engine_charts.py's spread(): the value at index round(p * (n - 1)), no interpolation."""
    v = sorted(v)
    return v[min(len(v) - 1, max(0, round(p * (len(v) - 1))))]


def in_windows(power, ok):
    w = [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in ok]
    return [q for q in power if any(a <= q["t"] <= b for a, b in w)]


def run_stats(d, run):
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl")) if str(r.get("test", "")).startswith("agent")]
    if not rows:
        return None
    ok = [r for r in rows if not r.get("err") and r.get("decode_tps")]
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    mem = jsonl(os.path.join(d, f"mem_{run}.jsonl"))
    toks = sum(r["completion_tokens"] - 1 for r in ok)
    dec = sum(r["decode_s"] for r in ok)
    s = dict(n=len(ok), errs=len(rows) - len(ok), median=st.median(r["decode_tps"] for r in ok), aggregate=toks / dec,
             q1=spread_q([r["decode_tps"] for r in ok], 0.25), q3=spread_q([r["decode_tps"] for r in ok], 0.75),
             lens={r["test"]: r["completion_tokens"] for r in ok})
    drafted = [r["server_timings"] for r in ok if (r.get("server_timings") or {}).get("draft_n")]
    if drafted:
        s["accepted"] = (sum(t["draft_n_accepted"] for t in drafted), sum(t["draft_n"] for t in drafted))
        acc = lambda r: r["server_timings"]["draft_n_accepted"] / r["server_timings"]["draft_n"]
        for cut in (0.30, 0.55):   # the two replies at 25-28%; and code_write seed 3 at 50% as well
            low = [r for r in ok if acc(r) < cut]
            rest = [r for r in ok if acc(r) >= cut]
            s[f"below_{cut}"] = (len(low), sum(r["completion_tokens"] - 1 for r in low) / toks,
                                 sum(r["decode_s"] for r in low) / dec,
                                 sum(r["completion_tokens"] - 1 for r in rest) / sum(r["decode_s"] for r in rest))
    if power:
        win_ = [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in ok]
        per = [integrate(power, a, b, SOC) for a, b in win_]
        s["j_soc_median"] = st.median(e / (r["completion_tokens"] - 1) for e, r in zip(per, ok))
        s["j_soc_overall"] = sum(per) / toks
        s["w_soc"] = sum(per) / dec
        lag = sys_lag(power)
        rest, _ = rest_of_machine(power, win_, lag)
        e = sum(integrate(power, a, b, ("sys_w",), lag) for a, b in win_)
        s.update(sys_lag=lag, j_sys_lag=e / toks, w_sys_lag=e / dec)
        if rest is not None:
            s.update(rest_w=rest, j_sys_lagfree=(sum(per) + rest * dec) / toks, w_sys_lagfree=sum(per) / dec + rest)
        win = in_windows(power, ok)
        s["thermal"] = [sum(q.get("therm") == k for q in win) for k in (0, 1, 2)]
        busy = [q["gpu_mhz"] for q in win if q.get("gpu_mhz")]
        s["gpu_mhz"] = st.median(busy) if busy else None
    if mem:
        s["swap_growth_gb"] = max(m["swap_gb"] for m in mem) - mem[0]["swap_gb"]
        s["peak_wired_gb"] = max(m["wired_gb"] for m in mem)
        s["killed"] = next((m["killed"] for m in mem if "killed" in m), None)
    return s


S = {run: run_stats(D, run) for run in RUNS}
S["readme_fastink"] = run_stats(OLD, "e_fastink")
S["readme_mlxvlm"] = run_stats(OLD, "e_mlxvlm")

print(f"{'run':16s} {'n':>3s} {'err':>3s} {'median':>7s} {'q1-q3':>11s} {'aggr':>6s} {'J SoC med':>9s} {'J SoC all':>9s} "
      f"{'lag':>3s} {'J sys lag/free':>14s} {'W SoC':>6s} {'W rest':>6s} {'W sys lag/free':>14s} {'swap+':>6s} {'wired':>6s}")
for run, s in S.items():
    if not s:
        print(f"{run:16s} (no data)")
        continue
    g = lambda k, f="{:9.3f}": f.format(s[k]) if k in s else " " * len(f.format(0.0))
    print(f"{run:16s} {s['n']:3d} {s['errs']:3d} {s['median']:7.1f} {s['q1']:5.1f}-{s['q3']:5.1f} {s['aggregate']:6.1f} "
          f"{g('j_soc_median')} {g('j_soc_overall')} "
          f"{s.get('sys_lag', '-'):>3} {'/'.join(f'{s[k]:.3f}' for k in ('j_sys_lag', 'j_sys_lagfree') if k in s):>14s} "
          f"{g('w_soc', '{:6.1f}')} {g('rest_w', '{:6.1f}')} "
          f"{'/'.join(f'{s[k]:.1f}' for k in ('w_sys_lag', 'w_sys_lagfree') if k in s):>14s} "
          f"{g('swap_growth_gb', '{:6.2f}')} {g('peak_wired_gb', '{:6.1f}')}")
print("\nrun              accepted                thermal nominal/moderate/heavy (decode windows)  GPU MHz (median)")
for run, s in S.items():
    if s:
        acc = f"{s['accepted'][0]} of {s['accepted'][1]} ({100 * s['accepted'][0] / s['accepted'][1]:.0f}%)" if "accepted" in s else "-"
        print(f"{run:16s} {acc:23s} {'/'.join(map(str, s.get('thermal', []))):48s} {s.get('gpu_mhz')}")
        for cut in (0.30, 0.55):
            if f"below_{cut}" in s:
                n, tk, tm, ag = s[f"below_{cut}"]
                print(f"{'':16s}   {n} replies below {cut:.0%} acceptance: {tk:.0%} of tokens, {tm:.0%} of decode time; "
                      f"aggregate without them {ag:.1f} tok/s")


def check(name, value, pred, lo, hi):
    verdict = "inside" if lo <= value <= hi else "OUTSIDE"
    print(f"{name}: {value:.2f} (predicted {pred}, range {lo}-{hi}): {verdict}")


print("\nPre-registered checks (README.md, 'Question and predictions' and 'What goes into the README')")
A = lambda run: S.get(run) or {}
if A("vlm_ds_1"):
    check("mlx-vlm + DSpark median tok/s (vlm_ds_1)", A("vlm_ds_1")["median"], 35, 30, 40)
if A("vlm_1"):
    check("mlx-vlm plain median tok/s (vlm_1)", A("vlm_1")["median"], 22.3, 21, 24)
if A("fink_1"):
    check("fastink median tok/s (fink_1)", A("fink_1")["median"], 95, 88, 102)
if A("fink_1") and A("vlm_ds_1"):
    check("fastink / mlx-vlm + DSpark, same session (fink_1 / vlm_ds_1)", A("fink_1")["median"] / A("vlm_ds_1")["median"],
          2.7, 2.3, 3.2)
    print(f"  the same in aggregate tok/s: {A('fink_1')['aggregate'] / A('vlm_ds_1')['aggregate']:.2f}")
if A("vlm_ds_1"):
    print(f"README's fastink 96.5 / vlm_ds_1: {96.5 / A('vlm_ds_1')['median']:.2f}")
if A("vlm_ds_1") and A("vlm_1"):
    print(f"mlx-vlm + DSpark / plain, same session: {A('vlm_ds_1')['median'] / A('vlm_1')['median']:.2f} (median), "
          f"{A('vlm_ds_1')['aggregate'] / A('vlm_1')['aggregate']:.2f} (aggregate); refuted if <= 1")
if A("vlm_ds_1") and A("vlm_ds_2"):
    a, b = A("vlm_ds_1")["median"], A("vlm_ds_2")["median"]
    print(f"A/A: vlm_ds_1 {a:.1f} vs vlm_ds_2 {b:.1f}: {100 * abs(a - b) / a:.1f}% apart (README gives both if > 3%); "
          f"aggregate {100 * abs(A('vlm_ds_1')['aggregate'] - A('vlm_ds_2')['aggregate']) / A('vlm_ds_1')['aggregate']:.1f}%")
for run, ref, old in (("fink_1", 96.5, "readme_fastink"), ("vlm_1", 22.3, "readme_mlxvlm")):
    if A(run):
        dev = 100 * (A(run)["median"] - ref) / ref
        print(f"control {run}: {A(run)['median']:.1f} vs README {ref}: {dev:+.1f}% ({'within' if abs(dev) <= 5 else 'OFF BY MORE THAN'} 5%)")
        if A(old):
            same = sum(A(run)["lens"].get(t) == n for t, n in A(old)["lens"].items())
            print(f"  replies of the same length as the README run: {same} of {len(A(old)['lens'])} (seeded sampling replays them)")
if A("vlm_ds_1") and A("vlm_ds_2"):
    same = sum(A("vlm_ds_2")["lens"].get(t) == n for t, n in A("vlm_ds_1")["lens"].items())
    print(f"vlm_ds_2 replies of the same length as vlm_ds_1: {same} of {len(A('vlm_ds_1')['lens'])}")
