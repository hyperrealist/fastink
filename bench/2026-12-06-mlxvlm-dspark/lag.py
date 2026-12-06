"""Whole-machine power lags the SoC counters: the check behind the README's whole-machine row and footnote 7.

usage: python3 -I bench/2026-12-06-mlxvlm-dspark/lag.py

For each run with agent turns (Dec 5 in bench/2026-12-05-engines, Dec 6 in data/ here), from the 1 Hz telemetry:
  lag corr   correlation of the second-to-second changes in sys_w (SMC PSTR, whole machine) at sample i + lag with
             the changes in gpu_w + cpu_w + dram_w (IOReport, SoC) at sample i, for lags -2..3; the peak is the lag
  window     decode window per reply (s): median and shortest
  per reply  how many replies come out with less whole-machine than SoC energy over their own decode window,
             reading sys_w 0, 1 or 2 s earlier (impossible if both counters were aligned: the SoC is inside the
             machine)
  all tokens whole-machine J/token over all decode windows, at each shift; and lag-free: SoC energy plus the rest
             of the machine's power (sys_w at the peak lag minus SoC, median inside decode windows of at least 8 s,
             3 s from either end) times decode time (tools/engine_charts.py, rest_of_machine()). sys_w is one PSTR
             reading per sample, the SoC counters a mean over the second before it
  fan        median fan speed (sum of fans, rpm) in decode windows
  vs lag-free  whole-machine J/token read at 1, 1.5 and 2 s, relative to the lag-free figure; and DRAM power (W)
             in the decode windows
  edges      (fifth review) read at 0 s against lag-free over all tokens; per reply, whether the 0 s reading is
             below or above the reading at the peak lag; CPU + GPU + DRAM power in the 3 s before the decode windows
             and inside them (medians): which way an unlagged reading errs depends on which is higher
  rest +-1   (fifth review) the rest-of-machine median at the peak lag minus and plus 1 s, and how many samples and
             windows of at least 8 s it rests on
At the end (fourth review): the peak lag of every power file of both days, agent runs or not; and a straight-line
fit of the rest of the machine's power against DRAM power, over all runs and over the other engines' runs only,
with what the latter predicts for fastink's (a pattern found in these data: a hypothesis, not a result). Fifth
review: the range of the 1.5 s reading over all runs, the two DRAM groups, and the fit without its leverage point.
Sixth review: per run, when it ran and macOS's thermal pressure in its decode windows (as summary.py), the die
temperature there (median), and the rest-of-machine median over every reading inside the decode windows (no 8 s or
3 s rule) with the J/token it gives; at the end, the same fit against die temperature.
Seventh review: per run, CPU + GPU + DRAM J/token over whole turns (request sent to last token, so prefill counted;
per reply token, median over replies and over all tokens) and, for seeds 2-3 (the same prompts again), the median
time to first token and the prompt tokens served from the engine's cache; at the end, fastink against each engine
of the same day, decode only and whole turn; and the rest of the machine's correlation with the median in decode
windows of every quantity the telemetry records, over the other engines' runs (exploratory: six runs); and the
Dec 5 -> Dec 6 change of the lag-free figure for mlx-vlm and fastink, split exactly into the rest of the machine
(its change at the mean of 1 / tok/s), speed (1 / tok/s at the mean rest) and CPU + GPU + DRAM, with how the
rest-of-machine change moves with the reading (every reading in the windows, the peak lag -1 and +1 s).
Tenth review (at the end): the first-token boundary's effect on the decode-only ratios; whole turns on the whole
machine (an estimate); each run's first turn, whose request follows the unrecorded warm-up with no pause; and the end
edge against a draw that drops at once at the last token.
For the DSpark runs, each reply's round time (decode seconds / draft_rounds) and tokens per round against its
acceptance, from mlx-vlm's server_timings. Standard library only.
"""
import glob
import gzip
import json
import os
import re
import time
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from engine_charts import REST_MIN_WINDOW, rest_of_machine  # noqa: E402 (standard library only, as this file)

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "..", "2026-12-05-engines")
NEW = os.path.join(HERE, "data")
RUNS = [(OLD, "e_fastink"), (OLD, "e_fastink_plain"), (OLD, "e_mlxvlm"), (OLD, "e_llama_plain_32k_r2"), (OLD, "e_llama_dspark_nocram"),
        (NEW, "vlm_ds_1"), (NEW, "fink_1"), (NEW, "vlm_1"), (NEW, "vlm_ds_2")]
SOC = ("gpu_w", "cpu_w", "dram_w")
SHIFTS = (0, 1, 2, 3)


def jsonl(p):
    for q in (p, p + ".gz"):
        if os.path.exists(q):
            return [json.loads(l) for l in (gzip.open(q, "rt") if q.endswith(".gz") else open(q)) if l.strip()]
    return []


def integrate(power, a, b, keys, shift=0.0):
    """As tools/engine_charts.py's energy(): each sample is the mean over the second before it, pro-rated."""
    e = 0.0
    for p, q in zip(power, power[1:]):
        lo, hi = max(a, p["t"] - shift), min(b, q["t"] - shift)
        if hi > lo:
            e += (hi - lo) * sum(q.get(k) or 0.0 for k in keys)
    return e


def socw(q):
    return sum(q.get(k) or 0.0 for k in SOC)


def edge(power, t, side, busy):
    """Ninth review. The sample that straddles a window edge at t is pro-rated by integrate() as if the power were the
    same on both sides of t. Where the other side is the harness's pause between requests (side "end": after a turn's
    last token; "start": before its request), take that part at the level of the neighbouring whole sample, which lies
    inside the pause. Returns (J to add to the pro-rated energy, the neighbour's CPU + GPU + DRAM W), or None when the
    neighbour overlaps a request (busy: [(start, last token)] of every request in the run)."""
    i = next((i for i in range(1, len(power)) if power[i - 1]["t"] < t <= power[i]["t"]), None)
    if i is None:
        return None
    q = power[i]
    if side == "end":
        if i + 1 >= len(power):
            return None
        o, lo, hi, out = power[i + 1], q["t"], power[i + 1]["t"], q["t"] - t
    else:
        if i < 2:
            return None
        o, lo, hi, out = power[i - 1], power[i - 2]["t"], power[i - 1]["t"], t - power[i - 1]["t"]
    if any(a < hi and lo < b for a, b in busy):
        return None
    return (socw(q) - socw(o)) * out, socw(o)


def first_token(power, f, start, end):
    """Ninth review. The sample that straddles the first token f is part prefill, part decode, and integrate() splits it
    pro rata. Estimate the decode part with the prefill side taken at the level of the whole sample before it (when
    that sample lies inside prefill), and with the decode side taken at the level of the whole sample after it (when
    that lies inside decode). Returns (J to add to the pro-rated decode energy by the first estimate, by the second),
    each None when its neighbour isn't a whole sample on its side."""
    i = next((i for i in range(1, len(power)) if power[i - 1]["t"] < f <= power[i]["t"]), None)
    if i is None:
        return None, None
    q, p = power[i], power[i - 1]
    pro = socw(q) * (q["t"] - f)
    a = b = None
    if i >= 2 and power[i - 2]["t"] >= start:
        a = socw(q) * (q["t"] - p["t"]) - socw(p) * (f - p["t"]) - pro
    if i + 1 < len(power) and power[i + 1]["t"] <= end:
        b = socw(power[i + 1]) * (q["t"] - f) - pro
    return a, b


def corr(x, y):
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return num / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


fit = []   # (run, DRAM W, rest of machine W)
turn = {}  # run: (decode J/tok median, all; whole-turn J/tok median, all), CPU + GPU + DRAM
turns = {}  # run: per turn, CPU + GPU + DRAM J in prefill (request to first token), decode, and the 2 s after
edges = {}  # run: per turn, ninth review: edge(request, "start"), edge(last token, "end"), decode tokens - 1, decode s
rests = {}  # run: lag-free rest of machine W
bounds = {}  # run: per turn, ninth review: first_token() at the prefill / decode boundary
covs = {}  # run: {quantity: median in decode windows}
tdie = {}  # run: median die temperature in decode windows (C)
split = {}  # run: lag-free parts (CPU + GPU + DRAM J/tok over all tokens, rest W and its other readings, tok/s)
at15 = []  # (run, 1.5 s reading against lag-free)
for d, run in RUNS:
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl"))
            if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    if not power or not rows:
        print(f"{run}: no data")
        continue
    soc = [sum(q.get(k) or 0.0 for k in SOC) for q in power]
    sysw = [q.get("sys_w") or 0.0 for q in power]
    ds = [b - a for a, b in zip(soc, soc[1:])]
    dy = [b - a for a, b in zip(sysw, sysw[1:])]
    lags = {}
    for lag in range(-2, 4):
        idx = range(max(0, -lag), min(len(ds), len(dy) - lag))
        lags[lag] = corr([ds[i] for i in idx], [dy[i + lag] for i in idx])
    win = [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in rows]
    toks = sum(r["completion_tokens"] - 1 for r in rows)
    soc_e = [integrate(power, a, b, SOC) for a, b in win]
    below, allt, per = [], [], {}
    for sh in SHIFTS:
        sys_e = [integrate(power, a, b, ("sys_w",), sh) for a, b in win]
        per[sh] = sys_e
        below.append(sum(y < s for s, y in zip(soc_e, sys_e)))
        allt.append(sum(sys_e) / toks)
    fans = [sum(q["fan"]) if isinstance(q.get("fan"), list) else q.get("fan") for q in power
            if any(a <= q["t"] <= b for a, b in win) and q.get("fan")]
    dec = [r["decode_s"] for r in rows]
    peak = max(lags, key=lags.get)
    print(f"{run}: lag corr " + " ".join(f"{k:+d}:{v:.2f}" for k, v in lags.items()) + f" (peak {peak:+d} s)")
    inw = [q for q in power if any(a <= q["t"] <= b for a, b in win)]  # as summary.py's in_windows()
    therm = [sum(q.get("therm") == k for q in inw) for k in (0, 1, 2)]
    t0, t1 = min(r["t_start"] for r in rows), max(r["t_start"] + r["ttft"] + r["decode_s"] for r in rows)
    print(f"  ran {time.strftime('%b %d %H:%M', time.localtime(t0))}-{time.strftime('%H:%M', time.localtime(t1))}; "
          f"thermal pressure in decode windows nominal/moderate/heavy {'/'.join(map(str, therm))}")
    td = [q["t_die"] for q in inw if q.get("t_die") is not None]
    if td:
        tdie[run] = st.median(td)
    print(f"  window median {st.median(dec):.1f} s, shortest {min(dec):.1f} s; replies with sys < SoC at shift "
          + "/".join(map(str, SHIFTS)) + " s: " + "/".join(map(str, below)) + f" of {len(rows)}")
    print(f"  all tokens: SoC {sum(soc_e) / toks:.3f} J/tok; sys " + " / ".join(f"{x:.3f}" for x in allt)
          + f" J/tok (ratio {min(allt) / (sum(soc_e) / toks):.2f}-{max(allt) / (sum(soc_e) / toks):.2f}); "
          f"fan median {st.median(fans) if fans else '-'} rpm")
    rest, nrest = rest_of_machine(power, win, max(0, peak))
    if rest is not None:
        lf = (sum(soc_e) + rest * sum(dec)) / toks
        print(f"  lag-free: rest of machine {rest:.2f} W (median of {nrest} samples), {lf:.3f} J/tok, "
              f"{lf * toks / sum(dec):.1f} W; at the peak lag {allt[peak] if 0 <= peak < len(allt) else float('nan'):.3f} J/tok; "
              f"ratio to SoC {lf / (sum(soc_e) / toks):.2f} lag-free")
        at = [sum(integrate(power, a, b, ("sys_w",), sh) for a, b in win) / toks for sh in (1.0, 1.5, 2.0)]
        dram = sum(integrate(power, a, b, ("dram_w",)) for a, b in win) / sum(dec)
        print("  vs lag-free at 1 / 1.5 / 2 s: " + " / ".join(f"{x:.3f} ({x / lf - 1:+.1%})" for x in at)
              + f"; DRAM {dram:.2f} W in decode windows")
        fit.append((run, dram, rest))
        allr = [power[i + max(0, peak)]["sys_w"] - sum(q.get(k) or 0.0 for k in SOC) for i, q in enumerate(power)
                if any(a <= q["t"] <= b for a, b in win) and i + max(0, peak) < len(power)
                and power[i + max(0, peak)].get("sys_w") is not None]
        ra = st.median(allr)
        print(f"  every reading in the windows: rest of machine {ra:.2f} W (median of {len(allr)}), "
              f"{(sum(soc_e) + ra * sum(dec)) / toks:.3f} J/tok ({(sum(soc_e) + ra * sum(dec)) / toks / lf - 1:+.1%} "
              f"against lag-free); die temperature {tdie.get(run, float('nan')):.1f} C (median)")
        at15.append((run, at[1] / lf - 1))
        pk = max(0, peak)
        lo0 = sum(x < y for x, y in zip(per[0], per[pk])); hi0 = sum(x > y for x, y in zip(per[0], per[pk]))
        pre = st.median(integrate(power, a - 3, a, SOC) / 3 for a, _ in win)
        ins = st.median(e / (b - a) for e, (a, b) in zip(soc_e, win))
        print(f"  edges: at 0 s {allt[0]:.3f} J/tok ({allt[0] / lf - 1:+.1%} against lag-free); per reply, 0 s below the "
              f"peak lag in {lo0} of {len(rows)}, above in {hi0}; CPU+GPU+DRAM {pre:.1f} W in the 3 s before decode "
              f"windows, {ins:.1f} W inside (medians)")
        side = {k: rest_of_machine(power, win, max(0, peak + k))[0] for k in (-1, 1)}
        moved = max(abs(v - rest) for v in side.values() if v is not None)
        split[run] = {"lf": lf, "soc": sum(soc_e) / toks, "rest": rest, "every": ra, "side": side,
                      "v": toks / sum(dec)}
        print(f"  rest +-1: {' / '.join('-' if side[k] is None else f'{side[k]:.2f}' for k in (-1, 1))} W at the peak lag "
              f"-1 / +1 s (largest change {moved:.2f} W); {nrest} samples, {sum(x >= REST_MIN_WINDOW for x in dec)} windows "
              f"of at least {REST_MIN_WINDOW:.0f} s")
    tw = [(r["t_start"], b) for r, (_, b) in zip(rows, win)]
    te = [integrate(power, a, b, SOC) for a, b in tw]
    ntok = [r["completion_tokens"] for r in rows]
    turn[run] = (st.median(e / n for e, n in zip(soc_e, ntok)), sum(soc_e) / sum(ntok),
                 st.median(e / n for e, n in zip(te, ntok)), sum(te) / sum(ntok))
    turns[run] = [{"test": r["test"], "seed": int(re.search(r"seed=(\d+)", r["test"]).group(1)),
                   "pre": integrate(power, a, f, SOC), "dec": e, "n": r["completion_tokens"],
                   "cached": r.get("cached_tokens") or 0, "prompt": r["prompt_tokens"],
                   "post": integrate(power, b, b + 2, SOC), "dur": r["ttft"] + r["decode_s"], "t0": r["t_start"]}
                  for r, (f, b), e, (a, _) in zip(rows, win, soc_e, tw)]
    busy = [(r["t_start"], r["t_start"] + (r["ttft"] + r["decode_s"] if r.get("decode_s") is not None else r.get("wall") or 0))
            for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl")) if r.get("t_start")]
    edges[run] = [(edge(power, r["t_start"], "start", busy), edge(power, b, "end", busy), r["completion_tokens"] - 1,
                   r["decode_s"]) for r, (_, b) in zip(rows, win)]
    bounds[run] = [first_token(power, f, r["t_start"], b) for r, (f, b) in zip(rows, win)]
    if rest is not None:
        rests[run] = rest
    rep = [r for r in rows if int(re.search(r"seed=(\d+)", r["test"]).group(1)) > 1]
    print(f"  whole turn: CPU+GPU+DRAM {turn[run][2]:.3f} J/tok median, {turn[run][3]:.3f} all tokens (decode only "
          f"{turn[run][0]:.3f}, {turn[run][1]:.3f}); seeds 2-3: time to first token {st.median(r['ttft'] for r in rep):.2f} s, "
          f"prompt tokens from cache {st.median(r.get('cached_tokens') or 0 for r in rep):.0f} of "
          f"{st.median(r['prompt_tokens'] for r in rep):.0f} (medians)")
    cv = {k: [q[k] for q in inw if isinstance(q.get(k), (int, float)) and not isinstance(q.get(k), bool)]
          for k in ("cpu_w", "gpu_w", "dram_w", "gpu_busy", "gpu_mhz", "t_die", "t_die_avg", "t_gpu", "t_cpu", "t_bat",
                    "load1", "swap_mb", "mem")}
    covs[run] = {k: st.median(v) for k, v in cv.items() if v}
    covs[run]["soc_w"] = st.median(sum(q.get(k) or 0.0 for k in SOC) for q in inw)
    covs[run]["fan"] = st.median(fans) if fans else float("nan")
    covs[run]["therm_share"] = sum(q.get("therm", 0) > 0 for q in inw) / len(inw)
    rounds = [(r["server_timings"]["draft_n_accepted"] / r["server_timings"]["draft_n"],
               1000 * r["decode_s"] / r["server_timings"]["draft_rounds"],
               (r["completion_tokens"] - 1) / r["server_timings"]["draft_rounds"])
              for r in rows if (r.get("server_timings") or {}).get("draft_rounds")]
    if rounds:
        ms = [m for _, m, _ in rounds]
        lo, hi = min(rounds), max(rounds)
        print(f"  DSpark rounds: {min(ms):.0f}-{max(ms):.0f} ms per round over all replies; lowest acceptance "
              f"{lo[0]:.0%}: {lo[1]:.0f} ms, {lo[2]:.2f} tokens/round; highest {hi[0]:.0%}: {hi[1]:.0f} ms, "
              f"{hi[2]:.2f} tokens/round")


def peak_lag(power):
    soc = [sum(q.get(k) or 0.0 for k in SOC) for q in power]
    sysw = [q.get("sys_w") or 0.0 for q in power]
    ds = [b - a for a, b in zip(soc, soc[1:])]
    dy = [b - a for a, b in zip(sysw, sysw[1:])]
    c = {}
    for lag in range(-2, 4):
        idx = range(max(0, -lag), min(len(ds), len(dy) - lag))
        c[lag] = corr([ds[i] for i in idx], [dy[i + lag] for i in idx])
    return max(c, key=c.get)


print("\npeak lag (s) of every power file with whole-machine power:")
for f in sorted(glob.glob(os.path.join(OLD, "power_*.jsonl*")) + glob.glob(os.path.join(NEW, "power_*.jsonl*"))):
    power = sorted(jsonl(f[:-3] if f.endswith(".gz") else f), key=lambda q: q["t"])
    if len(power) > 10 and all(q.get("sys_w") is not None for q in power):
        print(f"  {'Dec 5' if f.startswith(OLD) else 'Dec 6'} {os.path.basename(f).split('.')[0][6:]}: {peak_lag(power)}")


def line(pts):
    xs, ys = [x for _, x, _ in pts], [y for _, _, y in pts]
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b, corr(xs, ys)


if len(fit) > 2:
    a, b, r = line(fit)
    print(f"\nrest of machine = {a:.1f} W + {b:.2f} x DRAM W, r {r:.3f} over {len(fit)} runs")
    other = [p for p in fit if "fink" not in p[0] and "fastink" not in p[0]]
    a, b, r = line(other)
    print(f"over the other engines' {len(other)} runs only: {a:.1f} W + {b:.2f} x DRAM W, r {r:.3f}; for fastink's "
          "runs it predicts " + ", ".join(f"{n} {a + b * x:.1f} W (measured {y:.1f})" for n, x, y in fit
                                          if (n, x, y) not in other))
    fk = [x for n, x, _ in fit if (n, x) not in [(m, z) for m, z, _ in other]]
    print(f"DRAM W in decode windows: fastink {min(fk):.2f}-{max(fk):.2f}, the others {min(x for _, x, _ in other):.2f}-"
          f"{max(x for _, x, _ in other):.2f} (two groups; e_fastink and fink_1 are the same configuration)")
    lev = min(other, key=lambda p: p[1])
    a, b, r = line([p for p in other if p is not lev])
    print(f"the others without their lowest-DRAM run ({lev[0]}): r {r:.3f} over {len(other) - 1} runs")
    tf = [(n, tdie[n], y) for n, _, y in fit if n in tdie]
    to = [p for p in tf if "fink" not in p[0] and "fastink" not in p[0]]
    if len(to) > 2:
        a, b, r = line(to)
        r5 = line([p for p in to if p[0] != lev[0]])[2]
        print(f"against die temperature, the other engines' {len(to)} runs: {a:.1f} W + {b:.2f} x C, r {r:.3f} "
              f"(without {lev[0]}: {r5:.3f}); for fastink's runs it predicts "
              + ", ".join(f"{n} {a + b * x:.1f} W (measured {y:.1f})" for n, x, y in tf if (n, x, y) not in to))
if at15:
    lo, hi = min(at15, key=lambda p: p[1]), max(at15, key=lambda p: p[1])
    print(f"read at 1.5 s: {lo[1]:+.1%} ({lo[0]}) to {hi[1]:+.1%} ({hi[0]}) of lag-free over {len(at15)} runs")

same_day = [("e_fastink", "e_llama_plain_32k_r2"), ("e_fastink", "e_llama_dspark_nocram"), ("e_fastink", "e_mlxvlm"),
            ("fink_1", "vlm_1"), ("fink_1", "vlm_ds_1"), ("fink_1", "vlm_ds_2")]
print("\nfastink / the other engine, same day, CPU + GPU + DRAM J/token: decode only (median, all tokens) -> whole turn")
for a, b in same_day:
    if a in turn and b in turn:
        x, y = turn[a], turn[b]
        print(f"  {a} / {b}: {x[0] / y[0]:.4f}, {x[1] / y[1]:.4f} -> {x[2] / y[2]:.4f}, {x[3] / y[3]:.4f}")

# Eighth review: what else moves the whole-turn ratio (CPU + GPU + DRAM throughout)
print("\nwhole turn, seed 1 only (no engine served more than the shared prefix from cache): fastink / other, "
      "decode only (median, all tokens) -> whole turn")


def per_token(rows, whole):
    e = [o["pre"] + o["dec"] if whole else o["dec"] for o in rows]
    return st.median(x / o["n"] for x, o in zip(e, rows)), sum(e) / sum(o["n"] for o in rows)


for a, b in same_day:
    if a in turns and b in turns:
        A, B = ([o for o in turns[k] if o["seed"] == 1] for k in (a, b))
        (dm, da), (wm, wa), (dmb, dab), (wmb, wab) = per_token(A, 0), per_token(A, 1), per_token(B, 0), per_token(B, 1)
        print(f"  {a} / {b}: {dm / dmb:.3f}, {da / dab:.3f} -> {wm / wmb:.3f}, {wa / wab:.3f}")
print("prefill and decode energy over all turns (J), and fastink / other for each")
for a, b in same_day:
    if a in turns and b in turns:
        pa, pb = (sum(o["pre"] for o in turns[k]) for k in (a, b))
        da, db = (sum(o["dec"] for o in turns[k]) for k in (a, b))
        print(f"  {a} / {b}: prefill {pa:.0f} / {pb:.0f} = {pa / pb:.2f}; decode {da:.0f} / {db:.0f} = {da / db:.2f}")
fl, ll = "e_fastink", "e_llama_plain_32k_r2"
if fl in turns and ll in turns:
    rep = [o for o in turns[ll] if o["seed"] > 1]
    print(f"llama.cpp seeds 2-3: all but 4 prompt tokens from cache in {sum(o['prompt'] - o['cached'] == 4 for o in rep)} "
          f"of {len(rep)} turns; the others {sorted(o['cached'] for o in rep if o['prompt'] - o['cached'] != 4)} tokens")
    first = {re.sub(r"seed=\d+", "", o["test"]): o["pre"] for o in turns[ll] if o["seed"] == 1}
    cf = [dict(o, pre=first[re.sub(r"seed=\d+", "", o["test"])]) if o["seed"] > 1 else o for o in turns[ll]]
    (fm, fa), (lm, la) = per_token(turns[fl], 1), per_token(cf, 1)
    print(f"counterfactual, llama.cpp's seed-1 prefill energy in place of its seeds 2-3 (same prompt): fastink / llama.cpp "
          f"whole turn {fm / lm:.3f} median, {fa / la:.3f} all tokens")
print("per turn (the same prompts): fastink / other, total CPU + GPU + DRAM energy over the turns, median of per-turn "
      "ratios; reply tokens and replies at the 1024 cap")
for a, b in same_day:
    if a in turns and b in turns:
        mb = {o["test"]: o for o in turns[b]}
        pairs = [(o["pre"] + o["dec"], mb[o["test"]]["pre"] + mb[o["test"]]["dec"]) for o in turns[a] if o["test"] in mb]
        print(f"  {a} / {b}: {len(pairs)} turns, total {sum(x for x, _ in pairs) / sum(y for _, y in pairs):.3f}, median "
              f"{st.median(x / y for x, y in pairs):.3f}; tokens {sum(o['n'] for o in turns[a])} / "
              f"{sum(o['n'] for o in turns[b])}, at cap {sum(o['n'] >= 1024 for o in turns[a])} / "
              f"{sum(o['n'] >= 1024 for o in turns[b])}")
print("the 2 s after each turn's last token (not counted in the turn): CPU + GPU + DRAM median W, and fastink's excess "
      "over the other engine as a share of fastink's whole-turn energy")
for a, b in same_day:
    if a in turns and b in turns:
        wa, wb = (st.median(o["post"] / 2 for o in turns[k]) for k in (a, b))
        ex = sum(o["post"] for o in turns[a]) - sum(o["post"] for o in turns[b])
        print(f"  {a} / {b}: {wa:.1f} / {wb:.1f} W; excess {ex:.0f} J, {ex / sum(o['pre'] + o['dec'] for o in turns[a]):.1%}")
print("sensors in decode windows (medians): die / GPU / CPU C, fan rpm, thermal pressure moderate-or-heavy share")
for _, run in RUNS:
    if run in covs:
        c = covs[run]
        print(f"  {run}: {c.get('t_die', float('nan')):.2f} / {c.get('t_gpu', float('nan')):.2f} / "
              f"{c.get('t_cpu', float('nan')):.2f}, fan {c['fan']:.0f}, pressure {c['therm_share']:.0%}")

others = [n for n, _, _ in fit if "fink" not in n and "fastink" not in n]
if len(others) > 2:
    lev = min((p for p in fit if p[0] in others), key=lambda p: p[1])[0]
    rest_of = {n: y for n, _, y in fit}
    print(f"\nrest of machine against each quantity's median in decode windows (exploratory, {len(others)} runs; r5 "
          f"without {lev}); fastink's values last")
    for k in sorted(set.intersection(*(set(covs[n]) for n in others))):
        xs = [covs[n][k] for n in others]
        if max(xs) == min(xs):
            print(f"  {k:12s} constant over the others ({xs[0]})")
            continue
        r6 = corr(xs, [rest_of[n] for n in others])
        o5 = [n for n in others if n != lev]
        x5 = [covs[n][k] for n in o5]
        r5 = corr(x5, [rest_of[n] for n in o5]) if max(x5) > min(x5) else float("nan")
        print(f"  {k:12s} r {r6:+.2f}, r5 {r5:+.2f}; others {min(xs):.2f}-{max(xs):.2f}; fastink "
              + ", ".join(f"{covs[n][k]:.2f}" for n in covs if n not in others and k in covs[n]))
    print(f"  DRAM W against die temperature over the same {len(others)} runs: r "
          f"{corr([covs[n]['dram_w'] for n in others], [covs[n]['t_die'] for n in others]):+.2f}")

print("\nDec 5 -> Dec 6, lag-free whole-machine J/token over all tokens, split into rest of machine, speed and CPU + GPU + DRAM")
for a, b in (("e_mlxvlm", "vlm_1"), ("e_fastink", "fink_1")):
    if a in split and b in split:
        x, y = split[a], split[b]
        d = y["lf"] - x["lf"]
        r_eff = (y["rest"] - x["rest"]) * (1 / x["v"] + 1 / y["v"]) / 2
        v_eff = (x["rest"] + y["rest"]) / 2 * (1 / y["v"] - 1 / x["v"])
        s_eff = y["soc"] - x["soc"]
        print(f"  {a} -> {b}: {x['lf']:.4f} -> {y['lf']:.4f} J ({d / x['lf']:+.2%}); shares of the change: rest "
              f"{x['rest']:.2f} -> {y['rest']:.2f} W {r_eff / d:.0%}, speed {x['v']:.2f} -> {y['v']:.2f} tok/s "
              f"{v_eff / d:.0%}, CPU+GPU+DRAM {x['soc']:.4f} -> {y['soc']:.4f} J {s_eff / d:.0%}")
        alt = [("every reading", x["every"], y["every"])] + [
            (f"peak lag {k:+d} s", x["side"][k], y["side"][k]) for k in (-1, 1)
            if x["side"][k] is not None and y["side"][k] is not None]
        print("    rest-of-machine change by reading: lag-free " + f"{y['rest'] - x['rest']:+.2f} W; "
              + "; ".join(f"{n} {q - p:+.2f} W" for n, p, q in alt))

# Ninth review: edge energy. integrate() pro-rates the sample that straddles each window edge as if the power were the
# same on both sides; at a turn's last token the other side is the harness's 2 s pause, so the turn's last fraction of
# a second is counted at the pause's mean and the rest of that sample falls outside the turn. edge() takes the outside
# part at the level of the neighbouring whole sample in the pause (an estimate: that level is assumed to hold from the
# edge on). The decode window's start (first token) has prefill on the other side and is left as it was.
print("\nninth review, edges against the pause between requests (CPU + GPU + DRAM): turns with both edges / all; "
      "median W of the whole sample after the last token and before the request; end-edge J as a share of decode J, "
      "both edges as a share of whole-turn J")
fixed = {}
for _, run in RUNS:
    if run not in edges or run not in turns:
        continue
    E, T = edges[run], turns[run]
    ok = sum(s is not None and e is not None for s, e, _, _ in E)
    dec_fix = [o["dec"] + (e[0] if e else 0.0) for o, (_, e, _, _) in zip(T, E)]
    whole_fix = [o["pre"] + o["dec"] + (s[0] if s else 0.0) + (e[0] if e else 0.0) for o, (s, e, _, _) in zip(T, E)]
    fixed[run] = (dec_fix, whole_fix)
    after = [e[1] for _, e, _, _ in E if e]
    before = [s[1] for s, _, _, _ in E if s]
    end_share = sum(e[0] for _, e, _, _ in E if e) / sum(o["dec"] for o in T)
    both = sum((s[0] if s else 0.0) + (e[0] if e else 0.0) for s, e, _, _ in E) / sum(o["pre"] + o["dec"] for o in T)
    short = sum(dt < 1.0 for _, _, _, dt in E)
    print(f"  {run}: {ok}/{len(E)}; after {st.median(after):.2f} W, before {st.median(before):.2f} W; end edge "
          f"{end_share:+.1%} of decode, both {both:+.1%} of whole turn; decode windows under 1 s: {short}")
    m0 = st.median(o["dec"] / n for o, (_, _, n, _) in zip(T, E))
    m1 = st.median(x / n for x, (_, _, n, _) in zip(dec_fix, E))
    line9 = f"    decode J/tok, median over replies (as the README table): {m0:.3f} -> {m1:.3f} ({m1 / m0 - 1:+.1%})"
    if run in rests:
        toks9, dsec = sum(n for _, _, n, _ in E), sum(dt for _, _, _, dt in E)
        l0 = (sum(o["dec"] for o in T) + rests[run] * dsec) / toks9
        l1 = (sum(dec_fix) + rests[run] * dsec) / toks9
        line9 += f"; whole machine, lag-free, all tokens: {l0:.3f} -> {l1:.3f} ({l1 / l0 - 1:+.1%})"
    print(line9)
print("fastink / other, pro-rated -> edges fixed: decode only (median of J/(tokens - 1), all tokens); whole turn "
      "(median of J/tokens, all tokens); per turn (total, median); lag-free whole machine all tokens")
for a, b in same_day:
    if a not in fixed or b not in fixed:
        continue
    out = []
    for k in (0, 1):
        for w, xa, xb in ((0, fixed[a][0], fixed[b][0]), (1, fixed[a][1], fixed[b][1])):
            pa = [o["pre"] * w + o["dec"] for o in turns[a]]
            pb = [o["pre"] * w + o["dec"] for o in turns[b]]
            ea, eb = (pa, pb) if k == 0 else (xa, xb)
            na = [n if w == 0 else o["n"] for o, (_, _, n, _) in zip(turns[a], edges[a])]
            nb = [n if w == 0 else o["n"] for o, (_, _, n, _) in zip(turns[b], edges[b])]
            out.append((st.median(x / n for x, n in zip(ea, na)) / st.median(x / n for x, n in zip(eb, nb)),
                        (sum(ea) / sum(na)) / (sum(eb) / sum(nb))))
        mb = {o["test"]: i for i, o in enumerate(turns[b])}
        wa_, wb_ = (fixed[a][1], fixed[b][1]) if k else ([o["pre"] + o["dec"] for o in turns[a]],
                                                         [o["pre"] + o["dec"] for o in turns[b]])
        pr = [(wa_[i], wb_[mb[o["test"]]]) for i, o in enumerate(turns[a]) if o["test"] in mb]
        out.append((sum(x for x, _ in pr) / sum(y for _, y in pr), st.median(x / y for x, y in pr)))
    (d0, w0, t0), (d1, w1, t1) = out[:3], out[3:]
    lf = ""
    if a in rests and b in rests:
        def lfj(run, dec):
            return (sum(dec) + rests[run] * sum(dt for *_, dt in edges[run])) / sum(n for _, _, n, _ in edges[run])
        lf = (f"; lag-free {lfj(a, [o['dec'] for o in turns[a]]) / lfj(b, [o['dec'] for o in turns[b]]):.3f} -> "
              f"{lfj(a, fixed[a][0]) / lfj(b, fixed[b][0]):.3f}")
    print(f"  {a} / {b}: decode {d0[0]:.3f}, {d0[1]:.3f} -> {d1[0]:.3f}, {d1[1]:.3f}; whole turn {w0[0]:.3f}, "
          f"{w0[1]:.3f} -> {w1[0]:.3f}, {w1[1]:.3f}; per turn {t0[0]:.3f}, {t0[1]:.3f} -> {t1[0]:.3f}, {t1[1]:.3f}" + lf)
# Ninth review: the eighth review's counterfactual took llama.cpp's seed-1 prefill for its seeds 2-3, but its seed-1
# edit_tool turn was its first request (nothing cached; fastink served 604 tokens from cache there on seeds 2-3). Scale
# that one turn by what the 604-token system prefix saved llama.cpp + DSpark on the same prompt (seeds 2-3 / seed 1).
ld = "e_llama_dspark_nocram"
if fl in turns and ll in turns and ld in turns:
    def key(o):
        return re.sub(r"seed=\d+", "", o["test"])
    for o in turns[ll] + turns[ld]:
        if o["seed"] == 1 and o["cached"] == 0:
            print(f"  cold first request: {o['test']} in {'llama.cpp + DSpark' if o in turns[ld] else 'llama.cpp'}, "
                  f"prefill {o['pre']:.0f} J")
    cold = [o for o in turns[ld] if o["seed"] == 1 and o["cached"] == 0]
    warm = [o for o in turns[ld] if o["seed"] > 1 and key(o) == key(cold[0])]
    k = st.mean(o["pre"] for o in warm) / cold[0]["pre"]
    print(f"llama.cpp + DSpark, {key(cold[0]).strip()}: prefill {cold[0]['pre']:.0f} J cold, "
          f"{', '.join(f'{o['pre']:.0f}' for o in warm)} J with {sorted(o['cached'] for o in warm)} cached: x{k:.3f}")
    first = {key(o): o["pre"] * (k if o["cached"] == 0 else 1.0) for o in turns[ll] if o["seed"] == 1}
    cf = [dict(o, pre=first[key(o)]) if o["seed"] > 1 else o for o in turns[ll]]
    (fm, fa), (lm, la) = per_token(turns[fl], 1), per_token(cf, 1)
    print(f"counterfactual as the eighth review's, that turn scaled: fastink / llama.cpp whole turn {fm / lm:.3f} median, "
          f"{fa / la:.3f} all tokens (pro-rated edges)")
    fx, lx = fixed[fl][1], fixed[ll][1]
    ex = {o["test"]: x - o["pre"] - o["dec"] for o, x in zip(turns[ll], lx)}   # this turn's edge corrections
    cfx = [o["pre"] + o["dec"] + ex[o["test"]] for o in cf]
    nf, nl = [o["n"] for o in turns[fl]], [o["n"] for o in cf]
    print(f"  edges fixed: {st.median(x / n for x, n in zip(fx, nf)) / st.median(x / n for x, n in zip(cfx, nl)):.3f} "
          f"median, {(sum(fx) / sum(nf)) / (sum(cfx) / sum(nl)):.3f} all tokens")
print("ratios to four places (pro-rated -> edges fixed), decode only over all tokens:")
for a, b in same_day:
    if a in fixed and b in fixed:
        na, nb = sum(n for _, _, n, _ in edges[a]), sum(n for _, _, n, _ in edges[b])
        r0 = (sum(o["dec"] for o in turns[a]) / na) / (sum(o["dec"] for o in turns[b]) / nb)
        r1 = (sum(fixed[a][0]) / na) / (sum(fixed[b][0]) / nb)
        print(f"  {a} / {b}: {r0:.4f} -> {r1:.4f}")
print("J/token to three places (pro-rated -> edges fixed): CPU + GPU + DRAM median over replies; whole machine lag-free")
for _, run in RUNS:
    if run in fixed:
        E, T = edges[run], turns[run]
        m0 = st.median(o["dec"] / n for o, (_, _, n, _) in zip(T, E))
        m1 = st.median(x / n for x, (_, _, n, _) in zip(fixed[run][0], E))
        w = ""
        if run in rests:
            t9, ds = sum(n for _, _, n, _ in E), sum(dt for *_, dt in E)
            w = (f"; {(sum(o['dec'] for o in T) + rests[run] * ds) / t9:.4f} -> "
                 f"{(sum(fixed[run][0]) + rests[run] * ds) / t9:.4f}")
        print(f"  {run}: {m0:.4f} -> {m1:.4f}{w}")
print("ninth review, the first-token boundary (prefill / decode) inside a turn: turns with a whole prefill sample before "
      "it / with a whole decode sample after it; J added to those turns' decode energy as a share of it, by each estimate")
for _, run in RUNS:
    if run in bounds and run in turns:
        B, T = bounds[run], turns[run]
        ra = [(x, o["dec"]) for (x, _), o in zip(B, T) if x is not None]
        rb = [(y, o["dec"]) for (_, y), o in zip(B, T) if y is not None]
        sa = f"{sum(x for x, _ in ra) / sum(d for _, d in ra):+.1%}" if ra else "-"
        sb = f"{sum(y for y, _ in rb) / sum(d for _, d in rb):+.1%}" if rb else "-"
        print(f"  {run}: {len(ra)} / {len(rb)} of {len(T)}; {sa} / {sb}")
print("edges fixed, CPU + GPU + DRAM: decode W (all decode windows) and J/token over all tokens; whole machine lag-free W "
      "(pro-rated -> fixed)")
for _, run in RUNS:
    if run in fixed:
        E, T = edges[run], turns[run]
        ds, t9 = sum(dt for *_, dt in E), sum(n for _, _, n, _ in E)
        d0, d1 = sum(o["dec"] for o in T), sum(fixed[run][0])
        w = f"; whole machine {(d0 + rests[run] * ds) / ds:.1f} -> {(d1 + rests[run] * ds) / ds:.1f} W" if run in rests else ""
        print(f"  {run}: {d0 / ds:.2f} -> {d1 / ds:.2f} W; {d0 / t9:.4f} -> {d1 / t9:.4f} J/tok{w}")
print("whole turn, fastink / other, to four places (pro-rated -> edges fixed): median, all tokens")
for a, b in same_day:
    if a in fixed and b in fixed:
        def m_all(run, e):
            ns = [o["n"] for o in turns[run]]
            return st.median(x / n for x, n in zip(e, ns)), sum(e) / sum(ns)
        p_a, p_b = (m_all(k, [o["pre"] + o["dec"] for o in turns[k]]) for k in (a, b))
        f_a, f_b = m_all(a, fixed[a][1]), m_all(b, fixed[b][1])
        print(f"  {a} / {b}: {p_a[0] / p_b[0]:.4f}, {p_a[1] / p_b[1]:.4f} -> {f_a[0] / f_b[0]:.4f}, {f_a[1] / f_b[1]:.4f}")

print("tenth review, the first-token boundary in the ratios: fastink / other, decode only, end edges fixed; the sample "
      "holding the first token pro rata -> by first_token()'s first / second estimate; median over replies, all tokens")


def dec_fig(run, k):
    dec = [x + ((bd[k] or 0.0) if k is not None else 0.0) for x, bd in zip(fixed[run][0], bounds[run])]
    ns = [n for _, _, n, _ in edges[run]]
    return st.median(e / n for e, n in zip(dec, ns)), sum(dec) / sum(ns)


for a, b in same_day:
    if a in fixed and b in fixed:
        r = {k: [x / y for x, y in zip(dec_fig(a, k), dec_fig(b, k))] for k in (None, 0, 1)}
        print(f"  {a} / {b}: median {r[None][0]:.4f} -> {r[0][0]:.4f} ({r[0][0] / r[None][0] - 1:+.1%}) / {r[1][0]:.4f} "
              f"({r[1][0] / r[None][0] - 1:+.1%}); all {r[None][1]:.4f} -> {r[0][1]:.4f} ({r[0][1] / r[None][1] - 1:+.1%}) / "
              f"{r[1][1]:.4f} ({r[1][1] / r[None][1] - 1:+.1%})")
print("tenth review, whole turns on the whole machine, an ESTIMATE: CPU + GPU + DRAM over whole turns (edges fixed) plus "
      "the lag-free rest of the machine times the turns' time (request to last token), i.e. the rest taken to draw in "
      "prefill what it drew in decode (not checked); J per reply token over all tokens, fastink / other")


def wm_turn(run):
    return (sum(fixed[run][1]) + rests[run] * sum(o["dur"] for o in turns[run])) / sum(o["n"] for o in turns[run])


for a, b in same_day:
    if a in fixed and b in fixed and a in rests and b in rests:
        print(f"  {a} / {b}: {wm_turn(a):.3f} / {wm_turn(b):.3f} J = {wm_turn(a) / wm_turn(b):.3f}")
print("tenth review, each run's first turn: its request follows the unrecorded warm-up with no pause "
      "(tools/engine_compare.py sleeps 2 s only after recorded requests), so edge() took the warm-up's tail for pause. "
      "CPU + GPU + DRAM W of the sample before that request; whole turn fastink / other (median; all tokens) with that "
      "edge estimate -> without it")
first = {}
for _, run in RUNS:
    if run in fixed:
        k = min(range(len(turns[run])), key=lambda i: turns[run][i]["t0"])
        s0 = edges[run][k][0]
        w = list(fixed[run][1])
        w[k] -= s0[0] if s0 else 0.0
        first[run] = w
        print(f"  {run}: first turn {turns[run][k]['test']}; sample before its request "
              f"{'-' if not s0 else f'{s0[1]:.1f} W'}")
for a, b in same_day:
    if a in first and b in first:
        def mw(run, e):
            ns = [o["n"] for o in turns[run]]
            return st.median(x / n for x, n in zip(e, ns)), sum(e) / sum(ns)
        x0, y0 = mw(a, fixed[a][1]), mw(b, fixed[b][1])
        x1, y1 = mw(a, first[a]), mw(b, first[b])
        print(f"  {a} / {b}: {x0[0] / y0[0]:.4f}; {x0[1] / y0[1]:.4f} -> {x1[0] / y1[0]:.4f}; {x1[1] / y1[1]:.4f}")
print("tenth review, the end edge against a draw that drops at once at the last token (the reply's part of the "
      "straddling sample at the level of the whole sample before it), on the turns where the two samples before it lie "
      "in decode: decode J by edge() and pro rata, relative to that")
for d, run in RUNS:
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl"))
            if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    if not power or not rows:
        continue
    fx = pr = dr = 0.0
    n = 0
    for r in rows:
        f = r["t_start"] + r["ttft"]
        b = f + r["decode_s"]
        i = next((i for i in range(1, len(power)) if power[i - 1]["t"] < b <= power[i]["t"]), None)
        if i is None or i + 1 >= len(power) or i < 2 or power[i - 1]["t"] < f or power[i - 2]["t"] < f:
            continue
        q, o, p = power[i], power[i + 1], power[i - 1]
        e = integrate(power, f, b, SOC)
        pr += e
        fx += e + (socw(q) - socw(o)) * (q["t"] - b)
        dr += integrate(power, f, p["t"], SOC) + socw(p) * (b - p["t"])
        n += 1
    if n:
        print(f"  {run}: {n} of {len(rows)} turns; edge() {fx / dr - 1:+.2%}, pro rata {pr / dr - 1:+.2%}")

# ---- eleventh review (2026-12-06): checks of the README's footnote 7, method note and energy paragraph ----
print("\neleventh review, reading the counter at a fixed shift and at each run's peak lag, against the row's figure "
      "(lag-free, edges fixed) and against the pro rata lag-free figure that summary.json uses")
row_wm, lagged, lo12, lo15 = {}, {}, [], []
for d, run in RUNS:
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl"))
            if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    if not power or not rows or run not in fixed or run not in rests:
        continue
    win = [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in rows]
    E, T = edges[run], turns[run]
    toks, dsec = sum(n for _, _, n, _ in E), sum(dt for _, _, _, dt in E)
    l0 = (sum(o["dec"] for o in T) + rests[run] * dsec) / toks
    l1 = (sum(fixed[run][0]) + rests[run] * dsec) / toks
    pk = max(0, peak_lag(power))
    at = {sh: sum(integrate(power, a, b, ("sys_w",), sh) for a, b in win) / toks for sh in (1.0, 1.5, 2.0, float(pk))}
    row_wm[run], lagged[run] = l1, pk
    lo12 += [at[1.0] / l1 - 1, at[2.0] / l1 - 1]
    lo15.append(at[1.5] / l1 - 1)
    print(f"  {run}: row {l1:.4f}, pro rata {l0:.4f} J/tok; at 1 / 1.5 / 2 s against the row "
          + " / ".join(f"{at[s] / l1 - 1:+.1%}" for s in (1.0, 1.5, 2.0))
          + f"; at its peak lag ({pk} s) {at[float(pk)] / l1 - 1:+.1%} against the row, {at[float(pk)] / l0 - 1:+.1%} pro rata")
print(f"  over all runs, at 1 or 2 s: {min(lo12):+.1%} to {max(lo12):+.1%} of the row; at 1.5 s {min(lo15):+.1%} to "
      f"{max(lo15):+.1%}")


def dec_med(run, k):  # decode-only median over replies of J/(tokens - 1): k 0 pro rata, 1 edges fixed
    xs = [o["dec"] for o in turns[run]] if k == 0 else fixed[run][0]
    return st.median(x / n for x, (_, _, n, _) in zip(xs, edges[run]))


print("eleventh review, decode-only medians: fastink's share in the charts as drawn (pro rata; the 'fastink' bar is "
      "e_fastink, Dec 5, against every other bar, per tools/engine_charts.py CONFIGS) against the text (same day, "
      "edges fixed); and the same-day pairs pro rata against edges fixed")
for bar, (a_txt, b) in (("llama.cpp", ("e_fastink", "e_llama_plain_32k_r2")),
                        ("llama.cpp + DSpark", ("e_fastink", "e_llama_dspark_nocram")),
                        ("mlx-vlm", ("e_fastink", "e_mlxvlm")), ("mlx-vlm + DSpark", ("fink_1", "vlm_ds_1"))):
    ch = dec_med("e_fastink", 0) / dec_med(b, 0)
    tx = dec_med(a_txt, 1) / dec_med(b, 1)
    print(f"  {bar} ({b}): chart {ch:.4f}, text {tx:.4f} ({a_txt}), chart {ch / tx - 1:+.1%} against the text")
for a, b in same_day:
    p, f = dec_med(a, 0) / dec_med(b, 0), dec_med(a, 1) / dec_med(b, 1)
    print(f"  same day {a} / {b}: pro rata {p:.4f}, edges fixed {f:.4f} ({p / f - 1:+.1%})")

print("eleventh review, coverage of the drop-at-once check (two samples before the last token inside decode): "
      "turns in / out, and the end edge's J (edge()) as a share of those turns' pro rata decode J")
for d, run in RUNS:
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl"))
            if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    if not power or not rows or run not in edges:
        continue
    acc = {True: [0, 0.0, 0.0, []], False: [0, 0.0, 0.0, []]}
    for r, o, (_, e, _, dt) in zip(rows, turns[run], edges[run]):
        f = r["t_start"] + r["ttft"]
        b = f + r["decode_s"]
        i = next((i for i in range(1, len(power)) if power[i - 1]["t"] < b <= power[i]["t"]), None)
        ok = not (i is None or i + 1 >= len(power) or i < 2 or power[i - 1]["t"] < f or power[i - 2]["t"] < f)
        x = acc[ok]
        x[0] += 1; x[1] += e[0] if e else 0.0; x[2] += o["dec"]; x[3].append(dt)
    tot = acc[True][1] + acc[False][1]
    out = acc[False]
    print(f"  {run}: checked {acc[True][0]}, edge {acc[True][1] / acc[True][2]:+.1%}; not checked {out[0]}"
          + (f", edge {out[1] / out[2]:+.1%}, {out[1] / tot:.0%} of the run's end-edge J, decode {min(out[3]):.2f}–"
             f"{max(out[3]):.2f} s" if out[0] else ""))

print("eleventh review, whole turn (CPU + GPU + DRAM, edges fixed) by sending: seed 1 (both engines reused only the "
      "shared prefix) against seeds 2-3; fastink / llama.cpp, median over replies and all tokens; reply tokens")
for a, b in same_day[:2]:
    def part(run, keep):
        xs = [(w, o["n"]) for w, o in zip(fixed[run][1], turns[run]) if keep(o["seed"])]
        return st.median(x / n for x, n in xs), sum(x for x, _ in xs) / sum(n for _, n in xs), sum(n for _, n in xs)
    for name, keep in (("seed 1", lambda s: s == 1), ("seeds 2-3", lambda s: s > 1)):
        x, y = part(a, keep), part(b, keep)
        print(f"  {a} / {b}, {name}: median {x[0] / y[0]:.3f}, all tokens {x[1] / y[1]:.3f}; tokens {x[2]} / {y[2]}")

print("eleventh review, the rest of the machine (sys_w at the run's peak lag minus CPU + GPU + DRAM) in prefill and in "
      "decode, readings at least 1 s inside windows of at least 4 s (median, readings); and the counter read directly "
      "over whole turns (request to last token), fastink / other, at 1 / 1.5 / 2 s and at each run's peak lag")
direct = {}
for d, run in RUNS:
    power = sorted(jsonl(os.path.join(d, f"power_{run}.jsonl")), key=lambda q: q["t"])
    rows = [r for r in jsonl(os.path.join(d, f"cmp_{run}.jsonl"))
            if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    if not power or not rows:
        continue
    pk = max(0, peak_lag(power))

    def rest_in(wins):
        v = [power[i + pk]["sys_w"] - socw(q) for i, q in enumerate(power)
             if i + pk < len(power) and power[i + pk].get("sys_w") is not None
             and any(b - a >= 4.0 and a + 1.0 <= q["t"] <= b - 1.0 for a, b in wins)]
        return (st.median(v), len(v)) if v else (float("nan"), 0)
    pre = rest_in([(r["t_start"], r["t_start"] + r["ttft"]) for r in rows])
    dec = rest_in([(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in rows])
    n = sum(r["completion_tokens"] for r in rows)
    tw = [(r["t_start"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in rows]
    direct[run] = {sh: sum(integrate(power, a, b, ("sys_w",), sh) for a, b in tw) / n for sh in (1.0, 1.5, 2.0)}
    direct[run]["peak"] = sum(integrate(power, a, b, ("sys_w",), float(pk)) for a, b in tw) / n
    print(f"  {run}: rest in prefill {pre[0]:.1f} W ({pre[1]}), in decode {dec[0]:.1f} W ({dec[1]}); whole-turn "
          f"whole machine {direct[run]['peak']:.3f} J/tok at its peak lag ({pk} s)")
for a, b in same_day:
    x, y = direct[a], direct[b]
    print(f"  {a} / {b}: " + " / ".join(f"{x[s] / y[s]:.3f}" for s in (1.0, 1.5, 2.0))
          + f"; each at its peak lag {x['peak'] / y['peak']:.3f}")
