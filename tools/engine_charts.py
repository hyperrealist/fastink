"""Summarise tools/engine_compare.py results and draw the README charts as SVG (light and dark variants).

usage: python3 tools/engine_charts.py RESULTS_DIR CHART_DIR
  RESULTS_DIR holds, per run (one server start): cmp_<run>.jsonl (engine_compare.py output), and optionally
  power_<run>.jsonl (fastink.telemetry samples), mem_<run>.jsonl (memory samples: t, swap_gb, avail_gb,
  wired_gb, engine_rss_gb, killed) and notes.json ({config: {"at": N, "why": [...], "short": "..."}} for limits
  seen outside the request log, e.g. a server that could not start; "os_killed": {run: why} for runs whose
  server macOS killed, as its system log shows). Any .jsonl may be gzipped (.jsonl.gz).
  CONFIGS says which runs make up each configuration; a run named DIR/NAME is read from DIR (relative to
  RESULTS_DIR) as cmp_NAME.jsonl and so on, for a run recorded in another bench folder. Writes RESULTS_DIR/summary.json and
  CHART_DIR/<chart>-{light,dark}.svg. Standard library only.

Spread: each context length is measured with 3 different prompts; charts show the median and whiskers from
the lowest to the highest. A length where a request failed, or swap grew by SWAP_GB or more during it, ends
that configuration's line: the chart marks where it stopped and why. In a replayed session, swap counts from
before its first turn, since each turn builds on the last. Requests after the first failed one in a
run are not counted, since the server may be broken by then (mlx-vlm answers every later request with a 500
after a Metal out-of-memory error); the summary says how many were dropped."""
import gzip, json, math, os, statistics, sys

# configuration -> (engine, label on charts, speculative decoding?, runs). Colour follows the engine.
CONFIGS = {
    "fastink": ("fastink", "fastink", True, ["e_fastink", "e_fastink_long"]),
    "fastink_plain": ("fastink", "fastink, no drafter", False, ["e_fastink_plain"]),
    "llama_dspark": ("llama.cpp", "llama.cpp + DSpark drafter", True, ["e_llama_dspark_nocram"]),
    "llama_plain": ("llama.cpp", "llama.cpp", False, ["e_llama_plain_32k_r2", "e_llama_plain_64k_r2"]),
    "llama_nocram": ("llama.cpp", "llama.cpp, --cache-ram 0", False, ["e_llama_nocram", "e_llama_nocram_96k"]),
    "llama_q8": ("llama.cpp", "llama.cpp, 8-bit KV", False, ["e_llama_q8_nocram"]),
    "mlxvlm": ("mlx-vlm", "mlx-vlm", False, ["e_mlxvlm", "e_mlxvlm_short", "e_mlxvlm_fresh", "e_mlxvlm_sess"]),
    "mlxvlm_dspark": ("mlx-vlm", "mlx-vlm + DSpark drafter", True, ["../2026-12-06-mlxvlm-dspark/data/vlm_ds_1"]),
    "mlxvlm_ps512": ("mlx-vlm", "mlx-vlm, prefill step 512", False, ["e_mlxvlm_ps512", "e_mlxvlm_ps512_long"]),
    "mlxvlm_apc": ("mlx-vlm", "mlx-vlm, prefix cache on", False, ["e_mlxvlm_apc"]),
    "mlxvlm_apc512": ("mlx-vlm", "mlx-vlm, prefix cache + step 512", False, ["e_mlxvlm_apc512_sess_r2"]),
}
MAIN = {"fastink": "fastink", "llama.cpp": "llama_plain", "mlx-vlm": "mlxvlm"}   # one line per engine, as shipped
# the setting that helped an engine most on each chart, drawn dashed beside its as-shipped line
TUNED = {"prefill": ["llama_nocram", "mlxvlm_ps512"], "next-turn": ["llama_nocram", "mlxvlm_apc"],
         "session": ["llama_q8", "mlxvlm_apc512"]}
SWAP_GB = 1.0
SAME_SPEED = {"llama.cpp, --cache-ram 0"}   # tuned lines that change memory use, not prefill speed
ENGINES = ["fastink", "llama.cpp", "mlx-vlm"]          # categorical slots 1, 2, 3 (validated all-pairs, both modes)
THEMES = {
    "light": dict(surface="#fcfcfb", border="rgba(11,11,11,0.10)", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7",
                  series={"fastink": "#2a78d6", "llama.cpp": "#eb6834", "mlx-vlm": "#1baf7a"}),
    "dark": dict(surface="#1a1a19", border="rgba(255,255,255,0.10)", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835",
                 series={"fastink": "#3987e5", "llama.cpp": "#d95926", "mlx-vlm": "#199e70"}),
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MAC = "M1 Max, 32 GB"
QUANT = "Inkling 2 Mini, 4-bit (MLX for fastink and mlx-vlm, UD-Q4_K_M GGUF for llama.cpp)"


# ---------------------------------------------------------------- summary
def jsonl(p):
    """Lines of p, or of p.gz (the memory and power samples are kept gzipped in bench/)."""
    if os.path.exists(p):
        return [json.loads(l) for l in open(p)]
    if os.path.exists(p + ".gz"):
        return [json.loads(l) for l in gzip.open(p + ".gz", "rt")]
    return []


def rfile(res, kind, run):
    """The file of one run: RESULTS_DIR/<kind>_<run>.jsonl, or RESULTS_DIR/DIR/<kind>_NAME.jsonl for a run named DIR/NAME."""
    d, name = os.path.split(run)
    return os.path.join(res, d, f"{kind}_{name}.jsonl")


SOC = ("gpu_w", "cpu_w", "dram_w")   # the SoC counters (IOReport); the charts use these
SYS = ("sys_w",)                     # whole machine (SMC PSTR); neither is wall power
# PSTR lags the IOReport counters by 1-2 s: per run, the second-to-second changes in sys_w correlate best with the
# SoC's 1 or 2 s earlier (bench/2026-12-06-mlxvlm-dspark/lag.py). Over a reply's decode window (fastink: median 2.2 s,
# shortest 0.6 s) reading it without the lag moves energy across the window's edges, in a direction that depends on
# the engine: fastink's SoC draws more inside its decode windows than in the 3 s before them, so it read low (6 of
# 18 replies below its own SoC energy; 10.5-12% under lag-free over all tokens), mlx-vlm's draws more before them
# and read 2-5% high, and llama.cpp's read 2.7% low (0.5% high with its drafter) (lag.py, "edges"). So the
# whole-machine figure is given over all tokens only, two ways (the README uses lag-free):
#   at lag     sys_w read SYS_LAGS-correlation-peak seconds later (sys_lag()), per run;
#   lag-free   SoC energy plus the rest of the machine's power (sys_w minus SoC, at that lag) taken as constant: its
#              median over the interior of the run's long agent windows (rest_of_machine()), times decode time.
SYS_LAGS = (0, 1, 2, 3)
REST_MIN_WINDOW, REST_EDGE = 8.0, 3.0   # windows of at least 8 s; samples at least 3 s inside both ends


def sys_lag(power):
    """The lag (s) at which the 1 s changes in sys_w (at sample i + lag) correlate best with the SoC's (at i)."""
    soc = [sum(q.get(k) or 0.0 for k in SOC) for q in power]
    sysw = [q.get("sys_w") or 0.0 for q in power]
    ds = [b - a for a, b in zip(soc, soc[1:])]
    dy = [b - a for a, b in zip(sysw, sysw[1:])]

    def corr(lag):
        x = ds[:len(dy) - lag]
        y = dy[lag:lag + len(x)]
        mx_, my = sum(x) / len(x), sum(y) / len(y)
        num = sum((a - mx_) * (b - my) for a, b in zip(x, y))
        den = (sum((a - mx_) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
        return num / den if den else 0.0
    return max(SYS_LAGS, key=corr)


def rest_of_machine(power, windows, lag):
    """Median of sys_w (read `lag` s later) minus SoC power, over samples at least REST_EDGE s inside decode windows
    of at least REST_MIN_WINDOW s; and how many samples that is. (None, 0) if there are none."""
    v = []
    for a, b in windows:
        if b - a < REST_MIN_WINDOW:
            continue
        for i, q in enumerate(power):
            if a + REST_EDGE <= q["t"] <= b - REST_EDGE:
                j = i + lag   # by sample index, as sys_lag() pairs them (a time lookup can skip one on short gaps)
                if j < len(power) and power[j].get("sys_w") is not None:
                    v.append(power[j]["sys_w"] - sum(q.get(k) or 0.0 for k in SOC))
    return (statistics.median(v), len(v)) if v else (None, 0)


def energy(power, a, b, keys=SOC, shift=0.0):
    """Energy (J) between wall times a and b from the given counters (default CPU + GPU + DRAM). A SoC sample is
    the mean power over the second before it (IOReport energy deltas); sys_w is one PSTR reading, held over the
    same second. Overlap with [a, b] is pro-rated. shift (s) reads each sample as describing the time `shift`
    seconds earlier (for the lagging whole-machine counter)."""
    e = 0.0
    for p, q in zip(power, power[1:]):
        lo, hi = max(a, p["t"] - shift), min(b, q["t"] - shift)
        if hi > lo:
            e += (hi - lo) * sum(q.get(k) or 0.0 for k in keys)
    return e


def memory_during(mem, a, b):
    before = [m for m in mem if m["t"] <= a]
    during = [m for m in mem if a <= m["t"] <= b + 1]
    if not during:
        return {}
    s0 = (before[-1] if before else during[0])["swap_gb"]
    return {"swap_growth_gb": round(max(m["swap_gb"] for m in during) - s0, 2),
            "min_avail_gb": round(min(m["avail_gb"] for m in during), 2),
            "peak_wired_gb": round(max(m["wired_gb"] for m in during), 2),
            "killed": next((m["killed"] for m in during if "killed" in m), None)}


def spread(v):
    v = sorted(v)
    if not v:
        return None
    q = lambda p: v[min(len(v) - 1, max(0, round(p * (len(v) - 1))))]
    return {"n": len(v), "median": statistics.median(v), "min": v[0], "max": v[-1], "q1": q(0.25), "q3": q(0.75)}


def all_ids(r):
    i = r.get("ids") or {}
    return i.get("reasoning", []) + i.get("content", []) + i.get("tools", [])


def load_rows(res, runs, dropped=None):
    rows = []
    for run in runs:
        power = jsonl(rfile(res, "power", run))
        mem = jsonl(rfile(res, "mem", run))
        rs = jsonl(rfile(res, "cmp", run))
        lag, rest = None, (None, 0)
        if len(power) > 10 and all(q.get("sys_w") is not None for q in power):
            lag = sys_lag(power)
            rest = rest_of_machine(power, [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"])
                                           for r in rs if str(r.get("test", "")).startswith("agent")
                                           and not r.get("err") and r.get("decode_s")], lag)
        first_err = next((k for k, r in enumerate(rs) if r.get("err")), None)
        if first_err is not None:
            if dropped is not None and len(rs) > first_err + 1:
                dropped[run] = len(rs) - first_err - 1
            rs = rs[:first_err + 1]
        sess0 = {}   # session -> swap before its first turn; turns build on each other, so swap counts from there
        for r in rs:
            r["run"] = run
            r["sys_lag_s"], (r["rest_w"], r["rest_n"]) = lag, rest
            if r.get("t_start"):
                r["mem"] = memory_during(mem, r["t_start"], r["t_start"] + r.get("wall", 0))
                if r["test"].startswith("session:") and mem:
                    name = r["test"].split(" turn")[0]
                    if name not in sess0:
                        before = [m for m in mem if m["t"] <= r["t_start"]]
                        sess0[name] = (before[-1] if before else mem[0])["swap_gb"]
                    upto = [m["swap_gb"] for m in mem if m["t"] <= r["t_start"] + r.get("wall", 0) + 1]
                    r["mem"]["session_swap_gb"] = round(max(upto or [sess0[name]]) - sess0[name], 2)
            if power and not r.get("err") and r.get("t_start"):
                s = r["t_start"] + r["ttft"]
                r["decode_j"] = energy(power, s, s + r["decode_s"])
                if lag is not None:   # sys_w in every sample and more than 10 of them (above)
                    r["decode_j_sys"] = energy(power, s, s + r["decode_s"], SYS, lag)   # lag: see below
            rows.append(r)
    return rows


def bad(r):
    """Why this request doesn't count as a clean measurement, or None."""
    m = r.get("mem") or {}
    if m.get("killed") or r.get("watchdog"):
        return "swap (watchdog stopped it)"
    if r.get("err"):
        if "Insufficient Memory" in r["err"] or "OutOfMemory" in r["err"]:
            return "out of GPU memory (Metal)"
        if r["err"].startswith("killed by macOS"):
            return r["err"]
        if "APC prefill memory budget" in r["err"]:
            return "refused: over the prefix cache's memory budget"
        return "error: " + r["err"][:120]
    if (m.get("swap_growth_gb") or 0) >= SWAP_GB:
        return f"swap grew {m['swap_growth_gb']:.1f} GB"
    if (m.get("session_swap_gb") or 0) >= SWAP_GB:
        return f"swap grew {m['session_swap_gb']:.1f} GB during the session"
    return None


def run_memory(res, run):
    mem = jsonl(rfile(res, "mem", run))
    if not mem:
        return None
    return {"peak_wired_gb": round(max(m["wired_gb"] for m in mem), 2), "start_wired_gb": round(mem[0]["wired_gb"], 2),
            "peak_rss_gb": round(max(m["engine_rss_gb"] for m in mem), 2),
            "min_avail_gb": round(min(m["avail_gb"] for m in mem), 2),
            "swap_growth_gb": round(max(m["swap_gb"] for m in mem) - mem[0]["swap_gb"], 2),
            "killed": next((m["killed"] for m in mem if "killed" in m), None)}


def summarise(res):
    notes = json.load(open(os.path.join(res, "notes.json"))) if os.path.exists(os.path.join(res, "notes.json")) else {}
    out, rows_by = {}, {}
    for cfg, (eng, label, spec, runs) in CONFIGS.items():
        dropped = {}
        rows = load_rows(res, runs, dropped)
        for r in rows:   # the server process vanished; the system log said why (notes.json "os_killed": {run: why})
            why = notes.get("os_killed", {}).get(r["run"])
            gone = r.get("err") and ("no tokens streamed" in r["err"] or "Connection refused" in r["err"])
            if why and gone:
                r["err"] = "killed by macOS: " + why
            elif gone and (run_memory(res, r["run"]) or {}).get("killed"):
                r["watchdog"] = True   # the memory watchdog stopped the server during this request
        if not rows:
            continue
        rows_by[cfg] = rows
        s = {"engine": eng, "label": label, "speculative": spec, "runs": runs, "dropped_after_failure": dropped,
             "memory": {run: run_memory(res, run) for run in runs if run_memory(res, run)},
             "not_clean": [{"test": r["test"], "run": r["run"], "why": bad(r)} for r in rows if bad(r)]}
        ok = [r for r in rows if not bad(r)]
        ag = [r for r in ok if r["test"].startswith("agent") and r.get("decode_tps")]
        if ag:
            n = sum(r["completion_tokens"] - 1 for r in ag)
            t = sum(r["decode_s"] for r in ag)
            s["agent"] = {"replies": len(ag), "decode_tps": spread([r["decode_tps"] for r in ag]),
                          "decode_overall": n / t, "ttft": spread([r["ttft"] for r in ag]),
                          "out_tokens": spread([r["completion_tokens"] for r in ag])}
            if all("decode_j" in r for r in ag):
                s["agent"]["decode_j_per_token"] = spread([r["decode_j"] / (r["completion_tokens"] - 1) for r in ag])
                s["agent"]["decode_j_per_token_overall"] = sum(r["decode_j"] for r in ag) / n
                s["agent"]["decode_watts"] = sum(r["decode_j"] for r in ag) / t
            if all("decode_j_sys" in r for r in ag):   # whole machine, next to the SoC figures (METHOD.md); see SYS_LAGS
                s["agent"]["sys_lag_s"] = {run: next(r["sys_lag_s"] for r in ag if r["run"] == run)
                                           for run in dict.fromkeys(r["run"] for r in ag)}
                s["agent"]["decode_j_per_token_sys_overall_at_lag"] = sum(r["decode_j_sys"] for r in ag) / n
                s["agent"]["decode_watts_sys_at_lag"] = sum(r["decode_j_sys"] for r in ag) / t
                if all(r["rest_w"] is not None for r in ag):
                    s["agent"]["rest_of_machine_w"] = {run: [round(r["rest_w"], 2), r["rest_n"]] for run, r in
                                                       {r["run"]: r for r in ag}.items()}
                    lf = sum(r["decode_j"] + r["rest_w"] * r["decode_s"] for r in ag)
                    s["agent"]["decode_j_per_token_sys_overall_lagfree"] = lf / n
                    s["agent"]["decode_watts_sys_lagfree"] = lf / t
        # by prompt length: N from the test name; 3 prompts (salts) per N
        ctx, failed = {}, {}
        for r in rows:
            kind, *a = r["test"].split(":")
            if kind not in ("long", "follow"):
                continue
            N = int(a[0])
            if bad(r):
                failed.setdefault(N, []).append(bad(r))
                continue
            c = ctx.setdefault(N, {"long": [], "follow": []})
            c[kind].append(r)
        s["context"] = {}
        for N, c in sorted(ctx.items()):
            L, F = c["long"], c["follow"]
            d = {"prompts": len(L)}
            if L:
                d.update(prompt_tokens=spread([r["prompt_tokens"] for r in L]),
                         prefill_tps=spread([(r["prompt_tokens"] - (r["cached_tokens"] or 0)) / r["ttft"] for r in L]),
                         ttft=spread([r["ttft"] for r in L]),
                         decode_tps=spread([r["decode_tps"] for r in L if r.get("decode_tps")]),
                         swap_growth_gb_max=max((r.get("mem") or {}).get("swap_growth_gb") or 0 for r in L),
                         min_avail_gb=min((r.get("mem") or {}).get("min_avail_gb", 99) for r in L),
                         runs=sorted({r["run"] for r in L}))
            if F:
                d.update(follow_prompt_tokens=spread([r["prompt_tokens"] for r in F]),
                         follow_cached=spread([r["cached_tokens"] or 0 for r in F]),
                         follow_ttft=spread([r["ttft"] for r in F]))
            s["context"][str(N)] = d
        s["decode_points"] = [(r["prompt_tokens"], r["decode_tps"]) for r in ok
                              if r.get("decode_tps") and r["test"].split(":")[0] in ("long", "session")
                              and r["completion_tokens"] >= 64]
        # A request the watchdog stopped failed because of swap that built up over earlier requests, so it sets
        # the limit only when no request failed on its own (e.g. the first one that grew swap 1 GB).
        own = {N: w for N, w in failed.items() if any(x != "swap (watchdog stopped it)" for x in w)}
        lim = min(own or failed) if failed else None
        if lim is not None:
            s["limit"] = {"at": lim, "why": sorted(set(failed[lim]))}
        if cfg in notes:
            s["limit"] = notes[cfg]
        sfail = {}   # the first turn of each session that failed (rows after it were dropped)
        for r in rows:
            if r["test"].startswith("session:") and bad(r):
                name, turn = r["test"].split(" turn ")
                sfail.setdefault(name, {"turn": int(turn), "why": bad(r)})
        if sfail:
            s["session_failed"] = sfail
        sessions = {}
        for r in ok:
            if r["test"].startswith("session:"):
                sessions.setdefault(r["test"].split(" turn")[0], []).append(r)
        if sessions:
            s["sessions"] = {k: {"turns": [{"turn": int(r["test"].split(" turn ")[1]), "prompt_tokens": r["prompt_tokens"], "cached": r["cached_tokens"],
                                            "ttft": r["ttft"], "decode_tps": r["decode_tps"],
                                            "out_tokens": r["completion_tokens"]} for r in v],
                                 "ttft_total": sum(r["ttft"] for r in v), "wall_total": sum(r["wall"] for r in v)}
                             for k, v in sessions.items()}
        out[cfg] = s
    out["_output_check"] = output_check(rows_by)
    return out


def output_check(rows_by):
    """Temperature-0 replies compared token by token, with and without a drafter on the same engine (lossless
    speculative decoding gives the same tokens). Not across engines: at effort "none" fastink opens the reply as
    text, while the stock servers only pass effort 0 to the template and the model still thinks first."""
    res = {}
    for a, b in [("fastink", "fastink_plain"), ("llama_plain", "llama_dspark")]:
        A = {r["test"]: r for r in rows_by.get(a, []) if r.get("ids") and not r["test"].startswith("long")}
        B = {r["test"]: r for r in rows_by.get(b, []) if r.get("ids") and not r["test"].startswith("long")}
        same, agree, n_same_prompt, n_diff_prompt = 0, [], 0, 0
        for t in sorted(set(A) & set(B)):
            if A[t]["prompt_tokens"] != B[t]["prompt_tokens"]:
                n_diff_prompt += 1
                continue
            n_same_prompt += 1
            x, y = all_ids(A[t]), all_ids(B[t])
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            agree.append(k)
            same += x == y
        if n_same_prompt or n_diff_prompt:
            res[f"{a} vs {b}"] = {"compared": n_same_prompt, "identical": same,
                                  "agreeing_tokens_median": statistics.median(agree) if agree else None,
                                  "skipped_prompt_length_differs": n_diff_prompt}
    return res


# ---------------------------------------------------------------- svg helpers
def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


NUM = ' style="font-variant-numeric: tabular-nums"'


def text(x, y, t, size=12, fill="#000", anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{extra}>{esc(t)}</text>')


def frame(w, h, th, title, subtitle, body, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-labelledby="t d" font-family="{FONT}">\n<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>\n'
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{th["surface"]}" stroke="{th["border"]}"/>\n'
            + text(24, 34, title, 16, th["ink"], weight=600) + "\n"
            + "".join(text(24, 56 + 17 * i, line, 12.5, th["ink2"]) + "\n" for i, line in enumerate(subtitle))
            + body + "</svg>\n")


def marker(x, y, c, th, filled=True, r=4.5):
    if filled:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="{th["surface"]}" stroke-width="2"/>'
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 1}" fill="{th["surface"]}"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 0.5}" fill="{th["surface"]}" stroke="{c}" stroke-width="2"/>')


def cross(x, y, c, th, r=5):
    return (f'<path d="M{x - r:.1f},{y - r:.1f} L{x + r:.1f},{y + r:.1f} M{x - r:.1f},{y + r:.1f} L{x + r:.1f},{y - r:.1f}" '
            f'stroke="{th["surface"]}" stroke-width="5" stroke-linecap="round"/>'
            f'<path d="M{x - r:.1f},{y - r:.1f} L{x + r:.1f},{y + r:.1f} M{x - r:.1f},{y + r:.1f} L{x + r:.1f},{y - r:.1f}" '
            f'stroke="{c}" stroke-width="2.2" stroke-linecap="round"/>')


def legend(x, y, th, items, w=760):
    """items: [(label, engine, kind)] with kind None (bar swatch), True/False (filled/hollow marker), 'x'."""
    s, x0 = "", x
    for label, eng, kind in items:
        wid = 16 + 6.6 * len(label) + 20
        if x + wid > w - 24:
            x, y = x0, y + 18
        c = th["series"][eng] if eng else th["ink2"]
        if kind is None:
            s += f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{c}"/>'
        elif kind == "x":
            s += cross(x + 5, y - 4, c, th, 4)
        else:
            s += marker(x + 5, y - 4, c, th, kind, 4)
        s += text(x + 16, y, label, 12, th["ink2"])
        x += wid
    return s + "\n", y


def nice_ticks(vmax, n=5):
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 20000, 50000):
        if vmax / step <= n:
            return [round(step * i, 6) for i in range(int(vmax // step) + 2)]
    return [0, vmax]


def fmt(v, like=None):
    """A value at the precision its size needs; with like, at the precision of the smallest of those values,
    so bars in one chart share their decimals."""
    r = min(like) if like else v
    return f"{v:,.0f}" if r >= 10 else f"{v:.1f}" if r >= 1 else f"{v:.2f}"


def kfmt(x):
    return f"{x / 1000:.0f}k" if x >= 1000 else f"{x:.0f}"


def bars(th, rows, title, subtitle, unit, desc, note="", vfmt=None, show_legend=True):
    """Horizontal bars, one per row = (label, engine, median, lo, hi). Whisker from lo to hi; value at the tip.
    vfmt: value -> its label at the tip (default: fmt, then the unit); show_legend=False for one engine."""
    w, label_w, left, right = 760, 210, 24, 100
    top = 64 + 17 * len(subtitle) + 18
    row_h, bar_h = 40, 20
    x0 = left + label_w; plot_w = w - x0 - right
    ticks = nice_ticks(max(r[4] for r in rows))
    vmax = ticks[-1]
    X = lambda v: x0 + plot_w * v / vmax
    vfmt = vfmt or (lambda v: f"{fmt(v, [r[2] for r in rows])} {unit}")
    if show_legend:
        lg, ly = legend(24, top, th, [(e, e, None) for e in ENGINES if any(r[1] == e for r in rows)])
    else:
        lg, ly = "", top - 18
    y0 = ly + 22
    h = y0 + row_h * len(rows) + 46 + 17 * len(note)
    body = lg
    for t in ticks:
        body += f'<line x1="{X(t):.1f}" y1="{y0}" x2="{X(t):.1f}" y2="{y0 + row_h * len(rows)}" stroke="{th["grid"]}" stroke-width="1"/>'
        body += text(X(t), y0 + row_h * len(rows) + 18, f"{t:,g}", 11.5, th["muted"], "middle", extra=NUM)
    body += f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + row_h * len(rows)}" stroke="{th["axis"]}" stroke-width="1"/>\n'
    for i, (label, eng, v, lo, hi) in enumerate(rows):
        yc = y0 + row_h * i + row_h / 2
        bw = max(X(v) - x0, 4); r = 4   # square at the baseline, 4px rounded at the data end
        body += (f'<path d="M{x0},{yc - bar_h / 2} h{bw - r} a{r},{r} 0 0 1 {r},{r} v{bar_h - 2 * r} '
                 f'a{r},{r} 0 0 1 -{r},{r} h-{bw - r} z" fill="{th["series"][eng]}"/>')
        if hi > lo:
            body += (f'<path d="M{X(lo):.1f},{yc} H{X(hi):.1f} M{X(lo):.1f},{yc - 5} v10 M{X(hi):.1f},{yc - 5} v10" '
                     f'stroke="{th["ink2"]}" stroke-width="1.5" fill="none"/>')
        body += text(x0 - 12, yc + 4.5, label, 13, th["ink"], "end", weight=600 if label == "fastink" else 400)
        body += text(max(X(v), X(hi)) + 8, yc + 4.5, vfmt(v), 12.5,
                     th["ink"] if label == "fastink" else th["ink2"], weight=600 if label == "fastink" else 400, extra=NUM) + "\n"
    body += text(x0 + plot_w / 2, y0 + row_h * len(rows) + 36, unit, 11.5, th["muted"], "middle")
    for i, line in enumerate(note):
        body += text(24, h - 12 - 17 * (len(note) - 1 - i), line, 11.5, th["muted"])
    return frame(w, h, th, title, subtitle, body, desc)


def plot(th, series, title, subtitle, xlabel, ylabel, desc, log_y=False, end_unit="", connect=True, note=(),
         stops=(), legend_items=None):
    """Values over context length, log x. series: [(label, engine, filled, pts)] with pts [(x, y)] or
    [(x, y, lo, hi)] (a whisker from lo to hi). connect: a 2px line through the points (one per x), else a
    scatter. stops: [(label, engine, x, y, text)], a cross where a series stopped, with its reason."""
    w, left, right = 760, 64, 200
    top = 64 + 17 * len(subtitle) + 18
    plot_h = 290
    xs = [p[0] for *_, pts in series for p in pts] + [s[2] for s in stops]
    ys = [v for *_, pts in series for p in pts for v in (p[1:] if len(p) == 4 else p[1:2])] + [s[3] for s in stops]
    xlo, xhi = min(xs) / 1.25, max(xs) * 1.2
    X0 = lambda v: (math.log(v) - math.log(xlo)) / (math.log(xhi) - math.log(xlo))
    xt = [t for t in (1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 200000) if xlo <= t <= xhi]
    if log_y:
        steps = [d * m for d in (10.0 ** k for k in range(-2, 5)) for m in (1, 2, 5)]
        lo = max(v for v in steps if v <= min(ys) * 0.95); hi = min(v for v in steps if v >= max(ys) * 1.05)
        ticks = [v for v in steps if lo <= v <= hi]
        Y0 = lambda v: (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    else:
        ticks = nice_ticks(max(ys))
        Y0 = lambda v: v / ticks[-1]
    lg, ly = legend(24, top, th, legend_items or [(l, e, f) for l, e, f, _ in series])
    y0 = ly + 40; x0 = left; plot_w = w - left - right
    X = lambda v: x0 + plot_w * X0(v)
    Y = lambda v: y0 + plot_h - plot_h * Y0(v)
    h = y0 + plot_h + 60 + 17 * len(note)
    body = lg
    for t in ticks:
        body += f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0 + plot_w}" y2="{Y(t):.1f}" stroke="{th["grid"]}" stroke-width="1"/>'
        body += text(x0 - 8, Y(t) + 4, f"{t:,g}", 11.5, th["muted"], "end", extra=NUM)
    body += f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}" stroke="{th["axis"]}" stroke-width="1"/>\n'
    for x in xt:
        body += f'<line x1="{X(x):.1f}" y1="{y0 + plot_h}" x2="{X(x):.1f}" y2="{y0 + plot_h + 4}" stroke="{th["axis"]}" stroke-width="1"/>'
        body += text(X(x), y0 + plot_h + 18, kfmt(x), 11.5, th["muted"], "middle", extra=NUM)
    body += text(x0 + plot_w / 2, y0 + plot_h + 40, xlabel, 11.5, th["muted"], "middle")
    body += text(x0 - 8, y0 - 14, ylabel, 11.5, th["muted"], "end") if ylabel else ""
    ends, stopped = [], {st[0] for st in stops}   # stops: [(series label, engine, x, y, why)]
    # fastink drawn last, on top; within an engine, its line as shipped over its tuned one
    order = sorted(range(len(series)), key=lambda i: (-ENGINES.index(series[i][1]), series[i][2]))
    xmax_data = max((p[0] for s in series for p in s[3]), default=0)
    for k, i in enumerate(order):
        label, eng, filled, pts = series[i]
        c = th["series"][eng]
        pts = sorted(pts)
        dx = 0 if connect else (k - (len(order) - 1) / 2) * 3      # dodge scatter columns a little
        if connect and len(pts) > 1:
            d = " ".join(f"{'M' if j == 0 else 'L'}{X(p[0]):.1f},{Y(p[1]):.1f}" for j, p in enumerate(pts))
            dash = "" if filled else ' stroke-dasharray="5 4"'
            body += (f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" '
                     f'stroke-linecap="round"{dash}/>')
        for p in pts:
            if len(p) == 4 and p[3] > p[2]:
                xx, a, b = X(p[0]) + dx, Y(p[2]), Y(p[3])
                body += (f'<path d="M{xx:.1f},{a:.1f} V{b:.1f} M{xx - 4:.1f},{a:.1f} h8 M{xx - 4:.1f},{b:.1f} h8" '
                         f'stroke="{c}" stroke-width="1.5" fill="none"/>')
        for p in pts:
            body += marker(X(p[0]) + dx, Y(p[1]), c, th, filled)
        body += "\n"
        if connect:
            lx, lyv = pts[-1][0], pts[-1][1]
        else:   # a scatter's label sits at the median of its rightmost column
            lx = pts[-1][0]; lyv = statistics.median(p[1] for p in pts if p[0] >= lx / 1.1)
        if not (connect and label in stopped):   # a scatter's labels all go in the margin, clear of the dots
            at = "" if connect and lx >= xmax_data else " at " + kfmt(lx)   # where a line ends short of the others
            ends.append([Y(lyv), X(lx) + dx if connect else x0 + plot_w, label, eng, fmt(lyv) + end_unit + at, Y(lyv)])
    halo = f' paint-order="stroke" stroke="{th["surface"]}" stroke-width="4" stroke-linejoin="round"'
    # rectangles (x1, y1, x2, y2) taken by end labels and stop labels; end labels are not final yet but close
    taken = [(e[1] + 10, e[0] - 12, e[1] + 14 + 6.9 * (len(e[2]) + len(e[4]) + 2), e[0] + 8) for e in ends]
    polys = [[(X(q[0]), Y(q[1])) for q in sorted(o[3])] for o in series if o[3]]
    marks = [(X(q[0]), Y(q[1])) for o in series for q in o[3]]
    n_end = len(taken)
    for lab, eng, x, y, why in stops:   # a line that stops is labelled at its cross: name, last value, why it stopped
        c = th["series"][eng]
        s = next((s for s in series if s[0] == lab and s[3]), None)
        px, py = X(x), Y(y)
        for _ in range(3):   # the cross's height is a convention (the last value), so step it off other markers
            hit = [my for mx, my in marks if abs(mx - px) < 12 and abs(my - py) < 12]
            if not hit:
                break
            py = min(hit) - 12 if min(hit) - 12 > y0 else max(hit) + 12
        if s and connect:
            lp = max(s[3])
            body += (f'<path d="M{X(lp[0]):.1f},{Y(lp[1]):.1f} L{px:.1f},{py:.1f}" stroke="{c}" stroke-width="1.5" '
                     f'stroke-dasharray="2 4" fill="none"/>')
            polys.append([(X(lp[0]), Y(lp[1])), (px, py)])
        body += cross(px, py, c, th)
        # two lines: the name (with its last value when short), then the value and why it stopped; when that
        # finds no clear spot, just the name and why
        val = (fmt(lp[1]) + end_unit + " at " + kfmt(lp[0])) if s else ""
        name = s[0] if s else lab
        if s and len(name) + len(val) <= 26:
            full = (name, val, why)
        else:
            full = (name, "", (val + ", " + why if val else why))

        def clear(xl, t, wid):   # px of free space between the label's box and the nearest line, marker or label
            if not (y0 - 14 < t and t + 21 < y0 + plot_h + 4 and x0 - 4 <= xl and xl + wid <= w - 8):
                return -1
            gap = 99
            for poly in polys:
                for (ax, ay), (bx, by) in zip(poly, poly[1:] or poly):
                    for k in range(13):
                        qx = ax + (bx - ax) * k / 12
                        if xl - 6 <= qx <= xl + wid + 6:
                            hy = ay + (by - ay) * k / 12
                            gap = min(gap, max(0, (t - 14) - hy, hy - (t + 21)))
            if abs(py - (t + 3)) < 18 and xl - 10 < px < xl + wid + 10:
                gap = 0   # over the cross
            for a, b, cc, d in taken:
                if a < xl + wid and xl < cc and b < t + 21 and t - 14 < d:
                    gap = -0.5
            return gap

        for l1, l1v, l2 in (full, (name, "", why)):   # the full label only right beside the cross, else the short one
            wid = 6.9 * max(len(l1) + (len(l1v) + 2 if l1v else 0), len(l2) * 0.93)
            cx = min(max(px, x0 + wid / 2), w - 8 - wid / 2)
            cands = [(px + 14, py + d, "start") for d in (4, -30, 38)]   # right of the cross, like an end label
            cands += [(px - 14 - wid, py + d, "end") for d in (4, -30, 38)]   # left of it
            cands += [(cx - wid / 2, py + d, "middle") for d in (24, -30, 58, -64, 92, -98, 126, -132)
                      if l1v == "" and l2 == why or abs(d) < 40]
            score = lambda cd: (clear(cd[0], cd[1], wid) < 7, 0 if clear(cd[0], cd[1], wid) >= 7 else
                                -clear(cd[0], cd[1], wid), abs(cd[1] - py) + (cd[2] != "start") * 4)
            xl, yt, anchor = min(cands, key=score)
            if clear(xl, yt, wid) >= 7:
                break
        else:   # nothing clear beside the cross: the nearest clear spot in the plot, with a leader line to it
            far = [(gx, gt) for gx in range(int(x0), int(w - 8 - wid), 8) for gt in range(int(y0) + 2, int(y0 + plot_h - 17), 6)
                   if clear(gx, gt, wid) >= 9]
            dist = lambda g: math.hypot(min(max(px, g[0]), g[0] + wid) - px, min(max(py, g[1] - 14), g[1] + 21) - py)
            if far:
                xl, yt = min(far, key=dist); anchor = "start"
                bx, by = min(max(px, xl), xl + wid), min(max(py, yt - 14), yt + 21)
                k = 9 / max(1, math.hypot(bx - px, by - py))   # start just off the cross
                body += (f'<path d="M{px + (bx - px) * k:.1f},{py + (by - py) * k:.1f} L{bx:.1f},{by:.1f}" '
                         f'stroke="{th["muted"]}" stroke-width="1" fill="none"/>')
        taken.append((xl, yt - 14, xl + wid, yt + 21))
        tx = {"start": xl, "middle": xl + wid / 2, "end": xl + wid}[anchor]
        if l1:
            body += (f'<text x="{tx:.1f}" y="{yt:.1f}" font-size="12.5" fill="{th["ink"]}" text-anchor="{anchor}"{halo}>'
                     f'{esc(l1)}' + (f'<tspan fill="{th["ink2"]}" dx="6"{NUM}>{esc(l1v)}</tspan>' if l1v else "") + '</text>')
        body += text(tx, yt + 16, l2, 11.5, th["ink2"], anchor, extra=halo)
    ends.sort()
    two = lambda e: len(e[2]) + len(e[4]) > 22   # the value goes under the name (as placed below)
    # px from a label's y to the next one's: its box runs y-7.5..y+8.5 on one line, y-14.5..y+16.5 on two
    need = lambda a, b: (16.5 if two(a) else 8.5) + (14.5 if two(b) else 7.5) + 1
    for j in range(1, len(ends)):
        if ends[j][0] - ends[j - 1][0] < need(ends[j - 1], ends[j]):
            ends[j][0] = ends[j - 1][0] + need(ends[j - 1], ends[j])
    low = y0 + plot_h - 4 - (16 if ends and two(ends[-1]) else 8)
    if ends and ends[-1][0] > low:   # pushed below the axis: push the stack back up instead
        ends[-1][0] = low
        for j in range(len(ends) - 2, -1, -1):
            if ends[j + 1][0] - ends[j][0] < need(ends[j], ends[j + 1]):
                ends[j][0] = ends[j + 1][0] - need(ends[j], ends[j + 1])
    segs = [sg for poly in polys for sg in zip(poly, poly[1:])] if connect else []
    placed = []

    def blocked(x1, y1, x2, y2, own):   # does a line (away from the label's own point) or a label cross this box?
        if x1 < x0 - 4 or x2 > w - 8 or y1 < y0 - 14 or y2 > y0 + plot_h + 4:
            return True
        for (ax, ay), (bx, by) in segs:
            n = max(2, int(math.hypot(bx - ax, by - ay) / 3))
            for k in range(n + 1):
                qx, qy = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
                if math.hypot(qx - own[0], qy - own[1]) >= 10 and x1 - 3 <= qx <= x2 + 3 and y1 - 3 <= qy <= y2 + 3:
                    return True
        return any(a < x2 and x1 < c and b < y2 and y1 < d for a, b, c, d in taken[n_end:] + placed)

    for ylab, xe, label, eng, val, yown in ends:
        two = len(label) + len(val) > 22     # too wide for the margin: the value goes under the name
        wid = 6.9 * (max(len(label), len(val)) if two else len(label) + len(val) + 1)
        hgt = 31 if two else 16
        # the margin, right of the point; a line that ends inside the plot may have another line there, and then
        # its label goes left of its point, above or below its own line
        spots = [(xe + 12, ylab, "start")] + [(xe - 12, yown + d, "end") for d in (-20, 20, -36, 36)]
        box = lambda sp: ((sp[0] if sp[2] == "start" else sp[0] - wid), sp[1] + (-2.5 if two else 4.5) - 12)
        tx, ty, anchor = next((sp for sp in spots if not blocked(*box(sp), box(sp)[0] + wid, box(sp)[1] + hgt,
                                                                  (xe, yown))), spots[0])
        placed.append((box((tx, ty, anchor))[0], box((tx, ty, anchor))[1], box((tx, ty, anchor))[0] + wid,
                       box((tx, ty, anchor))[1] + hgt))
        body += (f'<text x="{tx:.1f}" y="{ty + (-2.5 if two else 4.5):.1f}" font-size="12.5" fill="{th["ink"]}" '
                 f'text-anchor="{anchor}"{halo}>'
                 f'<tspan font-weight="{600 if eng == "fastink" else 400}">{esc(label)}</tspan>'
                 + (f'<tspan fill="{th["ink2"]}" x="{tx:.1f}" dy="15"{NUM}>{esc(val)}</tspan></text>' if two else
                    f'<tspan fill="{th["ink2"]}" dx="6"{NUM}>{esc(val)}</tspan></text>'))
    for i, line in enumerate(note):
        body += text(24, h - 12 - 17 * (len(note) - 1 - i), line, 11.5, th["muted"])
    return frame(w, h, th, title, subtitle, body + "\n", desc)


# ---------------------------------------------------------------- charts
def write(out, name, make):
    for mode, th in THEMES.items():
        open(os.path.join(out, f"{name}-{mode}.svg"), "w").write(make(th))


def by_length(summ, cfg, key, tok_key="prompt_tokens"):
    """[(median prompt tokens, median, min, max)] for one measure of one configuration."""
    c = summ.get(cfg, {}).get("context", {})
    lim = (summ.get(cfg, {}).get("limit") or {}).get("at", math.inf)   # the line ends before its limit
    return sorted((v[tok_key]["median"], v[key]["median"], v[key]["min"], v[key]["max"])
                  for n, v in c.items() if v.get(key) and int(n) < lim)


def why_short(whys):
    return ("out of GPU memory" if any("GPU memory" in w for w in whys) else "killed by macOS" if any("macOS" in w for w in whys)
            else "swaps" if any("swap" in w for w in whys)
            else "refused" if any("refused" in w for w in whys) else "fails")


def stop_marks(summ, lcs, y_of):
    """A cross for each configuration that stopped short of the longest length: at its limit, at the height of
    its last point (y_of picks it), with the reason in short."""
    out = []
    for label, cfg in lcs:
        s = summ.get(cfg, {})
        lim = s.get("limit")
        if not lim:
            continue
        y = y_of(cfg)
        if y is None:
            continue
        out.append((label, s["engine"], lim["at"], y, f"{lim.get('short') or why_short(lim['why'])} at {kfmt(lim['at'])}"))
    return out


def from_stop(summ, series):
    """A tuned line that only changes memory use (llama.cpp's --cache-ram 0) runs at the same speed as the engine
    as shipped, so it is drawn from where the as-shipped line stops, not on top of it."""
    last = {e: max(p)[0] for l, e, main, p in series if main and p and summ[MAIN[e]].get("limit")}
    return [(l, e, main, p if main or e not in last or l not in SAME_SPEED else [q for q in p if q[0] >= last[e]])
            for l, e, main, p in series]


def charts(summ, out):
    os.makedirs(out, exist_ok=True)
    have = [c for c in CONFIGS if c in summ]
    lab = lambda c: CONFIGS[c][1]
    eng = lambda c: CONFIGS[c][0]
    lines = lambda chart: [(e, c) for e, c in MAIN.items()] + [(lab(c), c) for c in TUNED.get(chart, []) if c in summ]

    # 1. decode speed in agent turns: median, whisker over the middle half of the replies
    rows = sorted([(lab(c), eng(c), a["median"], a["q1"], a["q3"]) for c in have
                   for a in [summ[c].get("agent", {}).get("decode_tps")] if a], key=lambda r: -r[2])
    if rows:
        n = max(summ[c]["agent"]["replies"] for c in have if summ[c].get("agent"))
        sub = [f"Median of {n} replies: 6 Claude Code-like conversations (0.6–3.2k tokens, with tools) × 3 seeds,",
               f"thinking on (effort medium), temperature 1, up to 1024 tokens. Whiskers: middle half of the replies. {MAC}."]
        desc = "; ".join(f"{l}: median {v:.1f} tokens per second (middle half {a:.0f}–{b:.0f})" for l, _, v, a, b in rows)
        write(out, "decode", lambda th: bars(th, rows, "Decode speed in agent turns (tokens/s, higher is better)",
                                             sub, "tok/s", desc))

    # 2. decode tok/s against context, one dot per reply
    # cache and prefill step settings do not change llama.cpp's or mlx-vlm's decode step, so each engine's runs
    # share one series; its drafter and 8-bit KV runs are in the decode bars, and would hide these dots here
    merged = {}
    for c in have:
        pts = [(x, y) for x, y in summ[c].get("decode_points", [])]
        if pts and c not in ("llama_dspark", "llama_q8"):
            l = lab(c) if eng(c) == "fastink" else eng(c)
            merged.setdefault((l, eng(c), CONFIGS[c][2]), []).extend(pts)
    series = [(l, e, f, pts) for (l, e, f), pts in merged.items()]
    if series:
        sub = ["One dot per reply (64–256 tokens, temperature 0): 3 prompts of mlx-vlm source at each length, and every",
               "turn of the replayed agent sessions, from all runs of each engine with any cache setting. Filled:",
               "speculative decoding. " + MAC + "."]
        desc = "; ".join(f"{l}: " + ", ".join(f"{x / 1000:.0f}k {y:.0f}" for x, y in sorted(p)) for l, _, _, p in series)
        write(out, "decode-context", lambda th: plot(
            th, series, "Decode speed by context length (tokens/s, higher is better)", sub,
            "context (tokens, log scale)", "tokens/s", desc, connect=False, end_unit=" tok/s"))

    # 3. prefill by prompt length, one line per engine as shipped, until it stops
    lcs = lines("prefill")
    series = [(l, eng(c), c in MAIN.values(), by_length(summ, c, "prefill_tps")) for l, c in lcs
              if by_length(summ, c, "prefill_tps")]
    if series:
        stops = stop_marks(summ, lcs, lambda c: (by_length(summ, c, "prefill_tps") or [[None, None]])[-1][1])
        series = from_stop(summ, series)
        sub = ["A new prompt of mlx-vlm source code and a question, nothing cached: prompt tokens ÷ time to the first",
               "streamed token. Median of 3 prompts per length, whiskers min–max. A cross marks where a server stopped",
               "fitting in memory. " + MAC + "."]
        desc = "; ".join(f"{l}: " + ", ".join(f"{x / 1000:.0f}k {y:.0f}" for x, y, *_ in p) for l, _, _, p in series)
        write(out, "prefill", lambda th: plot(th, series, "Prefill speed by prompt length (tokens/s, higher is better)",
                                              sub, "prompt length (tokens, log scale)", "tokens/s", desc,
                                              end_unit=" tok/s", stops=stops, note=[QUANT + "."]))

    # 4. next turn of a long conversation
    lcs = lines("next-turn")
    series = [(l, eng(c), c in MAIN.values(), by_length(summ, c, "follow_ttft", "follow_prompt_tokens")) for l, c in lcs
              if by_length(summ, c, "follow_ttft", "follow_prompt_tokens")]
    if series:
        stops = stop_marks(summ, lcs,
                           lambda c: (by_length(summ, c, "follow_ttft", "follow_prompt_tokens") or [[None, None]])[-1][1])
        series = from_stop(summ, series)
        sub = ["The prompts above one turn later (a fixed reply and a new question, ~130 new tokens). A server that",
               "reuses the cached prefix only prefills the new tokens. Median of 3, whiskers min–max. Log scale."]
        desc = "; ".join(f"{l}: " + ", ".join(f"{x / 1000:.0f}k {y:.1f}s" for x, y, *_ in p) for l, _, _, p in series)
        write(out, "next-turn", lambda th: plot(th, series, "Wait for the next turn (seconds to first token, lower is better)",
                                                sub, "prompt length (tokens, log scale)", "seconds", desc, log_y=True,
                                                end_unit=" s", stops=stops))

    # 5. replayed agent sessions: total wait for first tokens so far, at each turn (each engine's longest session;
    #    they share a file order, so fastink's 200k session starts with the same prompts as the others' shorter ones)
    at_turn = {}   # (salt, turn) -> prompt tokens, from whichever engine got there: sessions with one salt share files
    for c in have:
        for name, v in summ[c].get("sessions", {}).items():
            for t in v["turns"]:
                at_turn.setdefault((name.split(":")[2], t["turn"]), t["prompt_tokens"])
    series, stops = [], []
    for l, c in lines("session"):
        ss = summ.get(c, {}).get("sessions", {})
        if not ss:
            continue
        name, s5 = max(ss.items(), key=lambda kv: len(kv[1]["turns"]))
        tot, pts = 0.0, []
        for t in s5["turns"]:
            tot += t["ttft"]
            pts.append((t["prompt_tokens"], tot))
        series.append((l, eng(c), c in MAIN.values(), pts))
        f = summ[c].get("session_failed", {}).get(name)
        x = f and at_turn.get((name.split(":")[2], f["turn"]))
        if x:
            stops.append((l, eng(c), x, pts[-1][1], f"{why_short([f['why']])} at {kfmt(x)}"))
    if series:
        sub = ["The same replayed agent session on every engine: a task, then Read tool calls whose results are whole",
               "source files (2–6k tokens each), one reply per turn. The total of the seconds from each request to its",
               "first token, up to that turn; a server that reuses the cached prefix only prefills the new file. " + MAC + "."]
        desc = "; ".join(f"{l}: " + ", ".join(f"{x / 1000:.0f}k {y:.0f}s" for x, y in p) for l, _, _, p in series)
        write(out, "session", lambda th: plot(th, series, "Time spent waiting in an agent session (seconds, lower is better)",
                                              sub, "context at the turn (tokens, log scale)", "seconds",
                                              desc, end_unit=" s", stops=stops))

    # 6. energy per decoded token in agent turns
    rows = sorted([(lab(c), eng(c), a["median"], a["q1"], a["q3"]) for c in have
                   for a in [summ[c].get("agent", {}).get("decode_j_per_token")] if a], key=lambda r: r[2])
    if rows:
        sub = ["CPU + GPU + DRAM energy while decoding each agent reply above, ÷ its tokens; median and middle half.",
               "From macOS's IOReport energy counters, read once a second by fastink.telemetry (no sudo). " + MAC + "."]
        desc = "; ".join(f"{l}: median {v:.2f} joules per token" for l, _, v, _, _ in rows)
        write(out, "energy", lambda th: bars(th, rows, "Energy per decoded token (joules, lower is better)", sub, "J",
                                             desc))


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    summ = summarise(res)
    json.dump(summ, open(os.path.join(res, "summary.json"), "w"), indent=1)
    charts(summ, out)
    for c, s in summ.items():
        if c.startswith("_"):
            print(c, json.dumps(s, indent=1))
            continue
        a = s.get("agent", {})
        print(f"{c:14s} agent decode median {(a.get('decode_tps') or {}).get('median', 0):6.1f}  "
              f"J/tok {(a.get('decode_j_per_token') or {}).get('median', 0):.2f}  not clean {len(s['not_clean'])}  "
              f"limit {s.get('limit')}  lengths {list(s['context'])}")
