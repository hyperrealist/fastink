"""Summarize `--telemetry` recordings (fastink/telemetry.py): how speed varies with context length and heat.

  PYTHONPATH=. .venv/bin/python tools/telemetry_report.py telemetry [--since 2026-12-05] [--csv requests.csv]

Joins each request with the thermal samples taken while it ran. Decode speed alone mixes heat with how
well the drafter guessed, so the heat tables use the time per verify round at each K (and per plain
step), which only the GPU's speed and the context length change. Prefill is measured per chunk, at the
chunk's position in the context.
"""
import argparse
import bisect
import csv
import glob
import json
import os
import time
from collections import defaultdict

CTX = [0, 8192, 32768, 65536, 98304, 131072, 163840]
CLOCK = [(1250, "≥1250"), (1150, "1150–1249"), (1050, "1050–1149"), (0, "<1050")]
TEMP = [(100, "≥100"), (90, "90–99"), (80, "80–89"), (70, "70–79"), (0, "<70")]
GAP = 120  # seconds without a request that end a session


def ctx_band(n):
    i = bisect.bisect_right(CTX, n) - 1
    lo = CTX[i] // 1024
    return f"{lo}k+" if i == len(CTX) - 1 else f"{lo}–{CTX[i + 1] // 1024}k"


def band(v, table):
    if v is None:
        return "?"
    return next(name for lo, name in table if v >= lo)


def load(d, since):
    def rows(kind):
        out = []
        for f in sorted(glob.glob(os.path.join(d, f"*-{kind}.jsonl"))):
            if since and os.path.basename(f)[:10] < since:
                continue
            for line in open(f):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # a line cut short by a crash
        return out
    therm = sorted(rows("thermal"), key=lambda r: r["t"])
    return therm, rows("requests")


class Thermal:
    def __init__(self, rows):
        self.rows, self.t = rows, [r["t"] for r in rows]

    def window(self, a, b):
        """Samples covering [a, b]: each sample is the second before its timestamp."""
        return self.rows[bisect.bisect_right(self.t, a):bisect.bisect_right(self.t, b + 1)]

    @staticmethod
    def summary(rows):
        busy = [(r["gpu_mhz"], r["gpu_busy"]) for r in rows if r.get("gpu_mhz") and r.get("gpu_busy")]
        wsum = sum(b for _, b in busy)
        tg = [r["t_gpu"] for r in rows if r.get("t_gpu")]
        return {"mhz": round(sum(m * b for m, b in busy) / wsum) if wsum else None,
                "busy": round(wsum / len(rows), 2) if rows else None,
                "t_gpu": max(tg) if tg else None,
                "gpu_w": _mean([r.get("gpu_w") for r in rows]),
                "fan": max((max(r.get("fan") or [0]) for r in rows), default=None),
                "therm": max((r.get("therm") or 0 for r in rows), default=None)}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def table(title, rows, cols):
    print(f"\n{title}")
    if not rows:
        print("  (no data)")
        return
    w = [max(len(str(c)), *(len(str(r[i])) for r in rows)) for i, c in enumerate(cols)]
    print("  " + "  ".join(str(c).rjust(w[i]) for i, c in enumerate(cols)))
    for r in rows:
        print("  " + "  ".join(str(v).rjust(w[i]) for i, v in enumerate(r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--since", default="", help="first day to include, YYYY-MM-DD")
    ap.add_argument("--csv", default="", help="also write one row per request here")
    a = ap.parse_args()
    therm, events = load(a.dir, a.since)
    th = Thermal(therm)
    reqs = [e for e in events if e["kind"] == "request"]
    preds = [e for e in events if e["kind"] == "predict"]
    starts = [e for e in events if e["kind"] == "start"]
    errors = [e for e in events if e["kind"] == "error"]

    # ---- coverage
    span = (therm[-1]["t"] - therm[0]["t"]) / 3600 if therm else 0
    busy_h = sum(r.get("gpu_busy") or 0 for r in therm) / 3600
    print(f"{a.dir}: {len(therm)} thermal samples ({len(therm) / 3600:.1f} h recorded over {span:.1f} h), "
          f"GPU busy {busy_h:.2f} h; {len(reqs)} requests, {len(preds)} prefills ahead, {len(errors)} failures, "
          f"{len(starts)} server starts ({', '.join(sorted({s.get('git', '?') for s in starts}))})")
    if reqs:
        out = sum(r["out"] for r in reqs)
        new = sum(r["prompt"] - r["cached"] for r in reqs)
        print(f"  generated {out} tokens in {sum(r['decode_s'] for r in reqs) / 60:.1f} min; prefilled {new} new "
              f"tokens in {sum(r['prefill_s'] for r in reqs) / 60:.1f} min; largest prompt {max(r['prompt'] for r in reqs)}")

    # ---- heat while the GPU works
    by_t = defaultdict(list)
    for r in therm:
        if (r.get("gpu_busy") or 0) >= 0.5:
            by_t[band(r.get("t_gpu"), TEMP)].append(r)
    rows = []
    for _, name in TEMP[::-1] + [(None, "?")]:
        s = by_t.get(name)
        if s:
            m = Thermal.summary(s)
            rows.append([name, f"{len(s) / 60:.1f}", m["mhz"], m["gpu_w"], m["fan"],
                         f"{sum(1 for r in s if (r.get('therm') or 0) > 0) / len(s):.0%}"])
    table("GPU busy ≥ 50% of a second, by GPU temperature (°C)", rows,
          ["t_gpu", "minutes", "MHz", "GPU W", "max fan", "pressure>0"])

    # ---- per request join
    joined = []
    for r in reqs:
        t0 = r["t_start"]
        pf = th.window(t0, t0 + r["prefill_s"])
        dc = th.window(t0 + r["prefill_s"], t0 + r["prefill_s"] + r["decode_s"])
        before = th.window(t0 - 2, t0)
        p, d = Thermal.summary(pf), Thermal.summary(dc)
        sp = r.get("spec") or {}
        joined.append({**{k: r.get(k) for k in ("t_start", "api", "prompt", "cached", "out", "prefill_s", "decode_s",
                                                "stop", "effort", "draft", "ahead", "queued_s")},
                       "new": r["prompt"] - r["cached"],
                       "tok_s": round(r["out"] / r["decode_s"], 1) if r["decode_s"] > 0 and r["out"] > 1 else None,
                       "pf_tok_s": round((r["prompt"] - r["cached"]) / r["prefill_s"]) if r["prefill_s"] > 0.5 else None,
                       "t_gpu_start": Thermal.summary(before)["t_gpu"],
                       "pf_mhz": p["mhz"], "pf_t_gpu": p["t_gpu"],
                       "dc_mhz": d["mhz"], "dc_t_gpu": d["t_gpu"], "dc_gpu_w": d["gpu_w"], "fan": d["fan"],
                       "therm": d["therm"], "rounds": sp.get("rounds"), "mean_k": sp.get("mean_k"),
                       "tok_round": round(sp["round_tokens"] / sp["rounds"], 2) if sp.get("rounds") else None,
                       "ms_round": sp.get("ms_round") or {},
                       # plain decode without the drafter: every step is a plain step
                       "ms_step": sp.get("ms_step") if r.get("draft") else
                       [round(1000 * r["decode_s"] / r["out"], 2), r["out"]] if r["out"] >= 8 else None,
                       "plain_steps": sp.get("plain_steps"), "exits": sp.get("exits")})

    # ---- decode: tok/s by context, then GPU cost per round by context x clock
    g = defaultdict(list)
    for j in joined:
        if j["tok_s"] and j["out"] >= 32:
            g[ctx_band(j["prompt"])].append(j)
    rows = []
    for k in sorted(g, key=lambda s: int(s.split("k")[0].split("–")[0])):
        js = g[k]
        rows.append([k, len(js), _mean([j["tok_s"] for j in js]), _mean([j["tok_round"] for j in js]),
                     _mean([j["dc_mhz"] for j in js]), max((j["dc_t_gpu"] or 0) for j in js)])
    table("Decode (replies of ≥ 32 tokens), by prompt length", rows,
          ["context", "requests", "tok/s", "tok/round", "MHz", "max °C"])

    cell = defaultdict(lambda: [0.0, 0])  # (ctx, clock, k) -> [sum ms * rounds, rounds]
    for j in joined:
        for k, (ms, n) in j["ms_round"].items():
            c = cell[(ctx_band(j["prompt"]), band(j["dc_mhz"], CLOCK), k)]
            c[0] += ms * n
            c[1] += n
        if j["ms_step"]:
            ms, n = j["ms_step"]
            c = cell[(ctx_band(j["prompt"]), band(j["dc_mhz"], CLOCK), "plain")]
            c[0] += ms * n
            c[1] += n
    ks = ["plain", "0", "1", "2", "3", "4", "5", "6", "7"]
    rows = []
    for ctx in sorted({c for c, _, _ in cell}, key=lambda s: int(s.split("k")[0].split("–")[0])):
        for _, clk in CLOCK + [(None, "?")]:
            vals = [cell.get((ctx, clk, k)) for k in ks]
            if any(vals):
                rows.append([ctx, clk] + [f"{v[0] / v[1]:.1f} ({v[1]})" if v else "" for v in vals])
    table("GPU time per decode step, ms (count): plain steps, and verify rounds by drafts checked (K), "
          "by context and GPU clock during decode", rows, ["context", "MHz"] + ["plain"] + [f"K={k}" for k in ks[1:]])

    # ---- prefill per chunk: tok/s by position x clock
    pc = defaultdict(lambda: [0.0, 0])  # (ctx band of chunk end, clock) -> [seconds, tokens]
    for e in reqs + preds:
        pf = e.get("pf") or {}
        prev, t = pf.get("start", 0), e["t_start"]
        for end, sec in pf.get("chunks", []):
            n = end - prev
            if n >= 512:  # short chunks are launch-bound
                c = pc[(ctx_band(end), band(Thermal.summary(th.window(t, t + sec))["mhz"], CLOCK))]
                c[0] += sec
                c[1] += n
            prev, t = end, t + sec
    rows = []
    for ctx in sorted({c for c, _ in pc}, key=lambda s: int(s.split("k")[0].split("–")[0])):
        rows.append([ctx] + [f"{pc[(ctx, clk)][1] / pc[(ctx, clk)][0]:.0f} ({pc[(ctx, clk)][1] // 1000}k)"
                             if (ctx, clk) in pc else "" for _, clk in CLOCK + [(None, "?")]])
    table("Prefill tok/s (tokens), chunks of ≥ 512 tokens, by position in the context and GPU clock", rows,
          ["position"] + [f"{c} MHz" for _, c in CLOCK] + ["?"])

    # ---- content: what the replies were, and how well drafts landed on each kind
    tot, by_ctx = defaultdict(lambda: [0, 0, 0.0, 0.0, 0]), defaultdict(lambda: [0, 0.0])
    for r in reqs:
        for lab, c in (r.get("content") or {}).items():
            t = tot[lab]
            t[0] += c["tokens"]
            t[1] += c["spec"]
            t[2] += c["rounds"]
            t[3] += c["drafts"]
            t[4] += c["plain"]
            b = by_ctx[(lab, ctx_band(r["prompt"]))]
            b[0] += c["spec"]
            b[1] += c["rounds"]
    n_all = sum(t[0] for t in tot.values())
    rows = [[lab, t[0], f"{t[0] / n_all:.0%}", f"{t[1] / t[2]:.2f}" if t[2] else "", f"{t[3] / t[2]:.2f}" if t[2] else "",
             f"{t[4] / t[0]:.0%}"] for lab, t in sorted(tot.items(), key=lambda kv: -kv[1][0])]
    table("Reply content: tokens by kind; tokens per speculation round and drafts checked per round; share from "
          "plain steps", rows, ["kind", "tokens", "share", "tok/round", "K", "plain"])
    ctxs = sorted({c for _, c in by_ctx}, key=lambda s: int(s.split("k")[0].split("–")[0]))
    rows = [[lab] + [f"{by_ctx[(lab, c)][0] / by_ctx[(lab, c)][1]:.2f}" if by_ctx.get((lab, c), [0, 0])[1] >= 5
                     else "" for c in ctxs] for lab in sorted(tot, key=lambda k: -tot[k][0])]
    table("Tokens per speculation round by kind and context (≥ 5 rounds)", rows, ["kind"] + ctxs)
    last = defaultdict(list)
    for r in reqs:
        last[r.get("last") or "?"].append(r)
    rows = [[k, len(v), round(sum(r["prompt"] - r["cached"] for r in v) / len(v)), round(sum(r["out"] for r in v) / len(v)),
             f"{sum(1 for r in v if r.get('stop') in ('tool_use', 'tool_calls')) / len(v):.0%}"]
            for k, v in sorted(last.items(), key=lambda kv: -len(kv[1]))]
    table("Requests by what the prompt ends with", rows, ["last", "requests", "mean new tokens", "mean out",
                                                          "reply ends in a tool call"])

    # ---- sessions: runs of requests with gaps < GAP s
    sess, cur = [], []
    for j in sorted(joined, key=lambda j: j["t_start"]):
        if cur and j["t_start"] - (cur[-1]["t_start"] + cur[-1]["prefill_s"] + cur[-1]["decode_s"]) > GAP:
            sess.append(cur)
            cur = []
        cur.append(j)
    if cur:
        sess.append(cur)
    rows = []
    for s in sess:
        if len(s) < 5:
            continue
        a0, a1 = s[0]["t_start"], s[-1]["t_start"] + s[-1]["prefill_s"] + s[-1]["decode_s"]
        m = Thermal.summary(th.window(a0, a1))
        q = max(1, len(s) // 4)
        first = _mean([j["tok_s"] for j in s[:q] if j["out"] >= 32])
        last = _mean([j["tok_s"] for j in s[-q:] if j["out"] >= 32])
        rows.append([time.strftime("%m-%d %H:%M", time.localtime(a0)), f"{(a1 - a0) / 60:.0f}", len(s),
                     max(j["prompt"] for j in s), m["busy"], m["mhz"], m["t_gpu"], m["fan"], m["therm"], first, last])
    table(f"Sessions (≥ 5 requests, gaps < {GAP} s): decode tok/s in the first and last quarter of requests", rows,
          ["start", "min", "requests", "max ctx", "busy", "MHz", "max °C", "max fan", "pressure", "tok/s first",
           "tok/s last"])

    if a.csv:
        cols = [k for k in joined[0] if k not in ("ms_round",)] if joined else []
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(joined)
        print(f"\nwrote {len(joined)} rows to {a.csv}")


if __name__ == "__main__":
    main()
