"""Replies and server-log routing of one run here against a v0.0.1 run (README.md). Standard library only.

    python3 -I compare.py RUN REF_REPLIES REF_LOG      e.g. compare.py w-smoke ci3 ci3

RUN is under raw/ here; the references are under ../2026-12-17-rel-v001/raw/. Prints one line per request and a
total; exits 1 if any reply or routing tuple differs.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, "..", "2026-12-17-rel-v001", "raw")
FIELDS = ("text", "reasoning", "finish", "usage")    # usage without its timings: token counts only
LINE = re.compile(r"prompt (\d+) \(cached (\d+).*?prefill ([\d.]+)s \| gen (\d+) @ ([\d.]+) tok/s \| (\w+) \| "
                  r"slot (\d+) (\w+) at (\d+) \| gear (\w+)")


def replies(folder):
    with open(os.path.join(folder, "client.jsonl")) as f:
        return [r for r in map(json.loads, f) if r["kind"] != "summary"]


def counts(v):
    return {k: w for k, w in v.items() if k != "timings"} if isinstance(v, dict) else v


def routes(folder):
    """(routing tuple, prefill s, tok/s) per request line of the server log in runlog.txt."""
    out = []
    with open(os.path.join(folder, "runlog.txt")) as f:
        for line in f:
            m = LINE.search(line)
            if m:
                p, c, pre, g, rate, fin, slot, path, at, gear = m.groups()
                out.append(((int(p), int(c), int(g), fin, int(slot), path, int(at), gear), float(pre), float(rate)))
    return out


def main(run, ref_replies, ref_log):
    a, b = replies(os.path.join(HERE, "raw", run)), replies(os.path.join(REL, ref_replies))
    ra, rb = routes(os.path.join(HERE, "raw", run)), routes(os.path.join(REL, ref_log))
    bad = 0
    if len(a) != len(b) or len(ra) != len(rb) or len(a) != len(ra):
        print(f"counts differ: replies {len(a)} vs {len(b)}, log lines {len(ra)} vs {len(rb)}")
        bad += 1
    for x, y, (rx, px, tx), (ry, py, ty) in zip(a, b, ra, rb):
        diff = [k for k in FIELDS if counts(x.get(k)) != counts(y.get(k))] + ([] if x["kind"] == y["kind"] else ["kind"])
        same_route = rx == ry
        bad += bool(diff) + (not same_route)
        print(f"{x['kind']:16s} reply {'equal' if not diff else 'DIFFERS ' + ','.join(diff):8s}  "
              f"route {'equal' if same_route else 'DIFFERS'} {rx}{'' if same_route else ' vs ' + str(ry)}  "
              f"prefill {px:.2f} s (ref {py:.2f})  {tx:.1f} tok/s (ref {ty:.1f})")
    print(f"{run}: {len(a)} requests, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
