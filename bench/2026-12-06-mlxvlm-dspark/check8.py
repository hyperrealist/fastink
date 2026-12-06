"""The separate check of the eighth review's findings 1, 2, 4, 5, 6 (CPU + GPU + DRAM only), as run then."""
import gzip, json, os, re, statistics as st
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")  # kept after the ninth review; only this line changed
OLD, NEW = f"{B}/2026-12-05-engines", f"{B}/2026-12-06-mlxvlm-dspark/data"
RUNS = {"e_fastink": OLD, "e_mlxvlm": OLD, "e_llama_plain_32k_r2": OLD, "e_llama_dspark_nocram": OLD,
        "fink_1": NEW, "vlm_1": NEW, "vlm_ds_1": NEW, "vlm_ds_2": NEW}
SOC = ("gpu_w", "cpu_w", "dram_w")
def jsonl(p):
    for q in (p, p + ".gz"):
        if os.path.exists(q):
            return [json.loads(l) for l in (gzip.open(q, "rt") if q.endswith(".gz") else open(q)) if l.strip()]
    return []
def integ(power, a, b, keys=SOC):
    e = 0.0
    for p, q in zip(power, power[1:]):
        lo, hi = max(a, p["t"]), min(b, q["t"])
        if hi > lo:
            e += (hi - lo) * sum(q.get(k) or 0.0 for k in keys)
    return e
D = {}
for run, d in RUNS.items():
    power = sorted(jsonl(f"{d}/power_{run}.jsonl"), key=lambda q: q["t"])
    rows = [r for r in jsonl(f"{d}/cmp_{run}.jsonl") if str(r.get("test", "")).startswith("agent") and not r.get("err") and r.get("decode_tps")]
    out = []
    for r in rows:
        a = r["t_start"]; f = a + r["ttft"]; b = f + r["decode_s"]
        out.append(dict(key=re.sub(r"\s+", " ", r["test"]), seed=int(re.search(r"seed=(\d+)", r["test"]).group(1)),
                        pre=integ(power, a, f), dec=integ(power, f, b), post2=integ(power, b, b + 2) / 2,
                        n=r["completion_tokens"], cached=r.get("cached_tokens") or 0, prompt=r["prompt_tokens"],
                        cap=r["completion_tokens"] >= 1024))
    inw = [q for q in power if any(o["dec"] is not None and False for o in out)]
    wins = [(r["t_start"] + r["ttft"], r["t_start"] + r["ttft"] + r["decode_s"]) for r in rows]
    inw = [q for q in power if any(x <= q["t"] <= y for x, y in wins)]
    temps = {k: st.median([q[k] for q in inw if isinstance(q.get(k), (int, float))]) for k in ("t_die", "t_gpu", "t_cpu") if any(isinstance(q.get(k), (int, float)) for q in inw)}
    fan = [sum(q["fan"]) if isinstance(q.get("fan"), list) else q.get("fan") for q in inw if q.get("fan")]
    therm = [sum(q.get("therm") == k for q in inw) for k in (0, 1, 2)]
    D[run] = out
    print(f"{run}: {len(out)} turns, tokens {sum(o['n'] for o in out)}, at cap {sum(o['cap'] for o in out)}; "
          f"temps {', '.join(f'{k} {v:.2f}' for k, v in temps.items())}; fan {st.median(fan) if fan else '-'}; therm n/m/h {therm}; "
          f"post-turn 2 s SoC W median {st.median(o['post2'] for o in out):.1f}")
def ratios(a, b, sel=lambda o: True):
    A = [o for o in D[a] if sel(o)]; Bb = [o for o in D[b] if sel(o)]
    def per(rows, whole):
        e = [(o["pre"] + o["dec"] if whole else o["dec"]) for o in rows]
        return st.median(x / o["n"] for x, o in zip(e, rows)), sum(e) / sum(o["n"] for o in rows)
    (dm, da), (wm, wa) = per(A, False), per(A, True)
    (dmb, dab), (wmb, wab) = per(Bb, False), per(Bb, True)
    return dm / dmb, da / dab, wm / wmb, wa / wab
print("\nfastink / other, decode median, decode all -> whole median, whole all")
for a, b in [("e_fastink", "e_llama_plain_32k_r2"), ("e_fastink", "e_llama_dspark_nocram"), ("e_fastink", "e_mlxvlm"),
             ("fink_1", "vlm_1"), ("fink_1", "vlm_ds_1"), ("fink_1", "vlm_ds_2")]:
    print(f"  {a}/{b}: all seeds " + ", ".join(f"{x:.3f}" for x in ratios(a, b))
          + " | seed 1 only " + ", ".join(f"{x:.3f}" for x in ratios(a, b, lambda o: o["seed"] == 1)))
# counterfactual: llama.cpp's prefill on seeds 2-3 replaced by its own seed-1 prefill for the same prompt
L = D["e_llama_plain_32k_r2"]; F = D["e_fastink"]
pre1 = {re.sub(r"seed=\d+", "", o["key"]): o["pre"] for o in L if o["seed"] == 1}
Lc = [dict(o, pre=pre1[re.sub(r"seed=\d+", "", o["key"])] if o["seed"] > 1 else o["pre"]) for o in L]
w = lambda rows: (st.median((o["pre"] + o["dec"]) / o["n"] for o in rows), sum(o["pre"] + o["dec"] for o in rows) / sum(o["n"] for o in rows))
fm, fa = w(F); lm, la = w(Lc)
print(f"\ncounterfactual vs llama.cpp (its seed-1 prefill on seeds 2-3): median {fm / lm:.3f}, all {fa / la:.3f}")
print("llama.cpp seeds 2-3 cached/prompt:", sorted((o["cached"], o["prompt"]) for o in L if o["seed"] > 1))
# per-turn ratio, same prompts
for a, b in [("e_fastink", "e_llama_plain_32k_r2"), ("e_fastink", "e_mlxvlm"), ("fink_1", "vlm_1"), ("fink_1", "vlm_ds_1"), ("fink_1", "vlm_ds_2")]:
    mb = {o["key"]: o for o in D[b]}
    pr = [(o["pre"] + o["dec"]) / (mb[o["key"]]["pre"] + mb[o["key"]]["dec"]) for o in D[a] if o["key"] in mb]
    tot = sum(o["pre"] + o["dec"] for o in D[a] if o["key"] in mb) / sum(mb[o["key"]]["pre"] + mb[o["key"]]["dec"] for o in D[a] if o["key"] in mb)
    print(f"per turn {a}/{b}: {len(pr)} matched, median of ratios {st.median(pr):.3f}, total energy ratio {tot:.3f}")
print()
for run in D:
    tot = sum(o["pre"] + o["dec"] for o in D[run]); post = sum(o["post2"] * 2 for o in D[run])
    print(f"{run}: whole-turn SoC energy {tot:.0f} J over {len(D[run])} turns; 2 s after the last token {post:.0f} J ({post / tot:.1%})")
