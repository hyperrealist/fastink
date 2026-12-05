"""Prompt-lookup speculation, simulated: greedy-decode recorded requests with the real engine, then
replay what an n-gram lookup drafter would have guessed at every step and how much was right.
usage: lookup_sim.py gen DUMP_DIR OUT.json   (needs the server stopped: loads its own model copy)
       lookup_sim.py sim OUT.json"""
import glob, json, sys
import numpy as np


def copy_tasks(base):
    """Copy-heavy edits on top of a recorded Claude Code request (same system prompt + tools)."""
    src = open("fastink/anthropic_api.py").read()
    path = "/home/dev/fastink/anthropic_api.py"
    num = "\n".join(f"{i + 1}\t{l}" for i, l in enumerate(src.splitlines()))
    head = [m for m in base["messages"][:2]]  # first user turn + environment system message
    head = [{"role": "user", "content": "I want to make some changes to fastink/anthropic_api.py."}] + head[1:]
    read = [{"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_r1", "name": "Read", "input": {"file_path": path}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_r1", "content": num}]}]
    asks = ["Use the Edit tool to add a one-line docstring to the function _text_of. Do it now, no explanation.",
            "Use the Edit tool to rename the variable `n_sent` to `n_marks` everywhere in to_chat (one Edit with replace_all).",
            "Use the Write tool to write the complete file back with type hints added to every function signature. Keep everything else identical."]
    out = []
    for a in asks:
        r = dict(base)
        r["messages"] = head + read + [{"role": "user", "content": a}]
        out.append(r)
    return out


def gen(dump, outp):
    import os
    sys.path.insert(0, ".")
    from fastink.server import Worker
    from fastink import anthropic_api as A
    w = Worker("models/mlx4", 65536, 1024, {"mem_gb": 6.0, "disk_dir": None})
    reqs = [json.load(open(f))["req"] for f in sorted(glob.glob(dump + "/*.json"))]
    reqs += copy_tasks(reqs[-1])
    res = []
    for i, r in enumerate(reqs):
        ids, _ = A.render(w.tok, r, "medium")
        toks = []
        p = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_tokens": 1500 if i >= 8 else 600, "seed": None}
        o = w.submit(ids, p, lambda t: toks.append(t) or True)
        print(f"req {i}: prompt {len(ids)} gen {len(toks)} @ {o['completion_tokens']/o['decode_s']:.1f} tok/s | "
              f"{w.tok.decode(toks[-60:])!r}", flush=True)
        res.append({"prompt": ids, "out": toks, "copy": i >= 8})
    json.dump(res, open(outp, "w"))


# verify cost per round in units of one decode step, for T tokens checked (from the expert-union
# measurements: experts 16.9/38.4/53.7 ms for T=1/4/8 on a ~20 ms step, + ~0.6 ms per extra token)
EXP = {1: 16.9, 2: 26.5, 3: 33.0, 4: 38.4, 5: 42.5, 6: 46.5, 7: 50.2, 8: 53.7, 9: 57.0}


def cost(T, step=20.0):
    return (step + EXP[T] - EXP[1] + 0.6 * (T - 1)) / step


def draft(ctx, n_min, n_max, K):
    a = np.asarray(ctx, np.int64)
    L = len(a)
    for n in range(n_max, n_min - 1, -1):
        if L <= n:
            continue
        suf = a[L - n:]
        # candidate starts: positions where the n-gram occurs, ending before L
        w = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hit = np.flatnonzero((w == suf).all(1))
        if hit.size:
            j = hit[-1] + n  # most recent occurrence
            d = a[j:j + K].tolist()
            if d:
                return d
    return []


def sim(outp):
    R = json.load(open(outp))
    for n_min, K in ((2, 8), (3, 8), (3, 4), (4, 8), (3, 6)):
        print(f"--- min match {n_min}, max draft {K}")
        tot = {False: [0, 0.0], True: [0, 0.0]}
        for r in R:
            ctx = list(r["prompt"])
            out = r["out"]
            i, c, rounds, acc = 0, 0.0, 0, 0
            while i < len(out):
                d = draft(ctx, n_min, 8, min(K, len(out) - i - 1) if len(out) - i > 1 else 0)
                a = 0
                while a < len(d) and out[i + a] == d[a]:
                    a += 1
                if d:
                    rounds += 1; acc += a
                    c += cost(len(d) + 1)
                else:
                    c += 1.0
                k = a + 1
                ctx += out[i:i + k]
                i += k
            tot[r["copy"]][0] += len(out); tot[r["copy"]][1] += c
            print(f"  {'copy ' if r['copy'] else 'agent'} gen {len(out):5d} | rounds w/ draft {rounds:4d}, "
                  f"avg accepted {acc / max(rounds, 1):.2f} | speedup x{len(out) / c:.2f}")
        for k, name in ((False, "recorded Claude Code turns"), (True, "copy-heavy edits")):
            n, c = tot[k]
            print(f"  => {name}: x{n / c:.2f} overall")


if __name__ == "__main__":
    gen(sys.argv[2], sys.argv[3]) if sys.argv[1] == "gen" else sim(sys.argv[2])
