"""OpenAI- and Anthropic-compatible HTTP server for Qwen4-35B-A3B (fastq4 engine). Release Phase 2.

    fastink serve          (fastink/cli.py: main() with --elastic --max-ctx 524288, after fastq4.compat.apply())
    ./serve_q4.sh          (a checkout: the same, as .venv-qwen4/bin/python -m fastink serve)

Endpoints as fastink.server (it reuses that module's HTTP handler): GET /v1/models, /health; POST
/v1/chat/completions, /v1/messages, /v1/messages/count_tokens.

Conversations: two cache slots (fastq4.session.Session). A request continues the slot whose cache it extends (live:
only the new tokens are fed) or rolls a slot back to an in-memory snapshot (restore) and feeds the rest; nothing is
written to disk. Snapshots are taken at the prompt's end, at the generation prompt's start (a retry) and, pinned,
at the end of the static system prompt and of all leading system turns (a new conversation with the same system
prompt). The second slot keeps side requests (Claude Code's auto-mode classifier, titles, subagents) from evicting
the main conversation. Exact: a request's tokens and logprobs are those of the same prompt fed in one go in the same
chunks (bench/2026-12-16-rel-session).

Sampling: the request's temperature / top_p / top_k (the model's defaults when unset: 1.0, 0.95, 20), position-keyed
(fastq4/sample.py: the same seed and position give the same token on every path). Temperature 0 is greedy, and a fresh
greedy request decodes with the MTP head (mtpgen, switch policy), which gives the same tokens.
"""
import os

for _k, _v in (("MLX_MAX_OPS_PER_BUFFER", "100000"), ("MLX_MAX_MB_PER_BUFFER", "100000"), ("Q4_QSALEN_BRANCH", "0"),
               ("Q4_QSALEN_TPL", "2048"), ("Q4_IDXTAIL", "1"), ("Q4_IDXDROP", "1"), ("HF_HUB_OFFLINE", "1")):
    os.environ.setdefault(_k, _v)

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402

import mlx.core as mx  # noqa: E402

from . import anthropic_api  # noqa: E402
from .server import KEEPALIVE_EVERY, TUNED_FOR, Cancelled, _drop_traceback, make_handler  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
NL, NE = 40, 256
# K/V rows reserved for the reply when a request starts (Claude Code asks for max_tokens 32000: 0.68 GB of rows);
# a longer reply grows the buffers as it decodes.
DECODE_ROOM = int(os.environ.get("Q4_DECODE_ROOM", 4096))
# A request goes to the largest slot (the main conversation) when it extends it, when rolling it back keeps at least
# this share of it, or when it rolls back only the main slot's last reply (a retry, or the next turn after a reply
# longer than its prompt); otherwise to the other slot.
MAIN_KEEP = 0.5


class Dialect:
    """Qwen4's chat format for fastink.server's handler (make_handler checks worker.dialect)."""

    def __init__(self, chat):
        self.chat = chat

    def anthropic(self, req, default_effort, effort_cap):
        eff = anthropic_api.cap_effort(anthropic_api.effort_for(req, default_effort), effort_cap)
        msgs, tools, n_static = self.chat.from_anthropic(req)
        ids, marks, starts_in = self.chat.render(msgs, tools, eff, n_static)
        return ids, {"marks": marks, "starts_in": starts_in, "tools": tools, "effort": eff}

    def openai(self, req, msgs, effort_cap):
        """msgs: the request's messages after fastink.server.canonicalize_messages."""
        eff = anthropic_api.cap_effort(req.get("reasoning_effort"), effort_cap)
        tools = req.get("tools") or None
        ids, marks, starts_in = self.chat.render(msgs, tools, eff)
        return ids, {"marks": marks, "starts_in": starts_in, "tools": tools, "effort": eff}

    def parser(self, on_delta, hints):
        return self.chat.parser(on_delta, hints.get("starts_in", "reasoning"), hints.get("tools"))


class Worker:
    def __init__(self, model_path, max_ctx, opts):
        self.max_ctx = max_ctx
        self.model_path = model_path   # elastic reads the repacked experts beside it
        self.opts = opts
        self.model_id = opts.get("model_id") or os.path.basename(os.path.normpath(model_path))
        self.default_effort = opts.get("effort", "none")
        self.effort_cap = opts.get("effort_cap")
        self.spec_on = True          # the MTP head for fresh greedy requests (POST /admin/spec {"draft": false})
        self.spec_fallback = True    # (Inkling's DFlash2 setting; unused here)
        self.sampling = {"top_p": 0.95, "top_k": 20}  # generation_config.json, for requests that leave them unset
        self.keepalive = float(opts.get("keepalive", 600))
        self.rec = None
        self.slots = []
        self.last_job = time.monotonic()
        self.jobs = queue.Queue()
        self._ready = threading.Event()
        self._load_err = None
        threading.Thread(target=self._loop, args=(model_path,), daemon=True).start()
        self._ready.wait()
        if self._load_err:
            raise self._load_err

    # ---------------------------------------------------------------- loading (on the worker thread)
    def _load(self, model_path):
        """Load in the gear memory allows. All-resident without --elastic and --share: fastq4.wireload (the wired
        limit first, a GPU tick per layer: rel-x14). Otherwise fastq4.poolload: every parameter but the routed
        experts, then, with --elastic, elastic.start_gear on the memory available after that load picks R
        (materialize the experts, the MTP head) or the largest pool that fits; --share caps the start pool."""
        from fastq4 import chat, idxtail, session, stack
        assert idxtail.HOST is False, "Q4_IDXDROP=1 is a release setting"
        t0 = time.perf_counter()
        share = self.opts.get("share")
        el = bool(self.opts.get("elastic"))
        head = bool(self.opts.get("head", True))
        linfo = {}
        off = g = None
        start = None
        if not el and (share is None or share >= 1.0):
            from fastq4 import wireload
            model, proc = wireload.load(model_path, info=linfo)
            S = stack.install(model, proc, model_path, head=head)
            g = S.g
        else:
            from fastq4 import elastic, memstat, poolload
            mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
            model, proc = poolload.load(model_path, info=linfo, tick=True)
            k_share = None if share is None or share >= 1.0 else elastic.k_of(int(round(share * NL * NE)) - 128)
            if el:
                gc.collect()
                mx.clear_cache()
                gear, k, start = elastic.start_gear(memstat.system()["available"])
                if k_share is not None:
                    gear, k = "O", min(k, k_share)
            else:
                gear, k = "O", k_share
            if gear == "R":
                poolload.materialize(model, model_path, info=linfo, tick=True)
                S = stack.install(model, proc, model_path, head=head)
                g = S.g
            else:
                C = elastic.C_of(k) if el else int(round(share * NL * NE)) - 128
                with poolload.pool_install(model, info=linfo):
                    S = stack.install(model, proc, model_path, head=False, off2=dict(C=C))
                off = S.off
                pr = self.opts["predictor"]
                if pr.get("mode", "rt8_lmap") != "none":
                    off.load_rt(pr["ridge"], pr["lmap"], pr["tables"], pr["sha"], alpha=pr["alpha"])
                off.set_mode(pr.get("mode", "rt8_lmap"))
        mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
        mx.set_cache_limit(int(self.opts.get("cache_bytes", 512 * 2**20)))
        tok, em = chat.load_tokenizer(model_path, getattr(proc, "tokenizer", None))
        self.dialect = Dialect(chat.Chat(tok, em))
        self.tok = tok
        self.session = session
        self.slots = [session.Session(model, proc, g=g, off=off) for _ in range(int(self.opts.get("slots", 2)))]
        self.slot_used = [0.0] * len(self.slots)
        # per slot: where its last request's reply began (the generation-prompt mark, else the prompt's length); None
        # while a request on it has not finished
        self.slot_tail = [None] * len(self.slots)
        self.model, self.S, self.off = model, S, off
        self.elastic = None
        if self.opts.get("elastic"):
            from fastq4 import elastic
            self.elastic = elastic.Elastic(self, self.opts["predictor"])
        self.load_info = dict(linfo, start=start, gear="R" if off is None else "O",
                              C=None if off is None else int(off.C), head=g is not None)
        print(f"loaded in {time.perf_counter() - t0:.1f} s: "
              f"{'R' if off is None else f'O C {off.C} (share {(off.C + 128) / (NL * NE):.2f})'}"
              f"{', MTP head' if g is not None else ''}{'; elastic' if el else ''}; "
              f"MLX active {mx.get_active_memory() / 2**30:.2f} GiB"
              f"{'' if start is None else f'; start: {start}'}", flush=True)

    # ---------------------------------------------------------------- routing between slots
    def _route(self, ids):
        """-> slot index. A slot the request extends; else the main (largest) slot when rolling it back keeps at least
        MAIN_KEEP of it or discards only its last reply; else the other slot that keeps the most; else the least
        recently used."""
        plans = [s.plan(ids) if s.cache is not None else ("fresh", 0, None) for s in self.slots]
        for i, (path, p, _) in enumerate(plans):
            if path == "live":
                return i
        sizes = [len(s.fed) if s.cache is not None else 0 for s in self.slots]
        main = max(range(len(self.slots)), key=lambda i: sizes[i])
        if sizes[main] == 0:
            return main
        path, p, _ = plans[main]
        if path == "restore" and (p >= MAIN_KEEP * sizes[main]
                                  or (self.slot_tail[main] is not None and p >= self.slot_tail[main])):
            return main
        rest = [i for i in range(len(self.slots)) if i != main] or [main]
        best = max(rest, key=lambda i: plans[i][1])
        if plans[best][1] > 0:
            return best
        empty = [i for i in rest if self.slots[i].cache is None]
        if empty:
            return empty[0]
        return min(rest, key=lambda i: self.slot_used[i])

    def _fit(self, i, rows):
        """Drop other slots' caches when the total would pass max_ctx rows."""
        for j in sorted(range(len(self.slots)), key=lambda j: self.slot_used[j]):
            s = self.slots[j]
            if j == i or s.cache is None:
                continue
            if rows + sum(len(x.fed) for k, x in enumerate(self.slots) if k != i and x.cache is not None) <= self.max_ctx:
                break
            print(f"[slots] dropping slot {j} ({len(s.fed)} tokens) for room", flush=True)
            s.reset()
            gc.collect()
            mx.clear_cache()

    # ---------------------------------------------------------------- one request
    def _generate(self, job):
        from fastq4 import sample as samplemod
        ids, p, h = job["ids"], job["params"], job.get("hints") or {}
        N = len(ids)
        if N >= self.max_ctx:
            raise ValueError(f"prompt ({N} tokens) exceeds max context {self.max_ctx}")
        # prompt + reply <= max_ctx: generate_step feeds every returned token, so the cache ends at N + max_tokens rows
        max_tokens = max(1, min(p["max_tokens"], self.max_ctx - N))
        i = self._route(ids)
        slot = self.slots[i]
        room = min(max_tokens, DECODE_ROOM)
        self._fit(i, N + room + 64)
        ev = None
        if self.elastic is not None:
            ev = self.elastic.before(i, ids, room, slot.plan(ids)[0] if slot.cache is not None else "fresh")
            if ev["action"] or ev["dropped"]:
                print(f"[elastic] slot {i} {ev['path']} N={N}: {ev['action'] or 'keep'} -> {ev['gear']}"
                      f"{'' if ev['gear'] == 'R' else ' k=' + str(ev['k'])}, dropped {ev['dropped']}, "
                      f"available {ev['avail'] / 2**30:.2f} GiB, {ev['t_apply_s']} s", flush=True)
            self.record("elastic", **{k: v for k, v in ev.items() if k != "t"})
        sample, seed = samplemod.make_sample(p["temperature"], p["top_p"], p["top_k"], p.get("seed"))
        marks = h.get("marks") or {}
        mark = [marks["gen"]] if "gen" in marks else None
        pins = sorted({marks[k] for k in ("system", "env") if k in marks})
        emit = job["emit"]
        mx.reset_peak_memory()
        tw = time.time()
        self.slot_tail[i] = None
        r = slot.generate(ids, max_tokens, mark=mark, pin=pins, on_token=lambda t: bool(emit(t)),
                          head=self.spec_on, sample=sample, room=DECODE_ROOM)
        self.slot_used[i] = time.monotonic()
        self.slot_tail[i] = mark[0] if mark else N
        n = len(r["tokens"])
        ttft = r["ttft_s"] if r["ttft_s"] is not None else r["total_s"]
        note = f" | slot {i} {r['path']} at {r['start']}"
        if ev is not None:
            note += f" | gear {ev['gear']}{'' if ev['gear'] == 'R' else ' k=' + str(ev['k'])}"
        if r.get("mtp"):
            note += f" | MTP accept {r['mtp'].get('accept_rate')}"
        return {"prompt_tokens": N, "cached_tokens": r["start"], "completion_tokens": n,
                "prefill_s": ttft, "decode_s": max(r["total_s"] - ttft, 0.0),
                "finish_reason": "length" if r["finish"] == "length" else "stop", "spec": note, "ahead": False,
                "peak_gb": mx.get_peak_memory() / 1e9, "peak_gib": mx.get_peak_memory() / 2**30,
                "t_start": tw, "queued_s": tw - job.get("t_sub", tw), "max_tokens": max_tokens,
                "temperature": p["temperature"], "seed": seed,
                "pf": {"slot": i, "path": r["path"], "start": r["start"], "snapshots": r["snapshots"],
                       "kv_grown_layers": r["kv_grown_layers"], "plan_s": r["plan_s"]},
                "spec_stats": r.get("mtp"), "content": None}

    def record(self, kind, **fields):
        if self.rec is not None:
            self.rec.event(kind, **fields)

    def log_request(self, res, **extra):
        if self.rec is None:
            return
        self.record("request", t_start=round(res["t_start"], 3), queued_s=round(res["queued_s"], 3),
                    prompt=res["prompt_tokens"], cached=res["cached_tokens"], out=res["completion_tokens"],
                    prefill_s=round(res["prefill_s"], 3), decode_s=round(res["decode_s"], 3),
                    max_tokens=res["max_tokens"], temperature=res["temperature"], peak_gib=round(res["peak_gib"], 2),
                    mtp=res["spec_stats"], pf=res["pf"], **extra)

    def predict(self, *a, **kw):
        """(Inkling's reply prefill ahead; not used with Qwen4: the reply's snapshot covers the next request.)"""

    # ---------------------------------------------------------------- the worker thread
    def _loop(self, model_path):
        try:
            self._load(model_path)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._load_err = e
        self._ready.set()
        if self._load_err:
            return
        tick = mx.zeros((1,))
        while True:
            warm = time.monotonic() - self.last_job < self.keepalive
            try:
                job = self.jobs.get(timeout=KEEPALIVE_EVERY if warm else None)
            except queue.Empty:
                mx.eval(tick + 1)   # keeps the GPU powered and the weights wired (HARDWARE.md "GPU power-down")
                continue
            self.last_job = time.monotonic()
            if job.get("alive") and not job["alive"]():
                job["done"](None, Cancelled())
                continue
            try:
                res = self._generate(job)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                _drop_traceback(e)
                gc.collect()
                mx.clear_cache()
                print(f"[error] request failed (MLX peak {mx.get_peak_memory() / 2**30:.2f} GiB); now "
                      f"{mx.get_active_memory() / 2**30:.2f} GiB active", flush=True)
                self.record("error", peak_gib=round(mx.get_peak_memory() / 2**30, 2))
                job["done"](None, e)
                continue
            job["done"](res, None)
            self.last_job = time.monotonic()

    def submit(self, ids, params, emit, hints=(), alive=None, tick=None):
        box, ev = {}, threading.Event()

        def done(res, err):
            box["res"], box["err"] = res, err
            ev.set()

        self.jobs.put({"ids": ids, "params": params, "emit": emit, "done": done, "hints": hints, "alive": alive,
                       "t_sub": time.time()})
        while not ev.wait(5.0):
            if tick is not None:
                tick()
        res, err = box.pop("res"), box.pop("err")
        if err is not None:
            try:
                raise err
            finally:
                err = None
        return res


NO_PREDICTOR = {"mode": "none"}     # the pool loads routed experts on demand (LRU); no prefetch lists


def predictor_assets(path):
    """The rt8_lmap predictor files with their SHA-256 and the fitted alphas (fastq4/assets.py: the packed folder
    models/qwen4-predictor when present, else the fctl freeze; same bytes either way)."""
    from fastq4 import assets
    return assets.predictor(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fastink serve")
    ap.add_argument("--model", default=None,
                    help="prepared model folder, or a folder name in the models folder (default: qwen4-ext-il there)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-ctx", type=int, default=131072, help="K/V rows across all slots")
    ap.add_argument("--share", type=float, default=None,
                    help="resident share of routed experts (offload2's pool, see --predictor); default all "
                         "resident with the MTP head")
    ap.add_argument("--elastic", action="store_true",
                    help="size the expert pool per request from available memory (start R, or O at --share; "
                         "fastq4/elastic.py); --max-ctx then only caps the slots' total")
    ap.add_argument("--predictor", choices=("none", "rt8_lmap"), default="none",
                    help="the pool gear's expert prefetch: none (on-demand loads, the public default) or rt8_lmap "
                         "(needs its data files, fastq4/assets.py; not distributed in v0.0.1)")
    ap.add_argument("--tables", default=None, help="rt8_lmap's prior tables (tables_prior.npz)")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--cache-mb", type=int, default=512, help="MLX buffer cache limit")
    ap.add_argument("--max-effort", default="medium")
    ap.add_argument("--anthropic-effort", default="none")
    ap.add_argument("--telemetry", default="")
    ap.add_argument("--gpu-keepalive", type=float, default=600)
    a = ap.parse_args(argv)
    from fastq4 import paths
    try:
        model_path = paths.local(a.model) if a.model else paths.require(paths.model(), "config.json", "Model")
    except FileNotFoundError as e:
        ap.exit(2, f"fastink serve: {e}\n")
    info = mx.device_info()
    gpu, mem_gb = info.get("device_name", "unknown GPU"), info.get("memory_size", 0) / 2**30
    if (gpu, round(mem_gb)) != TUNED_FOR:
        print(f"note: tuned on an {TUNED_FOR[0]} with {TUNED_FOR[1]} GB; this is an {gpu} with {mem_gb:.0f} GB",
              flush=True)
    opts = {"share": a.share, "slots": a.slots, "elastic": a.elastic, "cache_bytes": a.cache_mb * 2**20, "effort": a.anthropic_effort,
            "effort_cap": a.max_effort or None, "keepalive": a.gpu_keepalive}
    if a.elastic or (a.share is not None and a.share < 1.0):
        opts["predictor"] = NO_PREDICTOR if a.predictor == "none" else predictor_assets(a.tables)
    print("loading model...", flush=True)
    worker = Worker(model_path, a.max_ctx, opts)
    if a.telemetry:
        import atexit
        from . import telemetry
        rec = telemetry.Recorder(a.telemetry)
        rec.start_sampler()
        atexit.register(rec.stop)
        rec.event("start", args=vars(a), env={k: v for k, v in os.environ.items() if k.startswith(("Q4_", "MLX_"))},
                  mlx=mx.__version__, gpu=gpu, mem_gb=round(mem_gb))
        worker.rec = rec
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(worker))
    print(f"serving {worker.model_id} on http://{a.host}:{a.port}/v1 (OpenAI) and /v1/messages (Anthropic)",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
