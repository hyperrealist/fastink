"""rel-ref15: a layer-streamed stock reference for exactness checks deeper than stock generate fits (release item 15).

Stock mlx-vlm 0.8.3 modules and functions, no fastq4. The prompt goes through the model one layer at a time:
for layer l = 0..39, every prompt chunk (generate_step's bounds: 2,048-token chunks up to N - 1) through the layer's
module __call__ (stock's prefill path), then the last prompt token and the teacher-forced generated tokens one at a
time through the same module __call__ (stock's T = 1 path for this model: LanguageModel._supports_batch_invariant_decode
is False because lm_head is 6-bit, so Qwen3_5's dispatch sends T = 1 through Qwen4ExpModel.__call__; Amendment 1). The
head (Qwen4ExpModel's hyper_connection_mixer, then project_logits(., lm_head, 1) as Qwen3_5 LanguageModel.__call__)
runs at the end over the T = 1 positions; logprobs = logits - logsumexp (stock _step), token = argmax (greedy).

Only one layer's weights and state are alive at a time; the residual between layers is kept as a list of per-chunk
bf16 arrays (no single buffer, no copy on assign). Nothing is written to disk but this script's small JSONL.

Inputs that stock computes from its own state are captured from stock itself: generate_step's kwargs come from
model.get_input_embeddings on the full prompt (as generate_step), and each call's position_ids are taken by calling
stock's LanguageModel.__call__ in generate_step's order (every chunk with the prompt kwargs, the last prompt token
with them, then decode with none) on stub caches that carry only the offset, with Qwen4ExpModel.__call__ and
_batch_invariant_decode replaced by recorders that stop the call; every call must reach the module recorder. Masks are computed by stock's builders from the
first layer of each kind's own cache at the same offset (stock builds them before layer 0 from cache[fa_idx] and
cache[ssm_idx]); anything but None or a string stops the run.

usage: ref_driver.py --depth D --tokens TOKENS.json --out OUT.jsonl [--gen G]
  TOKENS.json: {"toks": [...]} (the generated tokens to teacher-force; the first G are used)
Rows: start, prompt, capture, layer (one per layer: seconds, MLX peak / active, per-chunk peaks of QSA layers),
step (one per generated position: logprob h16, argmax, top-5 ids and logprobs, the teacher token and whether it equals
the argmax), done.
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--tokens", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gen", type=int, default=None)
ap.add_argument("--model", default="models/qwen4-ext-il")
A = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
os.chdir(REPO)
PROMPT_SHA_512 = "b6a472c9fdfe8311a4fa22436633b193ae0f158eb3d0429930d42debaedac179"   # e2a's 522,240-token prompt
D_FULL = 522240
STEP = 2048                                                                           # DEFAULT_PREFILL_STEP_SIZE


def out(kind, **row):
    row = {"kind": kind, "t": round(time.time(), 3), **row}
    with open(A.out, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps(row, default=str)[:400], flush=True)


def h16(a):
    """sha256 (16 hex) of an array's bits (bf16 viewed as uint16), the project's logprob hash."""
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return hashlib.sha256(np.array(a).tobytes()).hexdigest()[:16]


def swapouts():
    s = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(s.split("Swapouts:")[1].split(".")[0])


import mlx_vlm  # noqa: E402
from mlx_vlm import load  # noqa: E402
from mlx_vlm.generate.common import generation_stream  # noqa: E402
from mlx_vlm.models import cache as cache_mod  # noqa: E402
from mlx_vlm.models.base import project_logits  # noqa: E402
from mlx_vlm.models.qwen3_5 import language as L35  # noqa: E402
from mlx_vlm.models.qwen4_exp import language as L4  # noqa: E402

BIF = L4._QWEN4_BATCH_INVARIANT_FORWARD
try:
    toks_all = json.load(open(A.tokens))["toks"]
except ValueError:                              # a JSONL run file: the last row that carries the tokens
    toks_all = [r for r in (json.loads(x) for x in open(A.tokens) if x.strip()) if "toks" in r][-1]["toks"]
G = A.gen or len(toks_all)
TOKS = [int(x) for x in toks_all[:G]]
assert len(TOKS) == G
out("start", depth=A.depth, gen=G, model=A.model, mlx=mx.__version__, mlx_vlm=mlx_vlm.__version__,
    tokens_file=A.tokens, tokens_sha=hashlib.sha256(np.asarray(TOKS, np.int64).tobytes()).hexdigest(),
    swapouts=swapouts(), env={k: v for k, v in os.environ.items() if k.startswith(("MLX_", "Q4_"))},
    git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())

t0 = time.perf_counter()
model, proc = load(A.model, lazy=True, trust_remote_code=True)
lm = model.language_model
inner = lm.model
NL = len(inner.layers)
HC = inner.args.hc_count
out("loaded", s=round(time.perf_counter() - t0, 1), active=mx.get_active_memory(), layers=NL, hc=HC,
    fa_idx=inner.fa_idx, ssm_idx=inner.ssm_idx, tie=bool(lm.args.tie_word_embeddings),
    bif_supported=bool(lm._supports_batch_invariant_decode()))

# ---- the prompt: e2a's construction (rel-p1mem long.py / e2b_srv.py), corpus built at the 512k limit; a depth D
# prompt is the first D tokens of the 512k one ---------------------------------------------------------------------
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
paths = sorted(glob.glob(os.path.join(os.path.dirname(mlx_vlm.__file__), "**", "*.py"), recursive=True))
text, n = [], 0
for f in paths:
    text.append(open(f, errors="replace").read())
    n += len(text[-1])
    if n > 4 * (D_FULL + 5000) + 400_000:
        break
corpus = tok.encode("\n\n".join(text), add_special_tokens=False)
full = [int(x) for x in corpus[5000:5000 + D_FULL]]
del corpus, text
full_sha = hashlib.sha256(np.asarray(full, np.int64).tobytes()).hexdigest()
ids = full[:A.depth]
out("prompt", depth=len(ids), full_sha=full_sha, full_equal_e2a=full_sha == PROMPT_SHA_512,
    sha=hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest(), first=ids[:8])
if full_sha != PROMPT_SHA_512 or len(ids) != A.depth:
    out("abort", reason="prompt differs from e2a's construction")
    sys.stdout.flush()
    os._exit(2)
del full

N = len(ids)
ids_arr = mx.array([ids])                       # int32, as stream_generate's mx.array([ids])
bounds, a = [], 0
while N - a > 1:                                # generate_step: chunk while more than one prompt token is left
    b = a + min(STEP, N - a - 1)
    bounds.append((a, b))
    a = b
assert a == N - 1
with mx.stream(generation_stream):
    emb = model.get_input_embeddings(ids_arr, None, mask=None)
inputs_embeds = emb.inputs_embeds               # (1, N, H) lazy; stock slices its chunks from the full array
KW = {k: v for k, v in emb.to_dict().items() if k != "inputs_embeds" and v is not None}


# ---- capture stock's position_ids for every call, in generate_step's order ------------------------------------------
class _Cap(Exception):
    pass


class _Stub:
    def __init__(self):
        self.offset = 0


REC = {}


def _rec_model(self, inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None, **kw):
    REC.update(path="module", pos=position_ids, mask=mask, n=inputs.shape[1])
    raise _Cap


def _rec_bif(inputs, *, cache, inputs_embeds=None, position_ids=None, skip_logits=False):
    REC.update(path="bif", pos=position_ids, mask=None, n=inputs.shape[1])
    raise _Cap


stubs = [_Stub() for _ in range(NL)]
_orig = L4.Qwen4ExpModel.__call__
L4.Qwen4ExpModel.__call__ = _rec_model
lm._batch_invariant_decode = _rec_bif


def _call(path, n, *args, **kw):
    REC.clear()
    try:
        lm(*args, cache=stubs, **kw)
    except _Cap:
        pass
    assert REC.get("path") == path and REC["n"] == n and REC["mask"] is None, (path, n, REC.get("path"))
    for s in stubs:
        s.offset += n
    return REC["pos"]


TOK_ARR = [None] + [mx.array([[t]], dtype=mx.uint32) for t in TOKS[:-1]]   # decode input p = token p - 1 (y[None])
try:
    with mx.stream(generation_stream):
        P_CH = [_call("module", b - a, inputs=ids_arr[:, a:b], inputs_embeds=inputs_embeds[:, a:b], n_to_process=b - a,
                      **KW, logits_to_keep=1) for a, b in bounds]
        P_DEC = [_call("module", 1, ids_arr[:, -1:], inputs_embeds=inputs_embeds[:, -1:], **KW, logits_to_keep=1)]
        P_DEC += [_call("module", 1, TOK_ARR[p], inputs_embeds=None, logits_to_keep=1) for p in range(1, G)]
finally:
    L4.Qwen4ExpModel.__call__ = _orig
    del lm._batch_invariant_decode
mx.eval(P_CH, P_DEC)
out("capture", chunks=len(bounds), first_bounds=bounds[:2], last_bounds=bounds[-2:], kw=sorted(KW),
    pos_chunk_shape=list(P_CH[0].shape), pos_dec_shape=list(P_DEC[-1].shape), pos_dtype=str(P_DEC[-1].dtype),
    pos_chunk0=[int(x) for x in np.array(P_CH[0]).reshape(-1)[:3]],
    pos_last_chunk_end=int(np.array(P_CH[-1]).reshape(-1)[-1]),
    pos_dec=[int(np.array(P_DEC[p]).reshape(-1)[0]) for p in (0, min(1, G - 1), G - 1)])
assert int(np.array(P_DEC[0]).reshape(-1)[0]) == N - 1 and int(np.array(P_DEC[-1]).reshape(-1)[0]) == N + G - 2

# ---- the layers ---------------------------------------------------------------------------------------------------
cache = cache_mod.make_prompt_cache(lm)
assert len(cache) == NL
layers = inner.layers
RES = [None] * len(bounds)
DRES = [None] * G
FA_CH, SSM_CH, FA_DEC, SSM_DEC = {}, {}, {}, {}


def _mask_ok(m, where):
    if m is not None and not isinstance(m, str):
        out("abort", reason=f"array mask at {where}: {type(m)} {getattr(m, 'shape', None)}")
        sys.stdout.flush()
        os._exit(3)
    return m


t_all = time.perf_counter()
for li in range(NL):
    layer = layers[li]
    c = cache[li]
    lin = bool(layer.is_linear)
    tl = time.perf_counter()
    mx.reset_peak_memory()
    mx.eval(layer.parameters())
    w_active = mx.get_active_memory()
    peaks = []
    with mx.stream(generation_stream):
        for j, (a, b) in enumerate(bounds):
            h = mx.tile(inputs_embeds[:, a:b], (1, 1, HC)) if li == 0 else RES[j]
            if li == inner.fa_idx:
                FA_CH[j] = _mask_ok(L4._create_qwen4_exp_attention_mask(h, c), f"chunk {j} fa")
            if li == inner.ssm_idx:
                SSM_CH[j] = _mask_ok(L35._create_qwen3_5_ssm_mask(h, c), f"chunk {j} ssm")
            m = SSM_CH[j] if layer.is_linear else FA_CH[j]
            o = layer(h, ids_arr[:, a:b], mask=m, cache=c, position_ids=P_CH[j])
            mx.eval(o, [x for x in c.state if x is not None] if isinstance(c.state, (list, tuple)) else c.state)
            RES[j] = o
            del h, o
            mx.clear_cache()
            if not layer.is_linear:
                peaks.append(round(mx.get_peak_memory() / 1e9, 3))
        tp = time.perf_counter()
        for p in range(G):
            if li == 0:
                e = inputs_embeds[:, -1:] if p == 0 else inner.embed_tokens(TOK_ARR[p])
                h = mx.tile(e, (1, 1, HC))
            else:
                h = DRES[p]
            if li == inner.fa_idx:
                FA_DEC[p] = _mask_ok(L4._create_qwen4_exp_attention_mask(h, c), f"dec {p} fa")
            if li == inner.ssm_idx:
                SSM_DEC[p] = _mask_ok(L35._create_qwen3_5_ssm_mask(h, c), f"dec {p} ssm")
            m = SSM_DEC[p] if layer.is_linear else FA_DEC[p]
            inp = ids_arr[:, -1:] if p == 0 else TOK_ARR[p]
            o = layer(h, inp, mask=m, cache=c, position_ids=P_DEC[p])
            mx.eval(o, [x for x in c.state if x is not None] if isinstance(c.state, (list, tuple)) else c.state)
            DRES[p] = o
            del h, o
            if p % 256 == 255:
                mx.clear_cache()
    if li == 0:
        del inputs_embeds, emb
        assert RES[0].dtype == mx.bfloat16, RES[0].dtype
    peak = mx.get_peak_memory()
    act = mx.get_active_memory()
    layers[li] = None                           # drop the layer's weights and its state
    cache[li] = None
    del layer, c
    gc.collect()
    mx.clear_cache()
    out("layer", li=li, is_linear=lin, s=round(time.perf_counter() - tl, 2), dec_s=round(time.perf_counter() - tp, 2),
        w_active_gb=round(w_active / 1e9, 3), peak_gb=round(peak / 1e9, 3), active_end_gb=round(act / 1e9, 3),
        after_free_gb=round(mx.get_active_memory() / 1e9, 3), qsa_chunk_peaks=peaks or None, swapouts=swapouts())

# ---- the head over the T = 1 positions ----------------------------------------------------------------------------
mx.eval(inner.hyper_connection_mixer.parameters())
if lm.args.tie_word_embeddings:
    mx.eval(inner.embed_tokens.parameters())
else:
    mx.eval(lm.lm_head.parameters())
mism = 0
with mx.stream(generation_stream):
    for p in range(G):
        lh = inner.hyper_connection_mixer(DRES[p])
        proj = inner.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
        logits = project_logits(lh, proj, 1)
        logits = logits[:, -1, :]
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = logprobs.squeeze(0)
        top = mx.argsort(-lp.astype(mx.float32))[:5]
        mx.eval(lp, top)
        ti = [int(x) for x in np.array(top)]
        tv = [float(x) for x in np.array(lp[top].astype(mx.float32))]
        am = int(mx.argmax(lp).item())
        mism += am != TOKS[p]
        out("step", p=p, h16=h16(lp), dtype=str(lp.dtype), argmax=am, teacher=TOKS[p], equal=am == TOKS[p],
            top_ids=ti, top_lp=tv, margin=round(tv[0] - tv[1], 6))
        DRES[p] = None
out("done", s=round(time.perf_counter() - t_all, 1), gen=G, argmax_mismatches=mism, peak_gb=round(mx.get_peak_memory() / 1e9, 3),
    swapouts=swapouts())
sys.stdout.flush()
os._exit(0)
