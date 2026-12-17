"""QSA prefill attention kernels (fastq4/qsa.py's and fastq4/qsapf.py's) with the query count as a runtime value
instead of a template constant. Meant to be bit-exact against stock mlx-vlm 0.8.3, as those kernels are.

Both kernels (and stock's) take Q_LEN, the chunk's number of queries, as a template argument, so every new chunk
length compiles a new Metal library: once per length per process, and the first time ever a full compile (macOS
keeps compiled Metal code on disk between processes). A server sees a new last-chunk length on most turns.

Here the kernel source starts with `const int Q_LEN = int(queries_shape[2]);` (MLX passes `queries_shape` when the
source names it) and the template list drops Q_LEN; nothing else changes. Q_LEN only indexes (row to query and
batch, offsets into queries, query_ends, block_indices and out), integer arithmetic either way, so the floating-point
work and its order are the same.

`install()` after fastq4/qsa.py's and fastq4/qsaskip.py's installs: it swaps the kernel objects those modules call
(qsa._kernel, qsapf._KERNEL); their checks and input preparation stay as they are. Decode does not reach them.

[2026-12-07, after Stage 0 (bench/2026-12-07-q4-qsalen): exact; a new length cost the template kernels 61-64 ms per
kernel the first time on this machine and 0.3-0.6 ms in a later process (disk cache); the run-time kernel was 0.3-0.9%
slower per call. Added for Stage 0b: BRANCH (above) and TPL_LENS, query counts that keep the template kernel (the
engine's own, unchanged), e.g. {2048}: full chunks keep the constant, only other lengths run here. BRANCH = 0 with
TPL_LENS empty is the Stage 0 version (same source, same kernel names).]
"""
from functools import lru_cache

import mlx.core as mx

from fastq4 import qsa, qsapf

LINE = "    const int Q_LEN = int(queries_shape[2]);\n"
# BRANCH = 1: the grid row's split into query and batch skips the division when the row is in the first batch entry
# (t < Q_LEN gives query_idx = t, batch_idx = 0: the same values). A division by a run-time int costs every thread
# some instructions that a division by a template constant does not (Stage 0: rt 0.4-1.0% slower per call).
BRANCH = 0
_DIV = """        query_idx = t % Q_LEN;
        batch_idx = t / Q_LEN;
"""
_DIV_BRANCH = """        if (t < Q_LEN) {
            query_idx = t;
            batch_idx = 0;
        } else {
            query_idx = t % Q_LEN;
            batch_idx = t / Q_LEN;
        }
"""
TPL_LENS = frozenset()
STATS = {"calls": 0, "tpl": 0}
_orig = {}


def _source(src, branch):
    assert "Q_LEN" in src and "queries_shape" not in src
    if branch:
        assert src.count(_DIV) == 1
        src = src.replace(_DIV, _DIV_BRANCH)
    return LINE + src


class _Runtime:
    """Calls `kernel` with the same arguments minus the Q_LEN template entry (checked against the queries), or `tpl`
    (the engine's template kernel) with the arguments unchanged when the query count is in TPL_LENS."""

    def __init__(self, kernel, tpl=None):
        self.kernel, self.tpl = kernel, tpl

    def __call__(self, *, inputs, template, **kw):
        n = inputs[0].shape[2]
        if dict(template).get("Q_LEN") != n:
            raise ValueError(f"Q_LEN {dict(template).get('Q_LEN')} is not the queries' length {n}")
        if n in TPL_LENS and self.tpl is not None:
            STATS["tpl"] += 1
            return self.tpl(inputs=inputs, template=template, **kw)
        STATS["calls"] += 1
        return self.kernel(inputs=inputs, template=[e for e in template if e[0] != "Q_LEN"], **kw)


def _qsa_kernel(*args):
    return _Runtime(_qsa_kernel_b(*args, BRANCH), _orig["qsa"](*args) if "qsa" in _orig else None)


@lru_cache(maxsize=None)
def _qsa_kernel_b(dtype, d_size, selected_length, block_size, topk_blocks, q_heads, kv_heads, hpg, heads_inner, qtg,
                  branch):
    name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"fastq4_qsa_rq{'b' if branch else ''}_{name}_d{d_size}_s{selected_length}_b{block_size}_k{topk_blocks}"
             f"_qh{q_heads}_kh{kv_heads}_g{hpg}_hi{heads_inner}_qt{qtg}",
        input_names=["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_source(qsa._SOURCE, branch),
    )


_QSAPF = {}


def _qsapf_kernel(branch=None):
    branch = BRANCH if branch is None else branch
    return _Runtime(_qsapf_raw(branch), _orig.get("qsapf"))


def _qsapf_raw(branch):
    if branch not in _QSAPF:
        _QSAPF[branch] = mx.fast.metal_kernel(
            name=f"fastq4_qsapf_rq{'b' if branch else ''}",
            input_names=["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"],
            output_names=["out"],
            header="#include <metal_simdgroup>\nusing namespace metal;\n",
            source=_source(qsapf._SOURCE, branch),
        )
    return _QSAPF[branch]


def install(branch=None, tpl_lens=None):
    """branch: None keeps BRANCH, else sets it (for both kernels); tpl_lens: None keeps TPL_LENS, else sets it."""
    global BRANCH, TPL_LENS
    if branch is not None:
        BRANCH = int(branch)
    if tpl_lens is not None:
        TPL_LENS = frozenset(int(n) for n in tpl_lens)
    if not _orig:
        _orig["qsa"], _orig["qsapf"] = qsa._kernel, qsapf._KERNEL
    qsa._kernel = _qsa_kernel
    qsapf._KERNEL = _qsapf_kernel()


def uninstall():
    if _orig:
        qsa._kernel, qsapf._KERNEL = _orig.pop("qsa"), _orig.pop("qsapf")


def stats():
    return dict(STATS, installed=bool(_orig), branch=BRANCH, tpl_lens=sorted(TPL_LENS))
