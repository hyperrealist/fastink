"""Fused attention prep for Qwen4 decode (one token, batch 1), bit-exact against stock + kvplace.

Stock (mlx-vlm 0.8.3 Qwen3_5Attention._prepare_projected_qkv, MLX 0.32.5) runs, per attention layer and token:
q_norm (AsType, Square, Sum, compiled tail), k_norm (the same four), the mrope kernel twice inside a compiled
custom_function, and with fastq4/kvplace.py the K/V row write: 11 kernels in a dependent chain, about 10 barriers
(bench/2026-12-09-q4-stepprof follow-up 1). Here it is one kernel, one threadgroup per head:

  query heads h < HQ : RMS norm of q_proj_output[h, :D] -> mrope -> q_out[h]
  key heads          : RMS norm of k_proj_output[h]     -> mrope -> K buffer row `offset` (in place, as kvplace)
                       and v_proj_output[h]                      -> V buffer row `offset` (in place)

Same arithmetic, in the same order, as stock:
- the norm's sum of squares follows MLX's row reduction for a row of 256, which runs one simdgroup a row (lane l
  adds 4l..4l+3 then 128+4l..128+4l+3 in order from 0, then simd_sum; measured: 2048 of 2048 rows equal to mx.sum,
  64 threads 1364 of 2048); the tail follows the compiled
  `_qwen4_rms_norm` (x 1/256, + eps, precise::rsqrt, x rsqrt, x (1 + w), to bf16), as fastq4/hc.py's norm;
- the rotation is mlx-vlm's `_mrope_apply_kernel` source (angle = pos * inv_freq, metal::cos / sin, the two
  products and their difference / sum in one expression each), on the bf16 normed values.
check_attnpre.py tests this bit for bit (sums, outputs, cache rows) against stock with kvplace.

Cache handling is kvplace's (fastq4/kvplace.py: ownership, MARGIN / STEP copies, mx.depends after the write, the
rule that every reader of the buffer takes an input from this step's live data). The write's ordering input is the
fused kernel's own output q_out, which the attention consumes, as kvplace's queries' copy is.

Covered: Qwen4ExpAttention._prepare_projected_qkv with a QSAKVCache, batch 1, one token, an int offset > 0, a K/V
buffer kvplace could write, head_dim 256, bf16 everywhere, Qwen4ExpRMSNorm norms without groups, the fused mrope
apply, no position_embeddings. Anything else goes to the function installed before (kvprealloc / kvplace / stock).

usage: from fastq4 import attnpre; attnpre.install()   # after kvplace (enginex) and kvprealloc; STATS counts
"""
import mlx.core as mx
from mlx_vlm.models import rope_utils as RU
from mlx_vlm.models.qwen4_exp import language as LANG

from . import kvplace

STATS = {"fused": 0, "own": 0, "fallback": 0}
_prev = {}
_K = {}

HEADER = r"""
namespace apx {
struct Add { template <typename T> T operator()(T x, T y) thread { return x + y; } };
struct Multiply { template <typename T> T operator()(T x, T y) thread { return x * y; } };
struct Square { template <typename T> T operator()(T x) thread { return x * x; }; };
struct Rsqrt { template <typename T> T operator()(T x) thread { return metal::precise::rsqrt(x); }; };
struct SumOp { template <typename U> U operator()(U a, U b) thread { return a + b; } };
}  // namespace apx
"""

# grid (64, HQ + HK), threadgroup 64
_SRC = r"""
  const uint lid = thread_position_in_threadgroup.x;
  const uint r = threadgroup_position_in_grid.y;
  const bool isq = r < HQ;
  const uint hk = r - HQ;
  const int row = row_in[0];
  const size_t cap = kbuf_shape[2];
  threadgroup T xs[D];

  // ---- Qwen4ExpRMSNorm: AsType -> f32, Square, Sum, compiled tail. MLX reduces a row of 256 with one simdgroup
  // (32 threads): lane l adds elements 4l..4l+3 then 128+4l..128+4l+3, in order from 0, then one simd_sum.
  // Both simdgroups do that whole reduction (no barrier); thread lid then normalizes elements 4 lid..4 lid+3.
  const uint lane = lid % 32;
  const uint sg = lid / 32;
  float y2[2][4];
  for (int b = 0; b < 2; b++) {
    for (int i = 0; i < 4; i++) {
      uint e = b * 128 + lane * 4 + i;
      T xv = isq ? qp[r * (2 * D) + e] : kp[hk * D + e];
      y2[b][i] = static_cast<float>(xv);
    }
  }
  float row_total = 0;
  for (int b = 0; b < 2; b++) {
    for (int i = 0; i < 4; i++) {
      float sq = apx::Square()(y2[b][i]);
      row_total = apx::SumOp()(sq, row_total);
    }
  }
  float total = 0;
  total = apx::SumOp()(total, row_total);
  total = simd_sum(total);
  float y[4];
  for (int i = 0; i < 4; i++) {
    y[i] = y2[sg][i];
  }
#if DBG
  if (lid == 0) {
    dbg[r] = total;
  }
#endif
  auto c_inv = static_cast<float>(INV_N);
  auto c_eps = static_cast<float>(isq ? QEPS : KEPS);
  auto c_one = static_cast<float>(1.0);
  float mean = apx::Multiply()(total, c_inv);
  float a = apx::Add()(mean, c_eps);
  float rs = apx::Rsqrt()(a);
  for (int i = 0; i < 4; i++) {
    float wv = static_cast<float>(isq ? qw[lid * 4 + i] : kw[lid * 4 + i]);
    float onew = apx::Add()(c_one, wv);
    float yr = apx::Multiply()(y[i], rs);
    float o = apx::Multiply()(yr, onew);
    xs[lid * 4 + i] = static_cast<T>(o);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- mrope (mlx-vlm _mrope_apply_kernel, batch 1, one token)
  device T* dst = isq ? (q_out + r * D) : (const_cast<device T*>(kbuf) + ((size_t)hk * cap + row) * D);
  const int half_dim = RD / 2;
  const int slots = half_dim + D - RD;
  for (int slot = lid; slot < slots; slot += 64) {
    if (slot >= half_dim) {
      int pass_d = RD + slot - half_dim;
      dst[pass_d] = xs[pass_d];
      continue;
    }
    int freq_idx = slot;
#if EVEN_ODD
    int d = freq_idx * 2;
    int pair_d = d + 1;
#else
    int d = freq_idx;
    int pair_d = d + half_dim;
#endif
#if PND == 3
    int axis = int(position_selector[freq_idx]);
    float pos = static_cast<float>(position_ids[axis]);
#else
    float pos = static_cast<float>(position_ids[0]);
#endif
    float angle = pos * static_cast<float>(inv_freq[freq_idx]);
    float c = metal::cos(angle);
    float s = metal::sin(angle);
    float xv = static_cast<float>(xs[d]);
    float xp = static_cast<float>(xs[pair_d]);
    dst[d] = static_cast<T>(xv * c - xp * s);
    dst[pair_d] = static_cast<T>(xp * c + xv * s);
  }

  // ---- V row
  if (!isq) {
    device T* vb = const_cast<device T*>(vbuf) + ((size_t)hk * cap + row) * D;
    for (int i = 0; i < 4; i++) {
      vb[lid * 4 + i] = vp[hk * D + lid * 4 + i];
    }
  }
"""


def _kernel(qeps, keps, rd, even_odd, pnd, dbg):
    key = (qeps, keps, rd, even_odd, pnd, dbg)
    k = _K.get(key)
    if k is None:
        src = (f"#define INV_N {1.0 / 256!r}\n#define QEPS {float(qeps)!r}\n#define KEPS {float(keps)!r}\n"
               f"#define RD {rd}\n#define EVEN_ODD {1 if even_odd else 0}\n#define PND {pnd}\n"
               f"#define DBG {1 if dbg else 0}\n" + _SRC)
        k = mx.fast.metal_kernel(
            name=f"fastq4_attnpre_{rd}_{int(even_odd)}_{pnd}{'_dbg' if dbg else ''}",
            input_names=["qp", "kp", "vp", "qw", "kw", "position_ids", "inv_freq", "position_selector",
                         "kbuf", "vbuf", "row_in"],
            output_names=["q_out", "dbg"] if dbg else ["q_out"],
            header=HEADER, source=src, ensure_row_contiguous=True)
        _K[key] = k
    return k


def fused(qp, kp, vp, qw, kw, position_ids, inv_freq, position_selector, kbuf, vbuf, row, hq, hk,
          qeps, keps, rd, even_odd, dbg=False):
    """q_out (1, hq, 1, 256): normed + roped queries. Writes the normed + roped keys and the values into row `row` of
    kbuf / vbuf (1, hk, cap, 256), in place. qp (1, 1, hq * 512) = q_proj output (queries | gate per head), kp / vp
    (1, 1, hk * 256). With dbg, also the f32 sums of squares per head (hq + hk)."""
    D = 256
    outs = _kernel(qeps, keps, rd, even_odd, position_ids.ndim, dbg)(
        inputs=[qp, kp, vp, qw, kw, position_ids, inv_freq, position_selector, kbuf, vbuf,
                mx.array([row], dtype=mx.int32)],
        template=[("T", qp.dtype), ("HQ", hq), ("D", D)],
        grid=(64, hq + hk, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, hq, 1, D)] + ([(hq + hk,)] if dbg else []),
        output_dtypes=[qp.dtype] + ([mx.float32] if dbg else []))
    return outs if dbg else outs[0]


def _norm_ok(n):
    return type(n) is LANG.Qwen4ExpRMSNorm and n.group_size is None and n.weight.shape == (256,)


def _eligible(self, q, keys, values, cache, position_ids, position_embeddings):
    if (type(cache) is not LANG.QSAKVCache or position_embeddings is not None or q.ndim != 3
            or q.shape[:2] != (1, 1) or q.dtype != mx.bfloat16):
        return False
    hq, hk, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
    re = self.rotary_emb
    off, k, v = cache.offset, cache.keys, cache.values
    return (D == 256 and q.shape[2] == hq * 2 * D and keys.shape == (1, 1, hk * D) and values.shape == keys.shape
            and keys.dtype == q.dtype and values.dtype == q.dtype
            and _norm_ok(self.q_norm) and _norm_ok(self.k_norm)
            and getattr(re, "fused_apply", False) and re.pairing in (RU._HALF_SPLIT, RU._EVEN_ODD)
            and re.dim % 2 == 0 and 0 < re.dim <= D and re.inv_freq.shape == (re.dim // 2,)
            and re.position_selector is not None
            and (position_ids is None or position_ids.shape in ((3, 1, 1), (1, 1)))
            and isinstance(off, int) and off > 0 and k is not None and v is not None
            and k.ndim == 4 and k.shape[0] == 1 and k.shape[1] == hk and k.shape[3] == D
            and v.shape[:3] == k.shape[:3] and v.shape[3] == D
            and k.dtype == q.dtype and v.dtype == q.dtype and off <= k.shape[2])


def _prepare_projected_qkv(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask):
    if not _eligible(self, q_proj_output, keys, values, cache, position_ids, position_embeddings):
        STATS["fallback"] += 1
        return _prev["prep"](self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)
    cache.__dict__.pop("_fq_views", None)          # as kvprealloc's wrapper does for every call
    B, L = 1, 1
    hq, hk = self.num_attention_heads, self.num_key_value_heads
    # stock: gate view, positions and kv_seq_len (for the mask), read before the cache update
    _, gate = mx.split(q_proj_output.reshape(B, L, hq, -1), 2, axis=-1)
    gate = gate.reshape(B, L, -1)
    prev = cache.offset
    kv_seq_len = 1 + prev + 1
    if position_ids is None:
        position_ids = mx.tile(mx.expand_dims(mx.arange(prev, prev + L), axis=0), (3, 1, 1))
    if mask is not None and isinstance(mask, mx.array):
        if hasattr(cache, "_idx") and hasattr(cache, "left_padding"):
            kv_seq_len = int(cache._idx) + L
        mask = mask[..., : int(kv_seq_len)]
    # kvplace's update_and_fetch (deferred path): own the buffer, then write row `prev` in place
    own = cache.__dict__.get("_fq_own")
    if not (own is not None and own[0] is cache.keys and own[1] is cache.values and own[2] == prev
            and prev + 1 <= cache.keys.shape[2]):
        cap = (prev + 1 + kvplace.MARGIN + kvplace.STEP - 1) // kvplace.STEP * kvplace.STEP
        cache.keys = kvplace.copy_rows(cache.keys, prev, cap, keys)
        cache.values = kvplace.copy_rows(cache.values, prev, cap, values)
        STATS["own"] += 1
    cache.offset = prev + 1
    kb, vb = cache.keys, cache.values
    ks, vs = kb[..., : prev + 1, :], vb[..., : prev + 1, :]
    re = self.rotary_emb
    qo = fused(q_proj_output, keys, values, self.q_norm.weight, self.k_norm.weight, position_ids, re.inv_freq,
               re.position_selector, kb, vb, prev, hq, hk, self.q_norm.eps, self.k_norm.eps, re.dim,
               re.pairing == RU._EVEN_ODD)
    kd, vd = mx.depends([kb, vb], [qo])
    cache.keys, cache.values = kd, vd
    cache._fq_own = (kd, vd, prev + 1)
    STATS["fused"] += 1
    return qo, ks, vs, gate, mask


def install():
    """After kvplace (enginex.install) and kvprealloc: wraps the prep installed last."""
    if _prev:
        return
    _prev["prep"] = LANG.Qwen4ExpAttention._prepare_projected_qkv
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _prepare_projected_qkv


def uninstall():
    if not _prev:
        return
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _prev.pop("prep")
