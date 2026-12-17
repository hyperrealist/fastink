"""GDN prefill recurrence: mlx-vlm 0.8.3's packed gated-delta kernel with the next step's inputs loaded early.

Stock's packed kernel (mlx_vlm/models/qwen3_5/gated_delta.py, _make_gated_delta_packed_kernel) runs T sequential
steps per (head, eight value rows); every step loads q, k (32 values per lane), v, g and beta and then does a
dependent chain of multiply-adds and two shuffle reductions. On the M1 Max the grid is 512 SIMD groups (16 per core),
which may be too few to hide the loads' latency (bench/2026-12-07-q4-pfprof: 9.3 ms for 2,048 steps per layer).

This kernel keeps the arithmetic of every state value and every reduction exactly as stock's and changes only:
- PF = 1: step t + 1's inputs are loaded into registers while step t computes (the last step reloads itself);
- LPR (lanes per value row) = 4 as stock, or 8: each lane owns 16 state values (four 4-element chains) instead of
  32, and the two in-lane tree levels plus three row shuffles (xor 1, 2, 4) form the same ascending butterfly over
  the 32 original lanes as stock's three in-lane levels plus two shuffles; floating-point addition is commutative,
  so each level's sums are the same bits. Twice the SIMD groups.
- TGY: SIMD groups per threadgroup (stock 2).
check: bench/2026-12-07-q4-gdnpf/gdnpf_micro.py (bitwise against stock on one real layer's inputs).
"""
import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta as G

_SOURCE = r"""
    constexpr int lanes_per_row = LPR;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;

    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);

    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto row_group = thread_position_in_grid.y;
    auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

    auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
    y += (b_idx * T * Hv + hv_idx) * Dv;
    auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(i_state[i]);
    }
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    // current step's inputs
    InT kc[values_per_lane];
    InT qc[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) { kc[i] = k_[i]; qc[i] = q_[i]; }
    float gc = static_cast<float>(g_[hv_idx]);
    float bc = static_cast<float>(beta_[hv_idx]);
    float vc = static_cast<float>(v_[dv_idx]);

    for (int t = 0; t < T; ++t) {
      if (!PF) {   // stock's order: this step's inputs, loaded at the top of the step
        for (int i = 0; i < values_per_lane; ++i) { kc[i] = k_[i]; qc[i] = q_[i]; }
        gc = static_cast<float>(g_[hv_idx]);
        bc = static_cast<float>(beta_[hv_idx]);
        vc = static_cast<float>(v_[dv_idx]);
      }
      InT kn[values_per_lane];
      InT qn[values_per_lane];
      float gn = 0.0f, bn = 0.0f, vn = 0.0f;
      if (PF) {
        int s = (t + 1 < T) ? 1 : 0;   // the last step reloads its own inputs
        auto kp = k_ + s * Hk * Dk;
        auto qp = q_ + s * Hk * Dk;
        for (int i = 0; i < values_per_lane; ++i) { kn[i] = kp[i]; qn[i] = qp[i]; }
        gn = static_cast<float>(g_[s * Hv + hv_idx]);
        bn = static_cast<float>(beta_[s * Hv + hv_idx]);
        vn = static_cast<float>(v_[s * Hv * Dv + dv_idx]);
      }

      float gt = gc;
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(kc[e]);
        }
        part[pb] = acc;
      }
      float kv_mem;
      if (LPR == 4) {
        kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                 ((part[4 % partials_per_lane] + part[5 % partials_per_lane]) +
                  (part[6 % partials_per_lane] + part[7 % partials_per_lane]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
      } else {
        kv_mem = (part[0] + part[1]) + (part[2] + part[3]);
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
        kv_mem += simd_shuffle_xor(kv_mem, 4);
      }

      auto delta = (vc - kv_mem) * bc;

      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(kc[e]) * delta;
          acc += state[e] * static_cast<float>(qc[e]);
        }
        part[pb] = acc;
      }
      float out;
      if (LPR == 4) {
        out = ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4 % partials_per_lane] + part[5 % partials_per_lane]) +
               (part[6 % partials_per_lane] + part[7 % partials_per_lane]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
      } else {
        out = (part[0] + part[1]) + (part[2] + part[3]);
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        out += simd_shuffle_xor(out, 4);
      }
      if (lane_in_row == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }

      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
      if (PF) {
        for (int i = 0; i < values_per_lane; ++i) { kc[i] = kn[i]; qc[i] = qn[i]; }
        gc = gn; bc = bn; vc = vn;
      }
    }

    for (int i = 0; i < values_per_lane; ++i) {
      o_state[i] = static_cast<StT>(state[i]);
    }
"""

_KERNEL = mx.fast.metal_kernel(
    name="fastq4_gdnpf",
    input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
    output_names=["y", "state_out"],
    source=_SOURCE,
)

LPR, PF, TGY = 4, 1, 2
STATS = {"calls": 0, "fallbacks": 0, "reasons": {}}
_orig = None


def kernel(q, k, v, g, beta, state, lpr=None, pf=None, tgy=None):
    lpr = LPR if lpr is None else lpr
    pf = PF if pf is None else pf
    tgy = TGY if tgy is None else tgy
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    return _KERNEL(
        inputs=[q, k, v, g, beta, state, T],
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv),
                  ("LPR", lpr), ("PF", pf)],
        grid=(32, Dv // (32 // lpr), B * Hv),
        threadgroup=(32, tgy, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


def _why_not(q, k, v, g, beta, state, mask):
    """None when stock would take its packed kernel (the same conditions), else the reason."""
    if G._gated_delta_kernel_packed is None:
        return "no packed kernel"
    if k.shape[1] <= 1:
        return "T<=1"
    if mask is not None:
        return "mask"
    if g.ndim != 3:
        return "g.ndim"
    if k.shape[3] != 128 or v.shape[3] % 8:
        return "dims"
    if g.dtype != mx.float32 or state.dtype != mx.float32:
        return "dtype"
    return None


def _dispatch(q, k, v, g, beta, state, mask=None):
    why = _why_not(q, k, v, g, beta, state, mask)
    if why is not None:
        STATS["fallbacks"] += 1
        STATS["reasons"][why] = STATS["reasons"].get(why, 0) + 1
        return _orig(q, k, v, g, beta, state, mask)
    STATS["calls"] += 1
    return kernel(q, k, v, g, beta, state)


def install(lpr=None, pf=None, tgy=None):
    global _orig, LPR, PF, TGY
    LPR = LPR if lpr is None else lpr
    PF = PF if pf is None else pf
    TGY = TGY if tgy is None else tgy
    if _orig is None:
        _orig = G.gated_delta_kernel
    G.gated_delta_kernel = _dispatch


def uninstall():
    global _orig
    if _orig is not None:
        G.gated_delta_kernel = _orig
        _orig = None


def stats():
    return {"calls": STATS["calls"], "fallbacks": STATS["fallbacks"], "reasons": dict(STATS["reasons"])}
