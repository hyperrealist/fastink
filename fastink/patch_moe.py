"""Monkeypatch mlx_vlm Inkling2 SparseMoE with fused kernels for single-token decode."""
import mlx.core as mx
from mlx_vlm.models.inkling2 import language as L
from . import moe_kernels as mk

_orig = L.SparseMoE.__call__

def _call(self, x, speculative_verify=False):
    sm = self.switch_mlp
    if x.shape[0] * x.shape[1] != 1 or sm.down_proj.mode != "nvfp4":
        return _orig(self, x, speculative_verify)
    inds, w = L._route(x, self.gate_weight, self.e_score_correction_bias, self.top_k, self.route_scale)
    xf = x.reshape(-1).astype(mx.float32)
    inds = inds.reshape(-1).astype(mx.int32)
    g, u, d = sm.gate_proj, sm.up_proj, sm.down_proj
    h = mk.gate_up2(xf, inds, g.weight, g.scales, g.weight_scale_2, u.weight, u.scales, u.weight_scale_2)
    o = mk.down2(h, inds, w.reshape(-1), d.weight, d.scales, d.weight_scale_2)
    return o.astype(x.dtype).reshape(x.shape)

def apply():
    L.SparseMoE.__call__ = _call
