"""Install the fused hyper-connection kernels (fastq4/hc.py) into mlx-vlm's Qwen4 at run time (no file changed).

For batch 1 and at most MAX_T tokens (decode, and verify blocks), each decoder layer runs its two
hyper-connections with three kernels each instead of stock's ~13 ops, and the injection that ends one block is
folded into the next hyper-connection's norm kernel:

- inside a layer: the attention's injection (hyper + branch * w) is done by the MLP hyper-connection's norm kernel;
- across layers: the layer returns the stock injection as a lazy array and remembers (that array, hyper, branch,
  w). If the next layer (or the final mixer) receives that same array object, it injects in its norm kernel and the
  lazy array is never evaluated. Anything else that uses the array (PLE at layer 1, a hidden-state capture, MTP)
  evaluates the stock expression, so values are stock either way.

Every kernel keeps stock's one-token rounding (check_hc.py: bit-equal on random weights at T = 1..4), and stock's
own HC is row-invariant at these shapes (the projections never take MLX's qmv_mma path), so the fused path must give
the same bits as stock at any T <= MAX_T. check_fused.py tests that on the real model.

With `set_prefill(True)` (off by default), batch-1 chunks of hcpf.MIN_T..hcpf.MAX_T tokens take the same route with
fastq4/hcpf.py's prefill hyper-connection (stock's down and inject projections, a fused up projection + stream mix,
the same norm kernel with the same fold); bench/2026-12-07-q4-hcpf/check_module.py checks it against stock at
T = 64..2,048 on random weights.

Other shapes (T between MAX_T and hcpf.MIN_T, longer chunks, batch > 1) call the layer __call__ that was installed
before (stock, or generate.prefill_layer_eval's), so install this after prefill_layer_eval if both are used.
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer, Qwen4ExpGatedResidual

from . import hc, hcpf

MAX_T = 4

_state = {"on": False, "pf": False, "pf_calls": 0, "prev_layer": None, "prev_gr": None}
_pending = [None]   # (lazy stock output, hyper (T, 8192), branch (T, 2048), w (T, 4))
_wcache = {}


def _w(gr):
    c = _wcache.get(id(gr))
    if c is None or c[0] is not gr:
        c = (gr, hc.weights(gr))
        _wcache[id(gr)] = c
    return c[1]


def _gr(gr, hyper, branch=None, w=None):
    """hc.gated_residual with cached weights (same kernels and launch settings)."""
    nw, eps, d, u, i = _w(gr)
    if branch is not None:
        hyper, normed = hc.norm(hyper, nw, eps, branch, w)
    else:
        normed = hc.norm(hyper, nw, eps)
    if i is not None:
        mix, injw = hc.down2(normed, *d, *i)
    else:
        mix, injw = hc.down2(normed, *d), None
    mixed = hc.decode_up(mix, normed, *u)   # up6 (hc.DEC v3) or up2 nsg 8 (v2); down2's launch follows DEC too
    return mixed, hyper, injw


def _grpf(gr, hyper, branch=None, w=None):
    """hcpf.gated_residual (prefill chunks) with cached weights."""
    if not hcpf.supported(gr):
        raise RuntimeError("fastq4.fused: prefill hyper-connection needs 8-bit affine up weights in groups of 64")
    _state["pf_calls"] += 1
    return hcpf.gated_residual(gr, _w(gr), hyper, branch, w)


def _route(x):
    """_gr for small steps, _grpf for prefill chunks (when set_prefill(True)), else None (stock)."""
    if not (_state["on"] and x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == hc.HH and x.dtype == mx.bfloat16):
        return None
    T = x.shape[1]
    if T <= MAX_T:
        return _gr
    if _state["pf"] and hcpf.MIN_T <= T <= hcpf.MAX_T:
        return _grpf
    return None


def _take(hidden_states):
    """(hyper, branch, w) if hidden_states is the pending lazy injection, else (rows, None, None)."""
    p = _pending[0]
    _pending[0] = None
    T = hidden_states.shape[1]
    if p is not None and p[0] is hidden_states:
        return p[1], p[2], p[3]
    return hidden_states.reshape(T, hc.HH), None, None


def _defer(hyper, branch, w, T):
    """The stock injection as a lazy array (never evaluated if the next HC takes it), remembered for the next HC."""
    out = hyper.reshape(1, T, hc.HH) + (branch[..., None, :] * w[..., None]).reshape(1, T, hc.HH)
    _pending[0] = (out, hyper, branch, w)
    return out


def _layer(self, hidden_states, input_ids, mask, cache, position_ids):
    run = _route(hidden_states)
    if run is None:
        _pending[0] = None
        return _state["prev_layer"](self, hidden_states, input_ids, mask, cache, position_ids)
    T = hidden_states.shape[1]
    if "ple" in self:
        _pending[0] = None
        hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache, mask)
    hyper, b, w = _take(hidden_states)
    mixed, hyper, w = run(self.attn_hyper_connection, hyper, b, w)
    mixed = mixed.reshape(1, T, hc.H)
    if self.is_linear:
        branch = self.linear_attn(mixed, mask=mask, cache=cache)
    else:
        branch = self.self_attn(mixed, mask=mask, cache=cache, position_ids=position_ids)
    if branch.dtype != mx.bfloat16:
        raise RuntimeError(f"fastq4.fused: attention branch is {branch.dtype}, kernels assume bfloat16")
    mixed, hyper, w = run(self.mlp_hyper_connection, hyper, branch.reshape(T, hc.H), w)
    branch = self.mlp(mixed.reshape(1, T, hc.H))
    if branch.dtype != mx.bfloat16:
        raise RuntimeError(f"fastq4.fused: MLP branch is {branch.dtype}, kernels assume bfloat16")
    return _defer(hyper, branch.reshape(T, hc.H), w, T)


def _mixer(self, hyper_input):
    """Qwen4ExpGatedResidual.__call__: fused for the final mixer (and any other caller) at small shapes."""
    run = _route(hyper_input)
    if run is None:
        return _state["prev_gr"](self, hyper_input)
    T = hyper_input.shape[1]
    p = _pending[0]
    if p is not None and p[0] is hyper_input:
        hyper, b, w = p[1], p[2], p[3]   # not cleared: a capture may call the mixer before the next layer
    else:
        hyper, b, w = hyper_input.reshape(T, hc.HH), None, None
    mixed, hyper, injw = run(self, hyper, b, w)
    mixed = mixed.reshape(1, T, hc.H)
    if injw is None:
        return mixed
    return mixed, hyper.reshape(1, T, hc.HH), injw.reshape(1, T, hc.HC)


def install():
    """Patch the decoder layer and the gated residual (idempotent); fused path on."""
    if _state["prev_layer"] is None:
        _state["prev_layer"] = Qwen4ExpDecoderLayer.__call__
        _state["prev_gr"] = Qwen4ExpGatedResidual.__call__
        Qwen4ExpDecoderLayer.__call__ = _layer
        Qwen4ExpGatedResidual.__call__ = _mixer
    _state["on"] = True


def set_enabled(on):
    _state["on"] = bool(on)
    _pending[0] = None


def set_prefill(on):
    """Route prefill chunks (hcpf.MIN_T..hcpf.MAX_T tokens, batch 1) through fastq4/hcpf.py too."""
    _state["pf"] = bool(on)
    _pending[0] = None


def uninstall():
    if _state["prev_layer"] is not None:
        Qwen4ExpDecoderLayer.__call__ = _state["prev_layer"]
        Qwen4ExpGatedResidual.__call__ = _state["prev_gr"]
        _state["prev_layer"] = _state["prev_gr"] = None
    set_enabled(False)
