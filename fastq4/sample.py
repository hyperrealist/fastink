"""Position-keyed sampling for the Qwen4 server (release Phase 2).

The token at cache offset `pos` is argmax(logprobs / T + g) over the candidates (top-k, then top-p), where g is
Gumbel noise drawn over the whole vocabulary from a key made of (seed, pos). So the same logprobs, seed and position
always give the same token, whichever path fed the cache (fresh, live, restore), and the noise of a token id at a
position does not depend on which other ids are candidates: an exact sampled MTP path can draw the same noise for the
draft and the verify (coupled sampling, a later step).

Temperature <= 0 is greedy (None: the session's argmax).
"""
import random

import mlx.core as mx

_M = (1 << 61) - 1


def make_sample(temperature=1.0, top_p=1.0, top_k=0, seed=None):
    T = float(temperature)
    if T <= 0:
        return None, None
    seed = int(seed) if seed is not None else random.getrandbits(48)
    top_p, top_k = float(top_p), int(top_k)

    def sample(lp, pos):
        x = lp.astype(mx.float32).reshape(-1)
        V = x.shape[0]
        g = mx.random.gumbel((V,), key=mx.random.key((seed * 1_000_003 + int(pos)) % _M))
        if 0 < top_k < V:
            idx = mx.argpartition(-x, kth=top_k - 1)[:top_k]
            v = x[idx]
        else:
            idx, v = None, x
        if top_p < 1.0:
            order = mx.argsort(-v)
            vs = v[order]
            p = mx.softmax(vs / T)
            c = mx.cumsum(p)
            vs = mx.where((c - p) < top_p, vs, -mx.inf)
            gi = order if idx is None else idx[order]
            j = mx.argmax(vs / T + g[gi])
            y = gi[j]
        else:
            y = mx.argmax(v / T + (g if idx is None else g[idx]))
            if idx is not None:
                y = idx[y]
        return y.reshape(1)

    return sample, seed
