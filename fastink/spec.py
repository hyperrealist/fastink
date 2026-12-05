"""Speculative decoding: DFlash2 drafts (draft.py) verified by Engine.verify, device-resident.

A round drafts K tokens after the anchor b at position P, verifies [b, d1..dK] in one pass and keeps
the longest prefix of drafts that match the target's tokens g, plus one: the emitted tokens are
g[0..n] (d[j] == g[j] for j < n). g[j] is the target's greedy token, or a sample from its distribution
at row j: the draft is a single token (not a distribution), so accepting it when the target's own sample
equals it is exact rejection sampling (accept with probability p(d); on rejection the sample is drawn
from p without d). Everything a round needs from the previous one (anchor g[n],
P, the engine's [pos, nb] and the drafter's context rows) stays on the GPU, so the CPU builds round
r + 1 while round r runs and reads round r's tokens afterwards. The CPU knows each round's position
one round late; the engine gets an upper bound (Engine.verify(ctl=...)).

K adapts to recent acceptance: a verify pass costs ~3.5-4 ms per extra row on M1 Max (the experts read
the union of the rows' choices), so long blocks only pay off while drafts keep landing. Over the last
WINDOW rounds, each K in [KMIN, kmax] gets its tokens per round (a full accept at K_i counts as
accepting K > K_i too) divided by its relative cost; the best wins. The CPU sees a round's result one
round late, so the choice lags by a round.

Dynamic K (default): every round is built at K = kmax and the GPU picks how many drafts the verify
pass checks from the drafter's per-position confidence: acceptance estimated from it (ACC_*: calibrated
on Claude Code-like prompts), expected tokens E(k) = 1 + sum_j<=k prod_i<=j acc_i, and k maximizing
E(k) - lam * cost(k) (lam: the loop's recent tokens per plain-step cost). Rows past k + 1 are masked
(Engine.verify, ctl teff): they cost ~MASKED_ROW of a step each instead of a full row. The windowed
K above only feeds the shadow drafts' value (re-entry); leaving looks at the stint's last LEAVE_W rounds.

When no K pays for itself (prose, sampling at temperature 1) the loop drops to plain steps, which still
feed the drafter's context, and every PROBE_EVERY steps runs the drafter alone ("shadow draft", ~half a
step) to see how many of its tokens the plain steps then produce; it speculates again once recent
observations say a round would beat plain steps.
"""
import time
from collections import deque

import mlx.core as mx
from . import kern_t as KT

# Round cost / plain step cost, by K (pipelined round wall time over a ~14 ms plain step, 0.7k context,
# M1 Max, GPU kept powered as in the server; HARDWARE.md "Speculative decoding"). The dynamic K choice
# depends only on the ratios; the scale sets what the fallback's LEAVE_V, EXIT_V and ENTER_V mean.
COST = {1: 1.71, 2: 2.01, 3: 2.28, 4: 2.51, 5: 2.75, 6: 2.99, 7: 3.20}
WINDOW = 6          # observations (rounds and shadow drafts) behind the windowed K choice
KMIN = 2
# Dynamic K: plain steps once the stint's last LEAVE_W rounds made < LEAVE_V tokens per modelled cost.
# A long window and a margin below break-even: acceptance is bursty, re-entry needs two good shadow
# drafts, and the modelled cost runs a few % above the measured one (HARDWARE.md "Fallback to plain
# steps", 2026-12-04: 6 rounds at 0.95 cost 9-11% on code and tool calls).
LEAVE_W, LEAVE_V = 24, 0.85
EXIT_V, MIN_OBS = 0.95, 4   # windowed K: plain steps when the best K makes < EXIT_V tokens per plain-step cost
ENTER_W, ENTER_V = 2, 1.10  # speculate again when the last ENTER_W observations value it above ENTER_V
PROBE_EVERY = 12            # plain steps between shadow drafts

# Dynamic K. Drafter confidence u = -ln(1 - q) (draft.top16_walk) -> P(target accepts the draft | the
# drafts before it were accepted): bins at ACC_EDGES, means over 6 Claude Code-like prompts x 400 rounds
# (sampling at temperature 1: E p(d); greedy: P(d == argmax)). Model- and drafter-specific, not hardware.
ACC_EDGES = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0, 16.6)
ACC_T1 = (0.151, 0.236, 0.248, 0.283, 0.341, 0.43, 0.499, 0.581, 0.701, 0.784, 0.841, 0.921, 0.937, 0.981)
ACC_GREEDY = (0.184, 0.272, 0.297, 0.334, 0.402, 0.497, 0.569, 0.656, 0.772, 0.842, 0.885, 0.948, 0.959, 0.989)
COST0 = 1.50        # a round verifying no drafts (anchor row only) / plain step
MASKED_ROW = 0.03   # a masked verify row / plain step (M1 Max, 2.5k-60k context; HARDWARE.md)
LAM0, LAM_ROUNDS = 1.2, 48
GREEDY_TABLE_BELOW = 0.5   # sampling temperatures up to this use ACC_GREEDY (the nearer table; unmeasured between)

TEFF_SRC = r"""
    // conf [KB]; tab: NE edges, NE + 1 acceptances, KB + 1 lam-scaled costs; ctl [pos, nb] -> [pos, nb, teff]
    float E = 1.f, c = 1.f, best = 1.f - tab[2 * NE + 1];
    int bk = 0;
    for (int k = 1; k <= KB; ++k) {
        const float u = conf[k - 1];
        int b = 0;
        for (int i = 0; i < NE; ++i) b += u >= tab[i] ? 1 : 0;
        c *= tab[NE + b];
        E += c;
        const float v = E - tab[2 * NE + 1 + k];
        if (v > best) { best = v; bk = k; }
    }
    out[0] = ctl[0]; out[1] = ctl[1]; out[2] = bk + 1;
"""


class SpecLoop:
    def __init__(self, eng, drafter, kmax=7, adaptive=True, sample=None, fallback=True, dynamic=True, greedy=None):
        """sample: logits [T, vocab] -> int32 [T], one token per row (default greedy); with an attribute
        wants_pos it is called as sample(logits, pos), pos the position of row 0's token (int or device
        int32; tools/spec_bench.py's position-keyed sampler). dynamic: per-round K
        from the drafter's confidence (needs adaptive); greedy: which acceptance table (default: sample is None)."""
        self.eng, self.dr, self.kmax, self.adaptive, self.fallback = eng, drafter, kmax, adaptive, fallback
        self.dynamic = dynamic and adaptive
        acc = ACC_GREEDY if (sample is None if greedy is None else greedy) else ACC_T1
        self.acc = list(ACC_EDGES) + list(acc)
        self.lam_hist = deque(maxlen=LAM_ROUNDS)   # (tokens, modelled cost) per dynamic round
        self.dyn = []                              # (tokens, modelled cost) per dynamic round read
        self.sample = sample or (lambda lg: mx.argmax(lg, axis=-1).astype(mx.int32))
        self.t_build = self.t_wait = 0.0
        # wall time between consecutive reads, a round's (or plain step's) GPU time when the GPU is the
        # bottleneck: k -> [seconds, rounds] by drafts verified; plain steps without a shadow draft
        self.rt, self.pt = {}, [0.0, 0]
        self.rlog = []                     # (anchor position, tokens, k) per round read (lookup_shadow)
        self.hist = []                     # (K, accepted) per observation: rounds read, shadow drafts
        self.rounds = self.round_tokens = self.round_k = self.plain_steps = self.probes = self.exits = 0
        self.ctl = None                    # device [pos, nb] while rounds may be in flight
        self.taps, self.tap_pos = [], 0    # plain steps' drafter features not yet in its context

    # ---- policy
    def _value(self, h):
        """Best (tokens per plain-step cost, K) over observations h."""
        best, bk = -1.0, self.kmax
        for K in range(min(KMIN, self.kmax), self.kmax + 1):
            tot = sum(min(n, K) if n < Ki else K for Ki, n in h)
            v = (1 + tot / len(h)) / COST[K]
            if v > best:
                best, bk = v, K
        return best, bk

    def _choose(self):
        if not self.adaptive or not self.hist:
            return self.kmax
        return self._value(self.hist[-WINDOW:])[1]

    def _leave(self):
        if self.dynamic:
            h = self.dyn[-LEAVE_W:]
            return self.fallback and len(h) >= LEAVE_W and sum(t for t, _ in h) / sum(c for _, c in h) < LEAVE_V
        h = self.hist[-WINDOW:]
        return self.fallback and len(h) >= MIN_OBS and self._value(h)[0] < EXIT_V

    def _enter(self):
        return self._value(self.hist[-ENTER_W:])[0] > ENTER_V

    # ---- generation
    def run(self, first, P):
        """first: the token at position P = eng.pos, already emitted (its features are not in the
        drafter's context). Yields lists of new tokens. Work past the last one consumed may still run
        on the GPU; call close() after the last one to settle the engine and the drafter."""
        anchor, lead = mx.array([first], mx.int32), None
        while True:
            anchor, P = yield from self._spec(anchor, P, lead)
            anchor, P, lead = yield from self._plain(anchor, P)

    def _spec(self, anchor, P, lead):
        """Rounds from the anchor at P (lead: the anchor, if it is not emitted yet). Returns the next
        anchor and its position once speculation stops paying, with nothing left in flight."""
        eng, dr = self.eng, self.dr
        Pd = mx.array(P, mx.int32)
        self.ctl = ctl = mx.array([P, eng.nb], mx.int32)
        known = P                                      # position of the oldest unread round
        pend = deque()
        self.dyn = []
        stint = 0
        tr = None                                      # time of the previous read in this stint
        while True:
            K = self.kmax if self.dynamic else self._choose()
            t0 = time.perf_counter()
            eng.pos = known + sum(r[2] + 1 for r in pend)
            g, n, anchor, Pd, ctl, teff = self._round(anchor, Pd, ctl, K)
            self.ctl = ctl
            mx.async_eval(g, n, anchor, Pd, ctl, teff, dr.kr, dr.vr, dr.rpos)
            pend.append((g, n, K, teff))
            t1 = time.perf_counter()
            self.t_build += t1 - t0
            if len(pend) > 1:
                toks = self._read(pend.popleft(), known)
                now = time.perf_counter()
                self.t_wait += now - t1
                if tr is not None:
                    a = self.rt.setdefault(self.rlog[-1][2], [0.0, 0])
                    a[0] += now - tr
                    a[1] += 1
                tr = now
                known += len(toks)
                if lead is not None:
                    toks, lead = [lead.item()] + toks, None
                stint += 1
                yield toks
                if stint >= 2 and self._leave():
                    self.exits += 1
                    yield self._read(pend.popleft(), known)
                    self.close()
                    return anchor, eng.pos

    def _read(self, rnd, pos):
        g, n, K, teff = rnd
        n = n.item()
        self.rounds += 1
        self.round_tokens += n + 1
        if teff is None:
            k = K
            self.hist.append((K, n))
            self.round_k += K
        else:
            k = teff.item() - 1
            self.hist.append((k, n))
            self.round_k += k
            c = self._cost(k, K)
            self.lam_hist.append((n + 1, c))
            self.dyn.append((n + 1, c))
        self.rlog.append((pos, n + 1, k))
        return g.tolist()[:n + 1]

    def _cost(self, k, K):
        """Modelled cost (plain steps) of a round built at K that verifies k drafts."""
        return (COST[k] if k else COST0) + (K - k) * MASKED_ROW

    def _table(self, K):
        """TEFF_SRC's tab for a round built at K: edges, acceptances, lam * cost(k) for k = 0..K."""
        h = self.lam_hist
        lam = sum(t for t, _ in h) / sum(c for _, c in h) if len(h) >= 8 else LAM0
        return mx.array(self.acc + [lam * self._cost(k, K) for k in range(K + 1)], mx.float32)

    def _round(self, anchor, P, ctl, K):
        teff = None
        if self.dynamic:
            d, conf = self.dr.draft(anchor, P, K, conf=True)
            k = KT.tkernel("ink_teff", ["conf", "tab", "ctl"], ["out"], TEFF_SRC)
            ctl = k(inputs=[conf, self._table(K), ctl], template=[("KB", K), ("NE", len(ACC_EDGES))],
                    grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(3,)], output_dtypes=[mx.int32])[0]
            teff = ctl[2]
        else:
            d = self.dr.draft(anchor, P, K)
        lg, taps = self.eng.verify(mx.concatenate([anchor, d]), taps=True, ctl=ctl)
        g = self._sample(lg, P + 1, teff)
        n = mx.cumprod((d == g[:K]).astype(mx.int32)).sum()
        if teff is not None:
            n = mx.minimum(n, teff - 1)              # rows from teff on are masked: their logits mean nothing
        m = n + 1
        self.dr.add_context(taps, P)                 # all K + 1 rows: see Drafter.add_context
        return g, n, mx.take(g, n.reshape(1)), P + m, mx.stack([ctl[0] + m, m]), teff

    def _plain(self, anchor, P):
        """Plain steps from the (emitted) anchor at P = eng.pos, pipelined one token ahead, with a
        shadow draft every PROBE_EVERY steps. Returns (anchor, position, anchor) for _spec once the
        drafts look good again: the anchor is the newest sampled token, not emitted yet."""
        eng, dr, K = self.eng, self.dr, self.kmax
        self.taps, self.tap_pos = [], P
        x = anchor
        q = deque()                       # sampled tokens not read yet
        probes = []                       # [drafts, index of the first token they predict, list]
        nq = nread = since = 0
        tr, skip = None, set()            # previous read's time; reads whose step waited on a shadow draft
        while True:
            if since >= PROBE_EVERY:      # x sits at eng.pos; the context must hold everything before
                self._flush()
                d = dr.draft(x, eng.pos, K)
                mx.async_eval(d, dr.kr, dr.vr, dr.rpos)
                probes.append([d, nq, None])
                skip.add(nq)
                since = 0
            lg, tp = eng.step(x, taps=True)
            self.taps.append(tp)
            x = self._sample(lg.reshape(1, -1), eng.pos)
            mx.async_eval(x)
            q.append(x)
            nq += 1
            since += 1
            self.plain_steps += 1
            if len(q) < 2:
                continue
            t = q.popleft().item()
            i, nread = nread, nread + 1
            now = time.perf_counter()
            if tr is not None and i not in skip:
                self.pt[0] += now - tr
                self.pt[1] += 1
            tr = now
            enter = False
            for pr in list(probes):
                if i < pr[1]:
                    continue
                if pr[2] is None:
                    pr[2] = pr[0].tolist()
                j = i - pr[1]
                if t != pr[2][j] or j + 1 == K:
                    self.hist.append((K, j + (t == pr[2][j])))
                    self.probes += 1
                    probes.remove(pr)
                    enter = enter or self._enter()
            yield [t]
            if enter:
                self._flush()
                return x, eng.pos, x

    def _sample(self, lg, pos, te=None):
        """Tokens for the rows of lg, row t at position pos + t. A sampler with wants_pos also gets the
        positions and the rows that matter (te: rows past it are never read)."""
        return self.sample(lg, pos, te) if getattr(self.sample, "wants_pos", False) else self.sample(lg)

    def _flush(self):
        if self.taps:
            self.dr.add_context(mx.concatenate(self.taps), self.tap_pos)
            self.tap_pos += len(self.taps)
            self.taps = []

    def note(self):
        """Summary for a request log line."""
        r = self.rounds
        s = f"spec {r} rounds, {self.round_tokens / r:.2f} tok/round, K {self.round_k / r:.1f}" if r else "spec 0 rounds"
        n = sum(c for _, c in self.rt.values())
        if n:
            s += (f", {1000 * sum(t for t, _ in self.rt.values()) / n:.1f} ms/round (CPU build "
                  f"{1000 * self.t_build / r:.1f}, wait {1000 * self.t_wait / r:.1f})")
        if self.plain_steps:
            s += f"; {self.plain_steps} plain steps, {self.probes} shadow drafts"
            if self.pt[1]:
                s += f", {1000 * self.pt[0] / self.pt[1]:.1f} ms/step"
        return s

    def stats(self):
        """Counters for the telemetry record (fastink/telemetry.py): ms per round by drafts verified."""
        r = self.rounds
        return {"rounds": r, "round_tokens": self.round_tokens, "mean_k": round(self.round_k / r, 2) if r else None,
                "plain_steps": self.plain_steps, "probes": self.probes, "exits": self.exits,
                "ms_round": {k: [round(1000 * t / c, 2), c] for k, (t, c) in sorted(self.rt.items())},
                "ms_step": [round(1000 * self.pt[0] / self.pt[1], 2), self.pt[1]] if self.pt[1] else None,
                "build_ms": round(1000 * self.t_build / r, 2) if r else None,
                "wait_ms": round(1000 * self.t_wait / r, 2) if r else None}

    def times(self):
        """Measured round time by drafts verified, in ms and in plain steps (if any were timed), with
        the modelled cost (_cost at K = kmax) for comparison: [(k, rounds, ms, measured, modelled)]."""
        ps = self.pt[0] / self.pt[1] if self.pt[1] else None
        return [(k, c, 1000 * t / c, t / c / ps if ps else None, self._cost(k, self.kmax))
                for k, (t, c) in sorted(self.rt.items())]

    def close(self):
        """Wait for the queued work; set eng.pos / eng.nb to where it left the engine and give the
        drafter the features of plain steps."""
        if self.ctl is not None:
            pos, nb = self.ctl.tolist()
            self.eng.pos, self.eng.nb = pos, nb
            self.ctl = None
        self._flush()


def lookup_shadow(seq, rlog, K, ngram=3, rules=(3, 6, 10)):
    """What prompt lookup would have done at the rounds of a spec run (offline, from its log).
    seq: all tokens by position (prompt, then output); rlog: SpecLoop.rlog. At each round's anchor
    (position pos), lookup finds the latest earlier occurrence of seq's last `ngram` tokens up to pos,
    proposes up to K of the tokens that followed it (known ones only, < pos + 1) and gets its matching
    prefix + 1 tokens. Returns a dict: rounds, drafter tokens, rounds with a proposal, the per-round best
    of both, and for each rule m the tokens if proposals whose suffix match is >= m tokens long had
    replaced the draft."""
    index, upto = {}, 0
    a_tot = best = has = 0
    by_rule = {m: 0 for m in rules}
    for pos, a, _ in rlog:
        while upto + ngram <= pos:                  # n-grams that end before pos
            index[tuple(seq[upto:upto + ngram])] = upto + ngram
            upto += 1
        b = m = 0
        at = index.get(tuple(seq[pos + 1 - ngram:pos + 1]))
        if at is not None:                          # seq[at - ngram:at] == seq[pos + 1 - ngram:pos + 1]
            m = ngram
            while m < 64 and at - m - 1 >= 0 and seq[at - m - 1] == seq[pos - m]:
                m += 1
            prop = seq[at:min(at + K, pos + 1)]
            tgt = seq[pos + 1:pos + 1 + K]
            n = 0
            while n < min(len(prop), len(tgt)) and prop[n] == tgt[n]:
                n += 1
            b = n + 1
            has += 1
        a_tot += a
        best += max(a, b)
        for r in rules:
            by_rule[r] += b if b and m >= r else a
    return {"rounds": len(rlog), "drafter": a_tot, "with_proposal": has, "best_of_both": best, "rules": by_rule}
