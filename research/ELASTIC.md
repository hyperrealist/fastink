# Release: elastic expert residency, design (2026-12-16, branch `release`)

> Working design notes as of 2026-12-16, published as kept in our working repository on 2026-12-17, with edits for privacy and one marked correction (listed at the end).
> References of the form `ev:path@commit` point into that repository, which is not public yet; treat them as
> our own report until the folders are published.


Release engineering, not a research line. This file is the design and its open measurements. Numbers say what
kind of evidence they are: **measured** (raw data in bench/), **computed** (from our logs), **estimate** (ours).

## 1. What the engine must do

From the release objective: one process serves Qwen4 from short prompts to 524,288 tokens of context,
bit-exact, without swap, without KV on the SSD, with competitive short-context speed, and without the person using it restarting
the conversation or setting cache budgets.

## 2. Two gears, one ladder

| Gear | What runs | Speed at short context | Range |
|---|---|---|---|
| R | every expert resident, MTP head, switch policy | 12.1-12.9 ms/token, 78-83 tok/s (measured, one smoke run, 96 tokens); plain 13.89 ms (E0) | to about 134k (computed, planner 0e4e0ae after qsa3) |
| O(C) | offload2 with C expert records in its pool, rt8_lmap, plain gated decode | 0.5: 21.5 ms at 10k (measured, p1mem smoke); 0.4: 26.6 ms; 0.3: 33.5 ms (measured, E3-final dev means) | C chosen for the context, down to about 0.47 at 512k (computed below) |

**Decode at depth (computed from logs, rel-p2mem p1-p3, 64 tokens each, 163,840-token corpus prompt, share 0.5):**
30.9-31.8 ms per token, of which the coordinator's stall is 12.1-12.9 ms (stall_ns / 64); 30 non-hits and 48 SSD
reads per token (0.86-0.89 ms each). Without the stall a token takes about 19 ms. p1mem's 522k run: 32.95 ms, stall a
third. So O's speed at depth is set by misses (how well C covers this text's routing), not by attention: p1mem's
linear interpolation between 10k and 522k (24.8 ms at 163k) is wrong. Whether the 10k smoke's 21.5 ms is lower
because of depth or because of its text is open (different prompts): E0 measures both depths on one text.

Decode in O is plain: offload2 serves one-token passes only. MTP's gain over plain in R is 1.08x geometric mean
(measured, mtpgen ed4c4ac; code 1.08-1.13, prose 0.99).

**Unmeasured and needed before the ladder's thresholds are set:** O(C) at shares 0.6-1.0, at short context and at
depth. If O at C = 10,240 (every expert in the pool) runs within a few percent of R plain, the ladder could be O only
(simpler, about 1.1x slower than R+MTP at short context). That is a decision for later if it comes to it: it trades
short-context speed for one code path.

## 3. Memory model (refitted from p2mem, measured at 161,792 tokens, share 0.5, p1)

rel-p2mem p1 (base) at the 161,792 diagnostic: footprint 18.438 GB = MLX active 15.678 + MLX cache 1.878 + excess
0.882. The walk at 4,096 (U_dedup 0.069 GB: the earlier 0.62 GB constant is located):
- offload2's prefill layer buffer F: 0.453 GB (256 records, one layer, allocated at the first prefill);
- staging 0.255 GB; fused's pending HC handoff 0.076 GB; rt8_lmap's tables 0.045 GB; recurrent state 0.065 GB.

The excess grows 2.75 KB per token (MALLOC_SMALL, 0.995 of its growth 65k-162k): idxtail's host rows of the
indexer keys, about 2.6 KB per token. rel-idxdrop drops them (exactness checks first). MLX's cache at chunk rows:
1.55-1.88 GB; a 512 MiB cap saves 0.693 GB of footprint (A/A spread 0.001-0.005) at 1.001x prefill time (A/A
spread 0.968-0.989) with MLX's peak unchanged (measured, rel-p2mem p1-p4 ABBA, 984ba9c). Adopted for long prefill.

Projection to 524,288 at share 0.5 from p1 (computed): + K/V 20,480 B and indexer 640 B per token over 362,496 more
tokens = +7.66 GB, so 26.1 GB footprint at chunk rows with idxdrop (27.1 without; p1mem measured 27.45 at 522k and
swapped 0.14 GB), about 25.4 GB with the cache cap. Each 0.05 of share is 512 records = 0.906 GB.

The original model (below) used p1mem's terms:

Physical footprint of the process, F(N, C), at context N with C pool records (REC = 1,769,472 B):

    F = base + C * REC + staging + KV(N) + state + U + E(N) + cache + transient

- base, non-expert weights and engine buffers: about 2.41 GB at share 0.5 (computed: installed 11.496 GB measured in
  p1mem minus the pool 4,992 * REC = 8.833 GB minus staging 144 * REC = 0.255 GB);
- KV(N): 20,480 B/token K and V, preallocated by plan; the indexer 640 B/token (measured, p1mem);
- state: recurrent and conv 0.064 GB (computed);
- U: 0.62 GB found at every depth in p1mem; p2mem P1 locates it;
- E(N): footprint outside MLX, 0.67 GB at 8k, 2.18 KB/token past 64k (measured, p1mem); p2mem diagnoses it;
- cache: MLX's buffer cache, 1.5-2.2 GB at chunk rows (measured, p1mem); p2mem tests a cap;
- transient: prefill's chunk transient, 0.8-1.25 GB (measured, p1mem).

The budget is set by swap, not by MLX: p1mem's process reached 27.45 GB and the system swapped 0.14 GB. The ceiling
F_max is set below that with a reserve (section 5).

Computed with p1mem's terms (E as measured at each depth, cache 1.5 GB, transient 0.8 GB) and F_max = 26.5 GB
(estimate; p2mem changes cache and E). Fixed part 5.65 GB = base 2.41 + staging 0.255 + state 0.064 + U 0.62 + cache
1.5 + transient 0.8:

| N | KV + indexer | E (p1mem) | room for the pool | C | share |
|---|---|---|---|---|---|
| 8k | 0.17 | 0.67 | 20.0 | all | 1.0 (gear R) |
| 128k | 2.77 | 0.97 | 17.1 | 9,670 | 0.94 |
| 256k | 5.54 | 1.33 | 14.0 | 7,900 | 0.77 |
| 384k | 8.30 | 1.70 | 10.9 | 6,130 | 0.60 |
| 512k | 11.07 | 1.77 | 8.0 | 4,520 | 0.44 |

## 4. Mechanism

**When the gear and C change:** at request boundaries only, from the planned end of the request, N_end = prompt +
reserve for generation (the client's max_tokens, capped; a default reserve when absent). The planner rounds N_end up
to a step so that a growing conversation resizes every few tens of thousands of tokens, not every turn.

**Order inside a resize (no transient beyond what exists):**
1. end the run; stop the coordinator (offload2.resize does both);
2. free the pool and clear MLX's cache;
3. grow the KV buffer to the new plan (one copy; its transient, the old buffer, fits in the freed pool);
4. allocate the new pool, C' records; restart the coordinator;
5. warm the pool: the next prefill's keep and decode start's warm read refill it from the SSD (read-only).

offload2.resize (frozen, used by E3-final with R1 checking that a resized pool behaves as a fresh one) already does
1, 2 and 4 with an empty table. Step 3 and the planner are new code. kvprealloc grows the K/V buffer only inside a
prefill chunk's update (one copy to PLAN, or doubling when PLAN is too small), so the planner sets
kvprealloc.plan(N_end) before the request and the growth happens in that request's first chunk; for the shrink-first
order the planner instead grows explicitly between steps 2 and 4 (a new helper; kvplace.copy_rows does the copy).
offload2.install frees the original expert arrays before it allocates the pool (it raises if less than 95 % is
freed), so R to O in place never holds both. Refill cost (estimate): up to C' records read at
decode start, about 1.5-3 s at 0.5-0.9; measured in E1.

**R to O:** offload2.install after verify is possible in principle (verify raises max_t only inside its rows()
context), so the shift could happen in place, keeping the KV cache. **O to R:** offload2 has no uninstall; a new
module would stop it, restore the patched methods and read every expert back into per-layer arrays (about 18 GB from
the SSD, estimate 4-6 s), only at a new conversation.

**Mid-request crossing:** if decode reaches the planned KV size (generation longer than its reserve), the run ends,
the resize runs, and decode resumes with an empty pool warmed from the run's recent routing. Rare by construction;
its cost goes into the latency distribution.

**Built (2c2b51c, fastq4/elastic.py, behind the server's --elastic):** the planner runs before each request on the
worker thread. A continued conversation's K/V rows are planned as prompt + reply room + 64 rounded up to 32,768 rows,
so buffers are copied about once per 32k tokens. Order: shrink the pool first (offload2.resize), then grow the K/V
buffers one layer at a time (session.reserve; the transient is one layer's old buffer). R to O in place drops the
MTP head and installs offload2 after the head stack (to_offload); O to R needs a restart in v1. A grow happens only
at a fresh request and by at least 2 steps. The mid-request crossing is not built: the reply room is planned before
the request, and decode stops at it. E1 (22f8f68) tests the switch, the shrinks, a grow and the exactness.

**Exactness:** every gear and every C is token-exact against stock (measured for offload2 at dev contexts, 855/855;
for resize, R1 in E3-final). *[Correction, 2026-12-17: this overstated the evidence. The 855 runs were offload2 at
pools of 20, 30 and 40 % on 54 development prompts, and their tokens were compared with a capture made by the
resident fastink engine, not with stock mlx-vlm; not every gear or C was tested. See research/exactness.]* The new checks: a conversation that crosses several resizes gives the same tokens as one
fixed-gear run of the same text, and the same as stock where stock fits.

## 5. Reserve and pressure (built 2c2b51c; constants provisional until E1/E2)

Built: before each request the planner reads available memory (free + inactive + speculative + purgeable,
fastq4/memstat.py, about 36 us) and requires added = (C' - C) x REC + grow_rows x KV_ROW + transient <= available -
reserve, with reserve 1.5 GiB, transient 1.3 GiB for a prefill over 4,096 rows (else 0.3 GiB) plus one layer's old
K/V buffer while it grows, and offload2's own buffers 0.25 GiB. In R the request runs while everything fits; else O
at the largest k. Below share 0.3 (k 6) other slots are dropped, least recently used first; then the request is
refused with HTTP 400 "prompt is too long: N tokens > M maximum", which agent clients answer by compacting. Other
programs' growth lowers C at the next request; nothing reacts mid-request (a request is at most its planned size).

Design notes kept from before p2mem:

- F_max from the no-swap boundary with a reserve for other apps; read the system's state at request start
  (vm_stat available, kern.memorystatus_level) and lower C when others hold more.
- Refuse, with a clear error, a request whose N_end cannot fit at the smallest allowed C rather than swap.

## 6. Restoring prefixes (server, Phase 2)

What "restore" means in the server, and what each case needs (design, 2026-12-16; nothing here is built yet):

- **Growing conversation, same prefix** (the common case: the new prompt is the cached prompt + generation + a new
  message): feed only the new suffix. Needs nothing beyond the caches in memory. offload2's decode start must then warm
  from the conversation's last 2,048 positions, not only this turn's prefill: `_decode_start` (frozen) sets the pool to
  exactly the LRU of this prefill's last min(d0, 2,048) positions and drops every other resident, so a 50-token tool
  result would leave the pool holding only what those 50 positions routed. A session layer (new file) keeps a ring of
  the last 2,048 positions' routing over prefill and decode (offload2.routing() gives decode's rows), 0.66 MB, and
  hands the window to decode start. Exact either way; speed only. **Built: fastq4/warmhist.py (2135955), on by
  default with offload2 (Q4_WARMHIST=0 off); session.py keeps the ring per conversation.**
- **Divergence inside the cached prefix** (the client re-renders an earlier message, a rewind, a fork over budget):
  stock's trim cannot be used. The GDN layers' recurrent state cannot be rolled back, and with idxdrop the indexer's
  raw rows before base are gone (trim raises). Native restore to a snapshot instead: at each turn boundary keep the
  small state in memory (GDN and PLE arrays, indexer tails with the < 4 rows of the partial block, scalars:
  prefix_store's "small state", about 65 MB) and later set K/V and indexer offsets back to that depth (the row
  buffers are append-only below it) and reload the small state. A few snapshots per conversation. A divergence with
  no snapshot at or below it prefills again from the deepest one. **Built: fastq4/session.py (3b1e470): snapshots at
  each prompt end and at marks, 4 kept plus 2 pinned system-prompt snapshots; paths live / restore / fresh; tests
  rel-session T1-T7 (not yet run).**
- **Across processes** (a restart, an explicit save): prefix_store's disk checkpoints, written once per distinct
  prefix and only when asked (no automatic KV persistence). Missing today: the MTP head's cache (entries q < D - 1,
  2,140 B per token, plus the carried mixer row) and offload2's routing window. Without them the restored run is
  exact but its speed differs from a fresh one: decode start warms from the resumed part only, and the head drafts
  from an empty cache.
- rt8_lmap's only cross-call state is the previous call's last token (`_ltok`), set by the resumed prefill; a restore
  leaves at least one prompt token to feed.

## 7. Measurements this needs (in order)

- E0, speed per gear: decode at 8k and at 128k for R+MTP, R plain, O at shares 1.0, 0.9, 0.8, 0.7, 0.6, 0.5;
  prefill at 8k and 32k for the same. Sets the ladder and the R range.
- E1, resize cost and exactness: a scripted conversation from 8k to past 256k with resizes at each step, against
  one fixed-gear run. Pre-registered as bench/2026-12-16-rel-e1 (22f8f68): 8k to 257k, R to O(k16), shrinks to k14,
  k12, k10, a grow to k14, against offload2 at k10.
- E2, the 512k rerun with the p2mem fixes, then Phase 3's grid.

## Edits for publication

- The objective's source document and a smoke run's prompt-set name replaced by descriptions; two mentions of the project owner reworded.
- 2026-12-17: one correction in section 4 (exactness), marked in place.
