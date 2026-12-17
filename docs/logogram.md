# Logogram

A circular ink glyph drawn from one real forward pass of the model: black ink dispersing like smoke in water, on
white. Where the ink sits, how heavy it is, its hooks and its split brush tips come from what the routers chose for
one generated token. The swirl of the smoke is procedural noise: seeded by that token's routing, but it carries no
data of its own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logogram/example-dark.svg">
  <img alt="fastink logogram of the first generated token" src="logogram/example-light.svg" width="360">
</picture>

```
bin/fastink logogram "What is intelligence?" -o logo.svg              # run the model, then draw
bin/fastink logogram --from fingerprint.json -o logo.svg              # draw a saved fingerprint (no model)
```

## What you are looking at

Qwen4-35B-A3B has 40 decoder layers, each with a mixture-of-experts block: a router scores 256 experts and the
token's hidden state goes through the top 8, mixed by their routing weights (plus one shared expert that every
token uses). The logogram draws, for one generated token, what all 40 routers chose in the forward pass that
produced that token.

- **The ring is the depth of the model.** It starts at the top, just right of a small opening, with layer 0, and
  runs clockwise to the last layer on the opening's other side. Each layer owns an equal arc (sector).
- **Position along the arc is the expert.** Inside a layer's sector, expert *e* of 256 sits at (*e* + 0.5) / 256 of
  the way. The same expert in two layers is a different expert (each layer has its own 256), so positions compare
  within a sector, not across sectors.
- **Weight is ink.** A routing weight is turned into its excess over a uniform split, s = (w · k − 1) / (k − 1),
  relative to the token's strongest choice anywhere in the model. Every selected expert beads the ring at its angle
  (visible where the ring is thin); the strongest grow hooks that curl outward like fiddleheads, longer, thicker and
  tighter with more weight. The direction of curl comes from the expert id's parity.
- **The ends split into brush tips.** At the start, one tip per expert of layer 0 above uniform weight (w > 1/k, 1 to
  4 tips); at the end, the same for the last layer (2 to 5 tips).
- **Ring thickness is signal size.** The ring goes from a hairline to a heavy mass: the outer edge follows the size
  of what each MoE block adds to the residual stream (L2 norm of its output), the inner edge the size of what it
  reads (L2 norm of its input), both on a log scale over the token's own range. Where the ring is heavy it dissolves
  into smoke around a crisp thread; where it is thin only the thread shows. The ring is drawn uniform when a
  fingerprint has no norms.
- **Smoke is router uncertainty.** Router entropy over all 256 experts, scaled to the token's own range, sets how
  much ink billows off the ring at each layer; the evenness of the 8 weights (top-k entropy / ln 8) carries it
  farther out.

The heavy half of the ring is mostly the model, not the token: in the example's 32 tokens, each token's
ring-thickness profile (log output norm over the token's range) correlates 0.95 to 0.98 with their mean, and the
last layers are the heaviest. Tokens differ mostly in hooks, tips, beads and smoke.

How it is drawn: the ring body and the billows are blurred a little and carried along three curl-noise velocity
fields (divergence-free noise, so the ink swirls without thinning out) by repeated small displacements, with a
slight blur every few steps; two transfer tables turn the result into a dark core and a translucent grey veil with
curly edges. The thread, tips and hooks are drawn on top as crisp ink with roughened edges. All of it is SVG
filters (`feTurbulence`, `feDisplacementMap`, `feGaussianBlur`, `feComponentTransfer`), so the look needs a renderer
with full filter support: browsers draw it (it was tuned and checked in Firefox; other browsers implement the same
primitives but were not checked), while macOS Quick Look (CoreSVG) ignores the filters and shows flat grey dots, and
cairosvg lacks most of them. `--no-filters` writes a flat version
without smoke for such viewers.

## Which forward pass

The example is token 0, the first generated token of the prompt "What is intelligence?" (reasoning effort "none",
greedy). Its routing comes from the pass whose output logits chose it: forward pass 3, a single-row pass over prompt
position 26 (the chat template's last prompt token, `</think>`, id 248069), run on the engine's own decode kernels.
Positions 0–25 were prefilled in passes 0–2 (rows 0–12, 13–21, 22–25); their routing is in `prompt_routing` but is
not drawn. Token *i* > 0 comes from the pass over position 26 + *i*, whose input is token *i* − 1.
`forward_passes` in the fingerprint lists every pass of the captured run, and the CLI prints the one it draws.

## Fingerprint format (fastink-fingerprint, version 1)

JSON, model-independent: the renderer needs only

```json
{
  "format": "fastink-fingerprint", "format_version": 1,
  "model": {"num_layers": 40, "num_experts": 256, "top_k": 8},
  "tokens": [{"index": 0, "layers": [{"layer": 0, "experts": [..8 ids..], "weights": [..8 floats..]}, ...]}]
}
```

`experts` are in rank order (largest weight first; exact ties by larger router logit, then smaller id), and
`weights` are the engine's own bfloat16 values written as exact decimals. Optional per layer: `weights_bf16_bits`,
`router_logits` (all 256), `selected_logits`, `router_entropy_nats`, `topk_entropy_nats`, `moe_in_l2`,
`moe_out_l2`. A capture also records the model, engine commit, hardware, software, request, every forward pass,
the verification runs, and the routing of the prompt positions. `schema` inside each captured document describes
every field; the same descriptions are `fingerprint.SCHEMA_V1`.

`integrity.routing_sha256` is the sha256 of the canonical JSON of the dimensions and every token's layer, experts and
weights; it survives redaction. `integrity.document_sha256` covers the whole document except `integrity`.
`fingerprint.validate(doc, deep=True)` checks the structure, the digests and, where the optional fields are present,
that the weights equal their bfloat16 bits, the experts are the top-k of the logits, the weights equal the
renormalised softmax of the logits within bfloat16 rounding, and the stored entropies.

The example, [`logogram/example-fingerprint.json`](logogram/example-fingerprint.json), was captured with the
command above (`--tokens 32 --logits first`): 32 tokens, all 256 router logits for token 0, entropies and norms for
all.

## How a capture works

`capture.py` loads the model as the server does (`serve_q4.sh`: elastic, all-resident gear R), renders the prompt
with the server's chat renderer, and runs it five times in one process, each in a fresh session:

| run | path | hooks |
|---|---|---|
| A | greedy with the MTP head (the server's path for this request) | none |
| B | plain greedy | none |
| C | plain greedy | log-probability hash only |
| D | plain greedy | log-probability hash + routing hooks: **the capture** |
| E | plain greedy, after the hooks were removed | none |

The routing hooks wrap four callables (the MoE block's `__call__`, `fastq4.moe.route_finish`, the router Linear and
the expert dispatch) inside a `with` block and restore them after run D; when no capture runs, no wrapper exists, so
the engine runs as released with no overhead. The document records whether every run produced D's tokens and
whether C's and D's log-probability hashes (sha256 of every float32 log-probability vector) are equal. Single-row
passes are read from the engine's own router; multi-row prefill passes go through mlx-vlm's stock MoE block, where
the expert ids are read at the expert dispatch and the weights recomputed with the block's own ops from the
captured logits. The capture needs the all-resident gear (about 25 GB free); it stops with a message otherwise.

## Determinism

Identical fingerprint data and renderer version give identical SVG bytes, on any platform and Python 3.9 or later:
every procedural choice comes from a splitmix64 generator seeded with
sha256(`fastink-logogram/<renderer version>/<routing seed>`), the noise seeds in the SVG filters are taken from the
routing seed, the render path uses pure-Python sin, cos, exp, log
and powers instead of the platform's maths library, and sums use `math.fsum`. The routing seed is the sha256 of the
dimensions and the token's experts and weights only. Entropies and norms move continuous parameters (branching,
dispersion, ring width) but never the random choices, so two captures of the same computation draw the same glyph
even when an entropy was summed in another order and differs in its last bit (checked: the example and an earlier capture of the same prompt by a separate script,
whose entropies differ in the last bit, give the same SVG bytes for every token). Changing `mapping.py` (the artistic
interpretation) changes the artwork, so it bumps `RENDERER_VERSION` and the golden hash in the tests. PNG files
depend on the renderer (noise, anti-aliasing, blur) and are not byte-reproducible; the SVG is the artwork.

## Privacy

The SVG contains no prompt, no generated text, no token ids and no model or machine details; unless `--bare`, one
comment names the renderer version, the token index and the routing seed. A saved fingerprint (`--fingerprint-out`) does contain the
prompt and the generated text; `--redact` removes them (and token ids, pieces and prompt routing) and keeps
everything the drawing needs, so a redacted fingerprint draws the same glyph and keeps the same `routing_sha256`.

The shape itself is a function of the routing, and routing is a function of the prompt. Anyone with the model can
run a guessed prompt and compare glyphs, so a logogram of a secret prompt can confirm a guess. Don't publish one
for a prompt that must stay secret.

## Options

```
bin/fastink logogram [PROMPT | --from FILE] -o OUT.svg
    --token N               which generated token to draw (default 0)
    --theme light|dark|both dark ink for light backgrounds / light ink for dark / both (OUT-light.svg, OUT-dark.svg)
    --size PX               width and height (default 1024)
    --png                   also write PNGs with headless Firefox or Chrome (then resvg or rsvg-convert, unchecked)
    --transparent           no background rectangle (the PNG of a browser still has a white page behind it)
    --bare                  no comment in the SVG
    --no-filters            no smoke: flat ink for viewers without SVG filter support
    --fingerprint-out FILE  save the captured document     --redact   remove prompt and generated text from it
    --tokens N              tokens to generate and record (default 32)
    --logits first|all|none which tokens keep all router logits (default first)
    --model DIR             prepared model (default models/qwen4-ext-il)
```

Rendering needs only Python 3.9+ (no packages). Capturing needs the Qwen4 environment and model from the README;
`bin/fastink` runs through `scripts/q4_run.py` when `.venv-qwen4` exists. Tests:
`python3 -m unittest discover -s tests`.

## Changing the look

`mapping.py` is the whole artistic interpretation: it turns one token's routing into plain primitives (ring band,
crisp thread, tapered strokes for tips and hooks, billows that feed the smoke), and `svg.py` writes them with the
smoke and ink filters. Data collection and the format don't
change when the look does; any renderer that reads `fastink-fingerprint` version 1 can draw the same data
differently.
