# Logogram

A circular ink glyph drawn from one real forward pass of the model: ink laid on backlit glass, rolling up into
eddies. Where the stroke runs, how it swells and where it curls come from what the routers chose for one generated
token. The grain of the ink is procedural noise: seeded by that token's routing, but it carries no data of its own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logogram/hero-dark.png">
  <img alt="fastink logogram of the first generated token" src="logogram/hero-light.png" width="400">
</picture>

```
fastink logogram "What is intelligence?" -o logo.png              # run the model, then draw
fastink logogram --from fingerprint.json -o logo.png              # draw a saved fingerprint (no model)
fastink logogram --from fingerprint.json --style smoke -o logo.svg   # the vector look
```

There are two looks of the same data. **Glass** (the default) is a PNG made with numpy, scipy and Pillow. **Smoke**
is an SVG made with the standard library alone (described [below](#the-smoke-look-svg)).

## What you are looking at

Qwen4-35B-A3B has 40 decoder layers, each with a mixture-of-experts block: a router scores 256 experts and the
token's hidden state goes through the top 8, mixed by their routing weights (plus one shared expert that every
token uses). The logogram draws, for one generated token, what all 40 routers chose in the forward pass that
produced that token.

- **The ring is the depth of the model.** It starts just left of the seam at the top with layer 0 and runs
  counterclockwise to the last layer on the seam's other side. Each layer owns an equal arc (sector).
- **Position along the arc is the expert.** Inside a layer's sector, expert *e* of 256 sits at (*e* + 0.5) / 256 of
  the way. The same expert in two layers is a different expert (each layer has its own 256), so positions compare
  within a sector, not across sectors.
- **Every selected expert rolls the ink into an eddy** at its position: outside the stroke for odd expert ids,
  inside for even ones, larger with more weight (radius 3 + 93 *w*, scaled by the local stroke width, capped). The
  weakest are applied first and the strongest last. How far from the stroke an eddy sits and which way and how hard
  it spins come from the seeded generator. Eddies are left out near the seam (layers 0 and 39, and the ends of
  layers 1 and 38).
- **The stroke swells with concentrated routing.** Two smoothed profiles of the weights run around the ring:
  *load*, the sum of squared weights (high where a layer puts its weight on few experts), smoothed over about
  0.7 of a layer and scaled to mean 1, and *fine*, the sum of weights, smoothed over about a seventh of a layer.
  The stroke width is a fixed hand-drawn envelope × load^1.45 × (0.87 + 0.33 · fine); the radius moves a little
  with both.
- **The grain is the routing's signature.** The turbulence at several scales, the eddy offsets and spins come from
  one generator seeded with the sha256 of every expert id and weight of the token (and `--variant`, default 0).

Fixed artistic choices, the same for every token: the width envelope, six large swirls, the forked nib where the
stroke starts, the striations, the veil and the haze, and the seam at the top.

The overall swell of the stroke is mostly the envelope, not the token: over the example's 32 tokens, each token's
stroke width correlates 0.94 (median; 0.85 to 0.97) with the envelope alone, and the envelope accounts for about
95 % of the variance of log width (median over tokens; 84 % at the least). The routing moves the width by about
20 % along the ring and 15 % between tokens at the same place (one standard deviation of log width). Tokens differ
mostly in their eddies and grain.

How it is drawn: a 1200-unit square is sampled through a coordinate map that is warped in stages (noise fields at
several scales, then one local rotation per selected expert, then the six swirls, then coarse noise); at each stage
the stroke is laid down again as optical density (a core across the stroke, the forked nib, striations), so early
stages stay crisp and late ones billow. A veil and two blurred hazes are added, density becomes coverage as
1 − exp(−Σ), the edges of the frame fade, and the result is resampled (Lanczos) to the output size. The drawing is
made at max(960, size) pixels. The look is the FastInk Glass prototype ([`tools/glass/`](../tools/glass/README.md)),
ported with its arithmetic unchanged: the port gives the prototype's pixels exactly for all 32 example tokens at
400 px and for token 0 at 1200 and 2400 px.

## Which forward pass

The example is token 0, the first generated token of the prompt "What is intelligence?" (reasoning effort "none",
greedy). Its routing comes from the pass whose output logits chose it: forward pass 3, a single-row pass over prompt
position 26 (the chat template's last prompt token, `</think>`, id 248069), run on the engine's own decode kernels.
Positions 0–25 were prefilled in passes 0–2 (rows 0–12, 13–21, 22–25); their routing is in `prompt_routing` but is
not drawn. Token *i* > 0 comes from the pass over position 26 + *i*, whose input is token *i* − 1.
`forward_passes` in the fingerprint lists every pass of the captured run, and the CLI prints the one it draws.

## Fingerprint format (fastink-fingerprint, version 1)

JSON, model-independent: the renderers need only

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

The pictures in this page and in the README are drawn from it: `logogram/example-{light,dark}.png` with
`--theme both` (the reference for the tests), `logogram/hero-{light,dark}.png` with `--theme both --transparent
--size 720`, and `logogram/gallery-{light,dark}.png` from tokens 0, 8, 16 and 24 drawn with `--theme both --transparent
--size 400`. Each hero and gallery mark is then put on a disc of GitHub's page colour with
[`tools/glass/disc.py`](../tools/glass/disc.py) (`--page light` or `--page dark`; the gallery's four marks in one call,
side by side). GitHub picks a `<picture>` source by the system colour scheme, which can differ from the GitHub theme: on
its own page the disc blends in, on the other it keeps the ink visible.

## How a capture works

`capture.py` loads the model as the server does (`fastink serve`: elastic, all-resident gear R), renders the prompt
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

## The smoke look (SVG)

`--style smoke` draws the same routing as an SVG of black ink dispersing like smoke in water, with the standard
library alone. It reads the same data differently:

- The ring runs **clockwise** from just right of a small opening at the top; expert positions inside a sector are
  the same as in glass.
- Weight is ink: every selected expert beads the ring, and the strongest (by excess over a uniform split,
  relative to the token's strongest choice) grow hooks that curl outward like fiddleheads; the direction of curl
  comes from the expert id's parity. The ends split into brush tips, one per expert of the first (or last) layer
  above uniform weight.
- Ring thickness is signal size: the outer edge follows the L2 norm of each MoE block's output, the inner edge
  that of its input, both on a log scale over the token's own range (uniform when a fingerprint has no norms).
  These profiles correlate 0.95 to 0.98 with their mean over the example's 32 tokens, so this too is mostly a
  trait of the model.
- Smoke is router uncertainty: router entropy over all 256 experts sets how much ink billows off the ring, and
  the evenness of the top-k weights carries it farther out.

It is drawn with SVG filters (`feTurbulence`, `feDisplacementMap`, `feGaussianBlur`, `feComponentTransfer`): the
ring and billows are carried along three curl-noise fields by repeated small displacements, and the crisp thread,
tips and hooks are drawn on top. The look needs a renderer with full filter support: browsers draw it (it was tuned
and checked in Firefox), while macOS Quick Look (CoreSVG) ignores the filters and cairosvg lacks most of them.
`--no-filters` writes a flat version for such viewers; `--png` asks headless Firefox or Chrome for a PNG.

## Determinism

**Glass.** The same fingerprint data, `--variant`, size and versions of numpy, scipy and Pillow give the same
pixels; random choices come from numpy's PCG64 generator seeded with the sha256 of the variant and the token's
expert ids and weights; nothing else in the document (entropies, norms, logits) reaches the drawing apart from the
model's dimensions.
Across library versions the pixels can move a little: the prototype's 2400 px export (numpy 2.3.5, scipy 1.17.0)
and a render with numpy 2.5.5 and scipy 1.18.1 differ by at most 1 level on 0.001 % of the pixels. The tests
compare against `logogram/example-light.png` with a tolerance of 2 levels on 0.1 % of the pixels. The versions
pinned in `requirements-qwen4.txt` are the reference. Cost on an M1 Max: about 2 s and 240 MB of memory at
1200 px (the default), about 6.5 s and 0.84 GB at 2400 px.

**Smoke.** Identical fingerprint data and `SMOKE_VERSION` give identical SVG bytes, on any platform and Python 3.9
or later: every procedural choice comes from a splitmix64 generator seeded with
sha256(`fastink-logogram/<smoke version>/<routing seed>`), the noise seeds in the SVG filters are taken from the
routing seed, the render path uses pure-Python sin, cos, exp, log and powers instead of the platform's maths
library, and sums use `math.fsum`. The routing seed is the sha256 of the dimensions and the token's experts and
weights only. Entropies and norms move continuous parameters but never the random choices, so two captures of the
same computation draw the same glyph even when an entropy was summed in another order and differs in its last bit
(checked: the example and an earlier capture of the same prompt by a separate script give the same SVG bytes for
every token). A PNG made from the SVG depends on the browser and is not byte-reproducible; the SVG is the artwork.

A change of a look bumps its version (`GLASS_VERSION`, `SMOKE_VERSION` in `fastink/logogram/__init__.py`) and its
reference in the tests (the example PNG, or the golden SVG hash).

## Privacy

Neither file holds a prompt, generated text, token ids or model or machine details. Unless `--bare`, each holds one
comment (a PNG `tEXt` chunk named `Comment`, or an SVG comment) with the look and its version, the token index and
the routing seed. A saved fingerprint (`--fingerprint-out`) does contain the prompt and the generated text;
`--redact` removes them (and token ids, pieces and prompt routing) and keeps everything the drawing needs, so a
redacted fingerprint draws the same glyph and keeps the same `routing_sha256`.

The shape itself is a function of the routing, and routing is a function of the prompt. Anyone with the model can
run a guessed prompt and compare glyphs, so a logogram of a secret prompt can confirm a guess. Don't publish one
for a prompt that must stay secret.

## Options

```
fastink logogram [PROMPT | --from FILE] -o OUT.png
    --style glass|smoke     glass: PNG (default); smoke: SVG (-o OUT.svg)
    --token N               which generated token to draw (default 0)
    --theme light|dark|both dark ink on light / light ink on dark / both (OUT-light, OUT-dark)
    --size PX               glass: pixels (default 1200, 64-4096); smoke: width and height (default 1024)
    --variant N             glass: another grain and eddy spin for the same routing (default 0)
    --transparent           no background (glass: the ink density is the alpha channel)
    --bare                  no comment in the file
    --png                   smoke: also write PNGs with headless Firefox or Chrome
    --no-filters            smoke: flat ink for viewers without SVG filter support
    --fingerprint-out FILE  save the captured document     --redact   remove prompt and generated text from it
    --tokens N              tokens to generate and record (default 32)
    --logits first|all|none which tokens keep all router logits (default first)
    --model DIR             prepared model (default qwen4-ext-il in the models folder)
```

Glass needs numpy, scipy and Pillow (in `requirements-qwen4.txt`, or `pip install numpy scipy pillow`); smoke needs
only Python 3.9+. Capturing needs the installed package (or the Qwen4 environment) and the prepared model from the
README. In a checkout `bin/fastink` runs the same commands; without `.venv-qwen4` it uses python3, which can draw
saved fingerprints. Tests: `python3 -m unittest discover -s tests` (the glass tests are skipped when the packages are
missing).

## Changing the look

`glass.py` is the whole glass look, and `mapping.py` (the artistic interpretation) with `svg.py` is the whole smoke
look. Data collection and the format don't change when a look does; any renderer that reads `fastink-fingerprint`
version 1 can draw the same data differently.
