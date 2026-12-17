# FastInk Glass

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="chalk.png">
    <img src="ink.png" width="333" alt="An open ring of ink with dense curls along its left edge">
  </picture>
</p>

**“What is intelligence?”**

The answer began with three letters, `Int`. To predict them, Qwen4-35B-A3B selected eight experts in each of 40 layers. Those 320 selections and their weights give the FastInk logo its shape.

[White background](FastInk-Glass.png) · [Dark background](FastInk-Night.png) · [Transparent ink](FastInk-Clear.png) · [Routing data](Int.csv)

## Reproduce the logo

Run these commands from the directory containing this README. You need Python 3.10 or newer. The renderer runs on CPU using the bundled capture, so you can try it without downloading the model.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python glass.py Int.csv --size 2400 -o mark.png
```

## How to read the ring

Start just left of the gap at twelve o’clock and follow the ink counterclockwise. Each sector corresponds to one layer. Within it, the expert IDs position small eddies. Their weights control the size of each eddy and the density of the ink. Where a few experts dominate, the stroke swells.

The open ring and split tips are artistic choices. The renderer layers crisp ink against softer plumes to suggest pigment suspended behind etched glass. All 320 routes seed the fine texture, so even one changed route can alter the whole image. Visual similarity between marks doesn’t measure similarity in meaning.

## Where the data came from

FastInk [v0.0.1](https://github.com/hyperrealist/fastink/releases/tag/v0.0.1) ran Qwen4-35B-A3B oQ4e on a 32 GB M1 Max. In the greedy capture, the model processed the last prompt token, `</think>` at position 26, and predicted `Int` (token ID 1037). [Int.csv](Int.csv) records that single prediction step. The renderer reads existing captures and runs independently of the inference server.

## Render another token

With a full FastInk v1 fingerprint, select a zero-based token index. The bundled sample contains only index 0.

```sh
python glass.py fastink-fingerprint.json --token 7 --paper transparent -o clear.png
python glass.py fastink-fingerprint.csv --token 2 --paper dark --variant 1 -o night.png
```

The defaults are token 0, variant 0, white paper and a 1200-pixel square. Output is PNG. Choose a size from 64 to 4096 pixels. Above 2400 pixels, memory use can exceed a gigabyte. For a smaller copy of the same rendering, downsample the finished file. Different sizes sample the field separately.

## Verify the renderer

Run `python -m unittest -v` here. The tests check the captured bfloat16 weights, JSON and CSV parsing, invalid input, repeatability, sensitivity to a changed route, the three exported images and the two README icons.

Run `python exports.py` to regenerate the full-size exports and a preview in the parent directory. The README icons put the mark from `FastInk-Clear.png` on a 480-pixel disc of GitHub's light or dark page colour:

```sh
python disc.py ink.png --page light --size 480 FastInk-Clear.png
python disc.py chalk.png --page dark --size 480 FastInk-Clear.png
```

GitHub picks the icon by the system colour scheme, which can differ from the GitHub theme. On its own page the disc blends in; on the other it keeps the mark visible. For byte comparisons, keep the variant, size and environment fixed. The original exports used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0.
