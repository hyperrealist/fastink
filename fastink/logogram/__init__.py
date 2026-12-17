"""fastink logogram: a circular ink glyph drawn from one real forward pass of the model. See docs/logogram.md.

Three parts that only meet through the fingerprint file:

  capture      capture.py: runs the engine once with routing hooks installed for that run only (needs mlx, fastq4
               and the model). Nothing is patched or imported unless a capture is asked for.
  format       fingerprint.py: 'fastink-fingerprint' version 1 (model-independent JSON): load, validate, integrity
               digest, redaction, and the per-token glyph input the renderers read.
  rendering    two looks of the same data:
               glass.py   the default: ink on backlit glass, a PNG (numpy, scipy and Pillow, imported only when a
                          drawing is made).
               smoke      mapping.py (data -> glyph description), ink.py (geometry), svg.py (deterministic SVG,
                          themes), png.py (optional PNG through a browser): ink dispersing like smoke, an SVG.
                          Standard library only; dmath.py and rng.py make it identical on every platform: the same
                          fingerprint and SMOKE_VERSION give the same SVG bytes.

No renderer needs the model, the GPU or the engine.
"""

GLASS_VERSION = "0.3.0"   # glass.py; a change of its pixels bumps it and the reference images in docs/logogram/
SMOKE_VERSION = "0.2.0"   # mapping.py + svg.py; it also seeds the smoke's random choices, so a bump changes the SVG
