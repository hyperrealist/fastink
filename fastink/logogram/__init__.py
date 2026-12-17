"""fastink logogram: a circular ink glyph drawn from one real forward pass of the model. See docs/logogram.md.

Three parts that only meet through the fingerprint file:

  capture      capture.py: runs the engine once with routing hooks installed for that run only (needs mlx, fastq4
               and the model). Nothing is patched or imported unless a capture is asked for.
  format       fingerprint.py: 'fastink-fingerprint' version 1 (model-independent JSON): load, validate, integrity
               digest, redaction, and the per-token glyph input the renderer reads.
  rendering    mapping.py (data -> glyph description: the artistic interpretation), ink.py (geometry), svg.py
               (deterministic SVG, themes), png.py (optional PNG). Standard library only; no model, GPU or engine.

dmath.py and rng.py make the output identical on every platform: the same fingerprint and RENDERER_VERSION give the
same SVG bytes.
"""

RENDERER_VERSION = "0.2.0"
