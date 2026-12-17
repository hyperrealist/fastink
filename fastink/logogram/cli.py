"""fastink logogram: draw the routing of one real forward pass as a circular ink glyph.

  fastink logogram "What is intelligence?" -o logo.png          capture (runs the model), then draw
  fastink logogram --from fingerprint.json -o logo.png          draw a saved fingerprint (no model, no GPU)
  fastink logogram --from fingerprint.json --style smoke -o logo.svg      the vector look (standard library only)

Two looks: glass (default; ink on backlit glass, PNG; needs numpy, scipy and Pillow) and smoke (ink dispersing like
smoke, SVG). Neither file holds prompt or token text. --fingerprint-out saves the captured document; it contains
the prompt and the generated text unless --redact is given.
"""
import argparse
import os
import sys

from . import GLASS_VERSION, SMOKE_VERSION, fingerprint, render

EXT = {"glass": ".png", "smoke": ".svg"}


def _outputs(out, theme, style):
    root, ext = os.path.splitext(out)
    ext = ext or EXT[style]
    if theme == "both":
        return [("light", f"{root}-light{ext}"), ("dark", f"{root}-dark{ext}")]
    return [(theme, root + ext)]


def describe_token(doc, i):
    """One line on which forward pass produced token i, from the document's own record (if it has one)."""
    t = next((t for t in doc["tokens"] if t["index"] == i), None)
    fp = doc.get("forward_passes")
    if t is None or fp is None or t.get("produced_by_pass") is None:
        return f"token {i}"
    p = fp[t["produced_by_pass"]]
    a, b = p["positions"]
    where = f"position {a}" if a == b else f"positions {a}-{b}"
    return (f"token {i}: chosen by the output of forward pass {p['pass']} ({p['kind']}, {p['rows']} row(s), "
            f"{where}); routing of all {len(t['layers'])} MoE layers in that pass")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fastink logogram", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="prompt to run (captures a new fingerprint; needs the model)")
    ap.add_argument("--from", dest="src", metavar="FILE", help="render a saved fingerprint instead of capturing")
    ap.add_argument("-o", "--out", required=True,
                    help="output path: .png for glass, .svg for smoke (with --theme both: NAME-light, NAME-dark)")
    ap.add_argument("--style", choices=("glass", "smoke"), default="glass",
                    help="glass (default): ink on backlit glass, PNG; smoke: ink dispersing like smoke, SVG")
    ap.add_argument("--token", type=int, default=0, help="which generated token to draw (default 0, the first)")
    ap.add_argument("--theme", choices=("light", "dark", "both"), default="light",
                    help="light: dark ink for light backgrounds; dark: light ink for dark backgrounds")
    ap.add_argument("--size", type=int, help="pixels (glass, default 1200, 64-4096); width and height attributes "
                    "and --png pixels (smoke, default 1024)")
    ap.add_argument("--variant", type=int, default=0,
                    help="glass: another grain and eddy spin for the same routing (default 0)")
    ap.add_argument("--transparent", action="store_true",
                    help="no background (glass: the ink density becomes the alpha channel)")
    ap.add_argument("--bare", action="store_true",
                    help="no comment in the file (renderer version, token index and routing seed)")
    ap.add_argument("--png", action="store_true",
                    help="smoke: also write a PNG next to each SVG (headless Firefox or Chrome; renderer-dependent)")
    ap.add_argument("--no-filters", action="store_true", help="smoke: no smoke (flat ink only)")
    ap.add_argument("--fingerprint-out", metavar="FILE", help="save the captured fingerprint document")
    ap.add_argument("--redact", action="store_true",
                    help="with --fingerprint-out: drop prompt, generated text, token ids and prompt routing")
    ap.add_argument("--tokens", type=int, default=32, help="tokens to generate and record (default 32)")
    ap.add_argument("--logits", choices=("first", "all", "none"), default="first",
                    help="which tokens keep all router logits in the document (default: the first)")
    ap.add_argument("--model",
                    help="prepared model folder (default: qwen4-ext-il in the models folder, fastq4/paths.py)")
    a = ap.parse_args(argv)

    if (a.prompt is None) == (a.src is None):
        ap.error("give a prompt or --from FILE (not both)")
    if a.redact and not a.fingerprint_out:
        ap.error("--redact applies to --fingerprint-out")
    if a.style == "glass" and (a.png or a.no_filters):
        ap.error("--png and --no-filters apply to --style smoke (glass already writes a PNG)")
    if a.style == "smoke" and a.variant:
        ap.error("--variant applies to --style glass")
    ext = os.path.splitext(a.out)[1].lower()
    if ext and ext != EXT[a.style]:
        ap.error(f"--style {a.style} writes {EXT[a.style]} files" +
                 (" (use --style smoke for an SVG)" if ext == ".svg" else ""))
    size = a.size if a.size is not None else (1200 if a.style == "glass" else 1024)
    if a.style == "glass":
        from . import glass   # numpy, scipy and Pillow are imported when the first drawing is made
        try:
            glass._libs()
        except glass.GlassError as e:
            ap.error(str(e))
        if not glass.SIZE_RANGE[0] <= size <= glass.SIZE_RANGE[1]:
            ap.error("--size for glass: 64 to 4096")
    outs = _outputs(os.path.abspath(a.out), a.theme, a.style)
    fp_out = os.path.abspath(a.fingerprint_out) if a.fingerprint_out else None

    if a.src:
        doc = fingerprint.load(a.src)
        checks = fingerprint.validate(doc, deep=True)
        print(f"fingerprint ok ({', '.join(checks)}); routing sha256 {fingerprint.routing_sha256(doc)}",
              file=sys.stderr)
    else:
        from . import capture   # the model environment is needed only here
        kw = {"max_tokens": a.tokens, "logits": a.logits, "log": lambda m: print(m, file=sys.stderr)}
        if a.model:
            kw["model_dir"] = a.model
        try:
            doc = capture.capture(a.prompt, **kw)
        except capture.CaptureError as e:
            ap.exit(2, f"fastink logogram: {e}\n")
        v = doc["verification"]
        print(f"captured {len(doc['tokens'])} tokens; instrumentation changed the output: "
              f"{v['instrumentation_changed_output']}; routing sha256 {doc['integrity']['routing_sha256']}",
              file=sys.stderr)
        if v["instrumentation_changed_output"]:
            print("warning: an instrumented run differed from an uninstrumented one; see verification",
                  file=sys.stderr)
        if fp_out:
            fingerprint.dump(fingerprint.redact(doc) if a.redact else doc, fp_out)
            print(f"wrote {fp_out}", file=sys.stderr)
    print(describe_token(doc, a.token), file=sys.stderr)

    if a.style == "glass":
        data, ne = glass.layers(doc, a.token)
        dens = glass.alpha(data, size=size, variant=a.variant, num_experts=ne)   # one drawing, both themes
        note = None if a.bare else glass.comment(doc, a.token)
        for theme, path in outs:
            with open(path, "wb") as f:
                f.write(glass.png(glass.image(dens, theme, a.transparent), note))
            print(f"wrote {path} (glass {GLASS_VERSION}, {theme}, {size} px)", file=sys.stderr)
        return 0

    for theme, path in outs:
        svg = render.render(doc, token_index=a.token, theme=theme, size=size, bare=a.bare,
                            filters=not a.no_filters, backdrop=not a.transparent)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)
        print(f"wrote {path} (smoke {SMOKE_VERSION}, {theme})", file=sys.stderr)
        if a.png:
            from . import png
            pp = os.path.splitext(path)[0] + ".png"
            try:
                name = png.svg_to_png(path, pp, size)
                print(f"wrote {pp} ({name})", file=sys.stderr)
            except png.PngError as e:
                print(f"PNG skipped: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
