"""SVG -> PNG with whatever rasteriser is installed. Optional: the SVG is the artwork and the deterministic output.

PNG pixels depend on the rasteriser (anti-aliasing, blur), so only the SVG is byte-for-byte reproducible.
Tried in order: resvg, rsvg-convert (librsvg), macOS CoreSVG (osascript, no install needed), cairosvg (Python
package; it ignores the blur filter, so the soft halo is missing). The PNG keeps the transparent background.
"""
import os
import shutil
import subprocess

_JXA = r"""
ObjC.import('AppKit');
function run(argv) {
  const img = $.NSImage.alloc.initWithContentsOfFile(argv[0]);
  if (!img || img.isNil()) { return "load failed"; }
  const px = parseInt(argv[2]);
  const rep = $.NSBitmapImageRep.alloc.initWithBitmapDataPlanesPixelsWidePixelsHighBitsPerSampleSamplesPerPixelHasAlphaIsPlanarColorSpaceNameBytesPerRowBitsPerPixel(null, px, px, 8, 4, true, false, $.NSDeviceRGBColorSpace, 0, 0);
  $.NSGraphicsContext.saveGraphicsState;
  $.NSGraphicsContext.setCurrentContext($.NSGraphicsContext.graphicsContextWithBitmapImageRep(rep));
  img.drawInRectFromRectOperationFraction($.NSMakeRect(0, 0, px, px), $.NSZeroRect, $.NSCompositingOperationSourceOver, 1.0);
  $.NSGraphicsContext.restoreGraphicsState;
  const data = rep.representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}));
  return data.writeToFileAtomically(argv[1], true) ? "ok" : "write failed";
}
"""


class PngError(RuntimeError):
    pass


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise PngError(f"{cmd[0]}: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout.strip()


def available():
    """Names of the rasterisers found on this machine, in the order they are tried."""
    out = []
    if shutil.which("resvg"):
        out.append("resvg")
    if shutil.which("rsvg-convert"):
        out.append("rsvg-convert")
    if shutil.which("osascript"):
        out.append("coresvg")
    try:
        import cairosvg  # noqa: F401
        out.append("cairosvg")
    except Exception:  # noqa: BLE001
        pass
    return out


def svg_to_png(svg_path, png_path, px=1024, using=None):
    """Rasterise svg_path to a px x px PNG. Returns the rasteriser's name."""
    names = [using] if using else available()
    if not names:
        raise PngError("no SVG rasteriser found: install resvg or librsvg (rsvg-convert), or pip install cairosvg")
    errors = []
    for name in names:
        try:
            if os.path.exists(png_path):
                os.remove(png_path)
            if name == "resvg":
                _run(["resvg", "-w", str(px), "-h", str(px), svg_path, png_path])
            elif name == "rsvg-convert":
                _run(["rsvg-convert", "-w", str(px), "-h", str(px), "-o", png_path, svg_path])
            elif name == "coresvg":
                res = _run(["osascript", "-l", "JavaScript", "-e", _JXA, os.path.abspath(svg_path),
                            os.path.abspath(png_path), str(px)])
                if res != "ok":
                    raise PngError(f"coresvg: {res}")
            elif name == "cairosvg":
                import cairosvg
                cairosvg.svg2png(url=svg_path, write_to=png_path, output_width=px, output_height=px)
            else:
                raise PngError(f"unknown rasteriser {name}")
            if os.path.exists(png_path) and os.path.getsize(png_path) > 0:
                return name
            raise PngError(f"{name}: no output")
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
    raise PngError("; ".join(errors))
