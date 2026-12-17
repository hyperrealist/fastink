"""SVG -> PNG with an installed browser or rasteriser. Optional: the SVG is the artwork and the deterministic output.

The smoke is drawn by SVG filters (turbulence, displacement, blur, transfer tables), so the PNG needs a renderer with
full filter support. Tried in order: headless Firefox, headless Chrome (or Chromium, Edge), resvg, rsvg-convert
(librsvg). The look was tuned in Firefox and only the Firefox path was checked; the others implement the same filter
primitives. macOS CoreSVG and cairosvg ignore these filters, so they are not used. PNG pixels
depend on the renderer, so only the SVG is byte-for-byte reproducible. A browser screenshot puts a white page behind
a transparent SVG.
"""
import os
import shutil
import subprocess
import tempfile

_MAC_APPS = {
    "firefox": ["/Applications/Firefox.app/Contents/MacOS/firefox"],
    "chrome": ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Chromium.app/Contents/MacOS/Chromium",
               "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"],
}
_PATH_NAMES = {
    "firefox": ["firefox"],
    "chrome": ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"],
}


class PngError(RuntimeError):
    pass


def _run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise PngError(f"{os.path.basename(cmd[0])}: timed out") from None
    if r.returncode != 0:
        raise PngError(f"{os.path.basename(cmd[0])}: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout.strip()


def _find(kind):
    for name in _PATH_NAMES[kind]:
        p = shutil.which(name)
        if p:
            return p
    for p in _MAC_APPS[kind]:
        if os.path.exists(p):
            return p
    return None


def available():
    """Names of the renderers found on this machine, in the order they are tried."""
    out = [k for k in ("firefox", "chrome") if _find(k)]
    out += [k for k in ("resvg", "rsvg-convert") if shutil.which(k)]
    return out


def svg_to_png(svg_path, png_path, px=1024, using=None):
    """Render svg_path to a px x px PNG. Returns the renderer's name."""
    names = [using] if using else available()
    if not names:
        raise PngError("no renderer with SVG filter support found: install Firefox or Chrome (or resvg / librsvg)")
    url = "file://" + os.path.abspath(svg_path)
    errors = []
    for name in names:
        try:
            if os.path.exists(png_path):
                os.remove(png_path)
            if name in ("firefox", "chrome"):
                exe = _find(name)
                if not exe:
                    raise PngError(f"{name}: not found")
                with tempfile.TemporaryDirectory(prefix="fastink-logogram-") as prof:
                    if name == "firefox":
                        _run([exe, "--headless", "--no-remote", "--profile", prof, f"--window-size={px},{px}",
                              "--screenshot", os.path.abspath(png_path), url])
                    else:
                        _run([exe, "--headless=new", f"--user-data-dir={prof}", "--hide-scrollbars",
                              "--force-device-scale-factor=1", f"--window-size={px},{px}",
                              f"--screenshot={os.path.abspath(png_path)}", url])
            elif name == "resvg":
                _run(["resvg", "-w", str(px), "-h", str(px), svg_path, png_path])
            elif name == "rsvg-convert":
                _run(["rsvg-convert", "-w", str(px), "-h", str(px), "-o", png_path, svg_path])
            else:
                raise PngError(f"unknown renderer {name}")
            if os.path.exists(png_path) and os.path.getsize(png_path) > 0:
                return name
            raise PngError(f"{name}: no output")
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
    raise PngError("; ".join(errors))
