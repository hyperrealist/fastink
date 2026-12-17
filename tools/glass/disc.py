"""Put transparent marks on discs of GitHub's page colour, for a `<picture>` light/dark pair.

    python disc.py OUT.png --page light|dark [--size PX] [--scale 0.9] [--comment TEXT] IN.png [IN.png ...]

GitHub picks the source of a `<picture>` by the reader's system colour scheme (`prefers-color-scheme`), which can
differ from the GitHub theme, so the light picture can land on the dark page and the reverse. A transparent mark then
vanishes: black ink on near-black, white ink on white. Here each mark sits on a disc of the page colour it was made
for: black ink on white (#ffffff, GitHub's light page) or white ink on near-black (#0d1117, GitHub's dark page). On its
own page the disc blends in and only the mark shows; on the other page the disc keeps the mark visible.

Each IN's alpha channel is one mark (its colours are ignored), so IN must be a transparent render: FastInk-Clear.png,
or `fastink logogram --transparent`. The marks go side by side, one disc each, SIZE pixels across (default: the first
IN's height). A mark is reduced (Lanczos) to SCALE of the disc and centred; the disc is drawn at 4x and reduced for a
smooth edge. --comment stores one PNG text comment; without it there is none.

The pictures in this repository are made with the commands in README.md here (the header icons) and in
docs/logogram.md (the hero and the gallery).
"""
import argparse

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

PAGES = {"light": ((0, 0, 0), (255, 255, 255)), "dark": ((255, 255, 255), (13, 17, 23))}


def disc(alpha, page, size, scale=0.9):
    """RGBA, size x size: the mark (an L image, its alpha) in the page's ink colour over a disc of the page colour."""
    ink, paper = PAGES[page]
    big = Image.new("L", (4 * size, 4 * size))
    ImageDraw.Draw(big).ellipse((0, 0, 4 * size - 1, 4 * size - 1), fill=255)
    out = Image.new("RGBA", (size, size), paper + (0,))
    out.putalpha(big.resize((size, size), Image.Resampling.LANCZOS))
    m = round(scale * size)
    a = Image.new("L", (size, size))
    a.paste(alpha.resize((m, m), Image.Resampling.LANCZOS), ((size - m) // 2, (size - m) // 2))
    mark = Image.new("RGBA", (size, size), ink + (0,))
    mark.putalpha(a)
    out.alpha_composite(mark)
    return out


def strip(alphas, page, size, scale=0.9):
    out = Image.new("RGBA", (size * len(alphas), size))
    for i, a in enumerate(alphas):
        out.paste(disc(a, page, size, scale), (i * size, 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--page", choices=tuple(PAGES), required=True)
    ap.add_argument("--size", type=int)
    ap.add_argument("--scale", type=float, default=0.9)
    ap.add_argument("--comment")
    a = ap.parse_args(argv)
    alphas = [Image.open(p).getchannel("A") for p in a.inputs]
    info = PngInfo()
    if a.comment:
        info.add_text("Comment", a.comment)
    strip(alphas, a.page, a.size or alphas[0].height, a.scale).save(a.out, pnginfo=info)


if __name__ == "__main__":
    main()
