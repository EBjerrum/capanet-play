"""Generate the app icons from the hero artwork, so they are reproducible, not pasted in.

An icon matters more than it looks like it should: on Windows and macOS it is the only
thing a non-technical user sees before deciding whether to trust the download. A generic
executable icon reads as "suspicious file"; a knight reads as "chess program".

The knight silhouette from `ressources/capanet_hero.png` is the right source -- it is a
flat, high-contrast shape, which is what survives being drawn at 16 pixels. The
photographic hero images do not; they turn to mush below about 64.

Run from the repository root, with Pillow installed (a build-time dependency only):

    python packaging/make_icons.py

### Why the .icns is written by hand

Pillow can read ICNS everywhere but only *write* it on macOS, where it shells out to
`iconutil`. Rather than make icon generation a macOS-only step -- on a project whose
author has no Mac -- the container is written directly. It is a trivial format: the magic
`icns`, a total length, then one chunk per size, each a 4-byte type code, a length, and
(for every type used here) a PNG. Apple has accepted PNG payloads for these types since
10.7.
"""

from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ressources" / "capanet_hero.png"
OUT = ROOT / "packaging" / "icons"

# The knight, measured off the 1600x420 hero. Kept as a named constant rather than
# inlined so that re-cropping after new artwork is one edit in an obvious place.
CROP = (1350, 60, 1600, 320)
MARGIN = 0.10          # breathing room, as a fraction of the longest side

# Windows reads whichever size it needs out of the one .ico; macOS wants its own chunk per
# size. 1024 is skipped deliberately: it triples the file for a size only ever seen in
# Finder's preview pane.
ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]
ICNS_TYPES = {"icp4": 16, "icp5": 32, "icp6": 64, "ic07": 128, "ic08": 256, "ic09": 512}


def square() -> Image.Image:
    """The knight on a square canvas of the artwork's own background colour."""
    hero = Image.open(SOURCE).convert("RGB")
    knight = hero.crop(CROP)
    # Sample the background from inside the crop, not from the hero's corner: the
    # artwork is a gradient, so a corner sample paints a visible frame around the knight.
    background = knight.getpixel((1, 1))
    side = int(max(knight.size) * (1 + 2 * MARGIN))
    canvas = Image.new("RGB", (side, side), background)
    canvas.paste(knight, ((side - knight.width) // 2, (side - knight.height) // 2))
    return canvas


def write_icns(image: Image.Image, path: Path) -> None:
    chunks = b""
    for code, size in ICNS_TYPES.items():
        buf = BytesIO()
        image.resize((size, size), Image.LANCZOS).save(buf, format="PNG")
        payload = buf.getvalue()
        chunks += code.encode("ascii") + struct.pack(">I", len(payload) + 8) + payload
    path.write_bytes(b"icns" + struct.pack(">I", len(chunks) + 8) + chunks)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    base = square()
    master = base.resize((512, 512), Image.LANCZOS)
    master.save(OUT / "capanet.png")
    master.save(OUT / "capanet.ico", sizes=[(s, s) for s in ICO_SIZES])
    write_icns(master, OUT / "capanet.icns")
    for name in ("capanet.png", "capanet.ico", "capanet.icns"):
        print(f"wrote {OUT / name} ({(OUT / name).stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
