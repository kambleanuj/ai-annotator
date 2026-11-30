"""Generate small test images in memory (no binary fixtures in the repo)."""

import io
import zipfile

import numpy as np
from PIL import Image


def jpeg(width: int = 40, height: int = 20, color=(200, 30, 30), orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color)
    # Mark the top-left corner (4x4 block, survives JPEG compression) so we can
    # check where it ends up after rotation.
    img.paste((0, 255, 0), (0, 0, 4, 4))
    buf = io.BytesIO()
    if orientation is None:
        img.save(buf, "JPEG", quality=95)
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        img.save(buf, "JPEG", quality=95, exif=exif)
    return buf.getvalue()


def png(width: int = 30, height: int = 30, mode: str = "RGB") -> bytes:
    img = Image.new(mode, (width, height))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def png16(width: int = 32, height: int = 16) -> bytes:
    """16-bit grayscale gradient from 1000 to 5000 (like a medical scan)."""
    arr = np.tile(np.linspace(1000, 5000, width, dtype=np.uint16), (height, 1))
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def webp(width: int = 25, height: int = 25) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buf, "WEBP")
    return buf.getvalue()


def zip_of(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()
