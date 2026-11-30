"""Turn any uploaded image into a predictable "working image" + thumbnail.

Problems this solves:
- **EXIF orientation:** phone photos are often stored sideways with a tag that
  says "rotate 90°". Browsers, Pillow and AI models don't all honor that tag the
  same way, so boxes would end up in the wrong place. We apply the rotation
  once, here, so every later step sees the same upright pixel grid.
- **16-bit / float images** (medical, scientific): browsers can't show them and
  the models expect 8-bit. We stretch the useful intensity range (0.5–99.5
  percentile) to 0–255. The original file is kept untouched.
- **Odd color modes** (palette, CMYK, 1-bit…): converted to RGB/RGBA/L.

This module is pure image logic (bytes in, Pillow images out), with no database
or HTTP code, so it is easy to unit test.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Formats we accept. JPEG/PNG/WebP are required by the brief; TIFF and BMP are
# cheap extras (TIFF is common for 16-bit scientific/medical images).
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "TIFF", "BMP"}
# Formats browsers display natively; others always get a working copy.
BROWSER_FORMATS = {"JPEG", "PNG", "WEBP"}
# 8-bit modes that browsers and models handle directly.
DISPLAY_MODES = {"RGB", "RGBA", "L"}

THUMB_SIZE = 256
# Refuse images above this many pixels (protects the server from "decompression
# bombs": tiny files that expand to gigabytes in memory).
MAX_PIXELS = 200_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

EXIF_ORIENTATION_TAG = 0x0112


class InvalidImageError(ValueError):
    """The upload is not an image we can use. Message is shown to the user."""


@dataclass
class ProcessedImage:
    format: str  # original format, e.g. "JPEG"
    mode: str  # original Pillow mode, e.g. "I;16"
    orientation: int  # original EXIF orientation (1 = upright)
    working: Image.Image  # upright, 8-bit image used for annotation
    needs_working_copy: bool  # False => the original file can be used as-is
    thumbnail: Image.Image

    @property
    def width(self) -> int:
        return self.working.width

    @property
    def height(self) -> int:
        return self.working.height


def to_8bit(img: Image.Image) -> Image.Image:
    """Convert any Pillow mode to an 8-bit mode suitable for display (L/RGB/RGBA)."""
    if img.mode in DISPLAY_MODES:
        return img

    if img.mode in {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}:
        # High bit-depth grayscale: percentile stretch to 0..255.
        arr = np.asarray(img, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return Image.new("L", img.size, 0)
        lo, hi = np.percentile(finite, [0.5, 99.5])
        if hi <= lo:  # flat image: avoid division by zero
            lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            return Image.new("L", img.size, 0)
        scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
        scaled = np.nan_to_num(scaled, nan=0.0)
        return Image.fromarray(scaled.round().astype(np.uint8), mode="L")

    if img.mode in {"LA", "PA"} or (img.mode == "P" and "transparency" in img.info):
        return img.convert("RGBA")
    if img.mode == "1":
        return img.convert("L")
    # P without transparency, CMYK, YCbCr, LAB, HSV, RGBX, ...
    return img.convert("RGB")


def process_image(data: bytes) -> ProcessedImage:
    """Validate an uploaded file and build its working image and thumbnail.

    Raises InvalidImageError with a user-friendly message if the file is not a
    supported, readable image.
    """
    try:
        img = Image.open(io.BytesIO(data))
        fmt = (img.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise InvalidImageError(
                f"Unsupported format '{fmt or 'unknown'}'. Use JPG, PNG, WebP, TIFF or BMP."
            )
        img.load()  # decode fully now, so corrupt files fail here
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as e:
        raise InvalidImageError(f"Image is too large (limit {MAX_PIXELS // 1_000_000} megapixels).") from e
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, ImportError) as e:
        # ImportError: Ultralytics monkey-patches PIL.Image.open process-wide and,
        # on an unidentifiable file, tries to load an optional HEIF plugin before
        # giving up. Whatever the route, the answer for the user is the same.
        raise InvalidImageError("File is not a readable image (corrupt or not an image).") from e

    mode = img.mode
    orientation = int(img.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)
    if orientation not in range(1, 9):
        orientation = 1

    # Multi-frame files (animated WebP, multi-page TIFF): use the first frame.
    working = ImageOps.exif_transpose(img) if orientation != 1 else img
    working = to_8bit(working)

    needs_copy = fmt not in BROWSER_FORMATS or mode not in DISPLAY_MODES or orientation != 1 \
        or getattr(img, "n_frames", 1) > 1

    thumb = working.copy()
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)

    return ProcessedImage(
        format=fmt,
        mode=mode,
        orientation=orientation,
        working=working,
        needs_working_copy=needs_copy,
        thumbnail=thumb,
    )


def encode_working(img: Image.Image, source_format: str) -> tuple[bytes, str]:
    """Encode the working image. Returns (bytes, file extension).

    Photos (JPEG originals) stay JPEG at high quality to keep files small;
    everything else uses lossless PNG so no detail is lost (important for
    medical/scientific images and screenshots).
    """
    buf = io.BytesIO()
    if source_format == "JPEG" and img.mode in {"RGB", "L"}:
        img.save(buf, format="JPEG", quality=95, subsampling=0)
        return buf.getvalue(), "jpg"
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue(), "png"


def encode_thumbnail(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


EXTENSION_BY_FORMAT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "TIFF": "tif", "BMP": "bmp"}
