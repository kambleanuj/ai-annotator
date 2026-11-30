"""Unit tests for upload normalization (no database needed)."""

import pytest
from PIL import Image

from app.services.image_processing import InvalidImageError, process_image, to_8bit
from tests import images_factory as f


def test_plain_jpeg_needs_no_copy() -> None:
    p = process_image(f.jpeg(40, 20))
    assert (p.format, p.width, p.height) == ("JPEG", 40, 20)
    assert p.needs_working_copy is False
    assert max(p.thumbnail.size) <= 256


@pytest.mark.parametrize(
    ("orientation", "size"),
    [(1, (40, 20)), (3, (40, 20)), (6, (20, 40)), (8, (20, 40))],
)
def test_exif_orientation_is_applied(orientation: int, size: tuple[int, int]) -> None:
    """Orientation 6/8 = rotated 90°, so width and height swap."""
    p = process_image(f.jpeg(40, 20, orientation=orientation))
    assert p.orientation == orientation
    assert (p.width, p.height) == size
    assert p.needs_working_copy is (orientation != 1)


def test_orientation_6_moves_top_left_pixel_to_top_right() -> None:
    """EXIF 6 means 'rotate 90° clockwise to display': top-left goes to top-right."""
    p = process_image(f.jpeg(40, 20, orientation=6))
    r, g, b = p.working.convert("RGB").getpixel((p.width - 2, 1))
    assert g > 150 and r < 100  # the green marker pixel (JPEG is lossy, so approximate)


def test_16bit_png_is_stretched_to_8bit() -> None:
    p = process_image(f.png16())
    assert p.mode.startswith("I")
    assert p.working.mode == "L"
    assert p.needs_working_copy is True
    lo, hi = p.working.getextrema()
    assert lo <= 5 and hi >= 250  # full 0..255 range used after stretching


def test_flat_16bit_image_does_not_crash() -> None:
    img = Image.new("I;16", (10, 10), 1234)
    assert to_8bit(img).mode == "L"


def test_grayscale_png_kept_as_is() -> None:
    p = process_image(f.png(mode="L"))
    assert p.working.mode == "L"
    assert p.needs_working_copy is False


def test_palette_png_converted_to_rgb() -> None:
    p = process_image(f.png(mode="P"))
    assert p.working.mode == "RGB"
    assert p.needs_working_copy is True


def test_webp_supported() -> None:
    p = process_image(f.webp())
    assert p.format == "WEBP"


@pytest.mark.parametrize("data", [b"", b"hello, not an image", f.jpeg()[:50]])
def test_invalid_files_rejected(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        process_image(data)


def test_unsupported_format_rejected() -> None:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (5, 5)).save(buf, "GIF")
    with pytest.raises(InvalidImageError, match="Unsupported format"):
        process_image(buf.getvalue())


def test_invalid_file_rejected_even_with_ultralytics_pillow_patch() -> None:
    """Regression: Ultralytics replaces PIL.Image.open process-wide; on an unknown
    file it tries an optional HEIF plugin (ImportError if missing). Uploads must
    still get a clean "not an image" error, not a server error."""
    pytest.importorskip("ultralytics.utils.patches")  # applies the patch on import
    with pytest.raises(InvalidImageError):
        process_image(b"definitely not an image")
