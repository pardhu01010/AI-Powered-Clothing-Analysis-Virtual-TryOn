"""Image upload validation helpers."""

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from typing import Tuple

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

# Protect against decompression bomb attacks on untrusted uploads.
Image.MAX_IMAGE_PIXELS = 40_000_000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_DIMENSION = 10_000


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedImage:
    """Raw bytes and verified metadata for a valid uploaded image."""

    content: bytes
    filename: str
    format: str
    width: int
    height: int
    size_bytes: int


def _get_limits() -> Tuple[int, int, int]:
    """Read image validation limits from environment variables."""
    max_size_mb = int(os.getenv("MAX_FILE_SIZE_MB", "10"))
    min_width = int(os.getenv("MIN_IMAGE_WIDTH", "200"))
    min_height = int(os.getenv("MIN_IMAGE_HEIGHT", "200"))
    return max_size_mb * 1024 * 1024, min_width, min_height


def _safe_display_name(filename: str | None, fallback: str) -> str:
    """Strip any directory components from an uploaded filename."""
    if not filename:
        return fallback
    return Path(filename).name or fallback


async def validate_image_upload(upload: UploadFile, field_name: str) -> ValidatedImage:
    """Validate file extension, size, integrity, format, and dimensions of an uploaded image."""
    max_bytes, min_width, min_height = _get_limits()
    display_name = _safe_display_name(upload.filename, f"{field_name}.jpg")
    ext = Path(display_name).suffix.lower()

    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"{field_name}: unsupported file extension '{ext}'. Allowed: JPEG, PNG, WebP.",
            status_code=400,
        )

    content = await upload.read(max_bytes + 1)
    if not content:
        raise ImageValidationError(f"{field_name}: uploaded file is empty.", status_code=400)

    if len(content) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise ImageValidationError(
            f"{field_name}: file exceeds maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    try:
        # First pass verifies container integrity without fully decoding pixels.
        with Image.open(BytesIO(content)) as verify_img:
            detected_format = (verify_img.format or "").upper()
            verify_img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            f"{field_name}: file is corrupted or not a valid image ({exc}).",
            status_code=400,
        ) from exc

    if detected_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"{field_name}: unsupported image format '{detected_format or 'unknown'}'. "
            "Allowed formats: JPEG, PNG, WebP.",
            status_code=400,
        )

    try:
        # Second pass reads actual pixel dimensions and confirms full decodability.
        with Image.open(BytesIO(content)) as img:
            width, height = img.size
            img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            f"{field_name}: image pixel data could not be decoded ({exc}).",
            status_code=400,
        ) from exc

    if width < min_width or height < min_height:
        raise ImageValidationError(
            f"{field_name}: image dimensions ({width}x{height}) are too small. "
            f"Minimum required: {min_width}x{min_height}px.",
            status_code=400,
        )

    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageValidationError(
            f"{field_name}: image dimensions ({width}x{height}) exceed maximum {MAX_DIMENSION}x{MAX_DIMENSION}px.",
            status_code=400,
        )

    return ValidatedImage(
        content=content,
        filename=display_name,
        format=detected_format,
        width=width,
        height=height,
        size_bytes=len(content),
    )
