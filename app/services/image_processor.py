"""Image preprocessing using Pillow and OpenCV."""

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.schemas.garment import ImageMetadata
from app.utils.validators import ValidatedImage


@dataclass(frozen=True)
class ProcessedImage:
    """Preprocessed JPEG bytes together with metadata."""

    content: bytes
    mime_type: str
    metadata: ImageMetadata


def _to_rgb_with_white_bg(img: Image.Image) -> Image.Image:
    """Convert image to RGB, compositing transparency onto a clean white background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return img.convert("RGB")


def _resize_preserving_aspect(bgr_image: np.ndarray, max_dimension: int) -> np.ndarray:
    """Downscale an image so its longest edge is at most max_dimension pixels."""
    height, width = bgr_image.shape[:2]
    longest_edge = max(height, width)
    if longest_edge <= max_dimension:
        return bgr_image

    scale = max_dimension / float(longest_edge)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(bgr_image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def preprocess_image(
    validated: ValidatedImage,
    request_id: str,
    role: str,
    save_to_disk: Optional[bool] = None,
) -> ProcessedImage:
    """EXIF-orient, normalize to RGB, resize with OpenCV, encode JPEG, and optionally persist."""
    max_dimension = int(os.getenv("MAX_IMAGE_DIMENSION", "1024"))
    if save_to_disk is None:
        save_to_disk = os.getenv("SAVE_UPLOADS", "true").strip().lower() in {"1", "true", "yes"}
    uploads_dir = Path(os.getenv("UPLOADS_DIR", "uploads"))

    with Image.open(BytesIO(validated.content)) as pil_img:
        oriented = ImageOps.exif_transpose(pil_img)
        rgb_img = _to_rgb_with_white_bg(oriented)
        rgb_array = np.array(rgb_img)

    # Convert RGB (Pillow) -> BGR (OpenCV) for resizing and JPEG encoding.
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    resized_bgr = _resize_preserving_aspect(bgr_array, max_dimension=max_dimension)
    processed_height, processed_width = resized_bgr.shape[:2]

    success, encoded = cv2.imencode(
        ".jpg",
        resized_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    if not success:
        raise RuntimeError(f"Failed to encode preprocessed {role} image as JPEG.")

    jpeg_bytes = encoded.tobytes()
    saved_path: Optional[str] = None

    if save_to_disk:
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_role = "person" if role == "person" else "garment"
        target_path = uploads_dir / f"{request_id}_{safe_role}.jpg"
        target_path.write_bytes(jpeg_bytes)
        saved_path = target_path.as_posix()

    metadata = ImageMetadata(
        original_filename=validated.filename,
        content_type="image/jpeg",
        original_format=validated.format,
        original_width=validated.width,
        original_height=validated.height,
        processed_width=processed_width,
        processed_height=processed_height,
        original_size_bytes=validated.size_bytes,
        processed_size_bytes=len(jpeg_bytes),
        saved_path=saved_path,
    )

    return ProcessedImage(
        content=jpeg_bytes,
        mime_type="image/jpeg",
        metadata=metadata,
    )
