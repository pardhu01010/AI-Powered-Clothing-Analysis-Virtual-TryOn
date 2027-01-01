"""Gemini image generation for the virtual try-on bonus flow."""

import os

from google import genai
from google.genai import types

from app.services.vision_service import VisionServiceError


class GeminiTryOnService:
    """Create a try-on preview from a person photo and a garment reference."""

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image").strip()
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise VisionServiceError(
                "GEMINI_API_KEY is not configured. Add it to your .env file and restart the server.",
                status_code=503,
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_try_on(
        self,
        person_bytes: bytes,
        garment_bytes: bytes,
        person_mime_type: str = "image/jpeg",
        garment_mime_type: str = "image/jpeg",
    ) -> tuple[bytes, str]:
        prompt = (
            "Create a realistic virtual try-on image. Image 1 is the person and must remain "
            "the subject. Image 2 is the garment reference. Dress the person in that garment, "
            "preserving the garment's color, cut, graphic, logo, and visible text as closely "
            "as possible. Keep the person's identity, face, pose, body shape, and background "
            "unchanged. Make the garment fit naturally with realistic folds and lighting. "
            "Return only the edited image."
        )

        try:
            response = self._get_client().models.generate_content(
                model=self.model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=person_bytes, mime_type=person_mime_type),
                    types.Part.from_bytes(data=garment_bytes, mime_type=garment_mime_type),
                ],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
        except VisionServiceError:
            raise
        except Exception as exc:
            raise VisionServiceError(
                f"Gemini virtual try-on request failed: {exc}",
                status_code=502,
            ) from exc

        for part in response.parts or []:
            if part.inline_data and part.inline_data.data:
                return part.inline_data.data, part.inline_data.mime_type or "image/png"

        raise VisionServiceError(
            "Gemini did not return a try-on image. Try another image pair or check model access.",
            status_code=502,
        )
