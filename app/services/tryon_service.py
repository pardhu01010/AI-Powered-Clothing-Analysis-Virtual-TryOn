"""Pluggable virtual try-on providers (Gemini image generation and remote Colab IDM-VTON)."""

from abc import ABC, abstractmethod
import os
import time

from google import genai
from google.genai import types
import httpx

from app.services.vision_service import VisionServiceError, _is_transient_error


class BaseTryOnProvider(ABC):
    """Abstract interface for virtual try-on providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials or remote URL are configured."""

    @abstractmethod
    def generate_try_on(
        self,
        person_bytes: bytes,
        garment_bytes: bytes,
        person_mime_type: str = "image/jpeg",
        garment_mime_type: str = "image/jpeg",
        garment_description: str = "",
        auto_crop: bool = False,
        denoise_steps: int = 30,
        seed: int = 42,
    ) -> tuple[bytes, str]:
        """Generate a virtual try-on image and return (image_bytes, mime_type)."""


class GeminiTryOnService(BaseTryOnProvider):
    """Create a try-on preview using Gemini image generation."""

    provider_name = "gemini"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image").strip()
        self.max_retries = max(1, int(os.getenv("GEMINI_MAX_RETRIES", "3")))
        self.retry_delay = max(0.5, float(os.getenv("GEMINI_RETRY_DELAY_SECONDS", "1.5")))
        self._client: genai.Client | None = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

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
        garment_description: str = "",
        auto_crop: bool = False,
        denoise_steps: int = 30,
        seed: int = 42,
    ) -> tuple[bytes, str]:
        extra_detail = f" Garment description: {garment_description.strip()}." if garment_description.strip() else ""
        prompt = (
            "Create a realistic virtual try-on image. Image 1 is the person and must remain "
            "the subject. Image 2 is the garment reference. Dress the person in that garment, "
            "preserving the garment's color, cut, graphic, logo, and visible text as closely "
            "as possible. Keep the person's identity, face, pose, body shape, and background "
            "unchanged. Make the garment fit naturally with realistic folds and lighting. "
            f"Return only the edited image.{extra_detail}"
        )

        client = self._get_client()
        response = None
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[
                        prompt,
                        types.Part.from_bytes(data=person_bytes, mime_type=person_mime_type),
                        types.Part.from_bytes(data=garment_bytes, mime_type=garment_mime_type),
                    ],
                    config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                )
                break
            except Exception as exc:
                last_exc = exc
                if _is_transient_error(exc) and attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                    continue
                if _is_transient_error(exc):
                    raise VisionServiceError(
                        f"Gemini image model '{self.model_name}' is temporarily busy or rate-limited "
                        f"after {attempt} attempts. Please try again in a few seconds.",
                        status_code=503,
                    ) from exc
                raise VisionServiceError(
                    f"Gemini virtual try-on request failed: {exc}",
                    status_code=502,
                ) from exc

        if response is None:
            raise VisionServiceError(
                f"Gemini virtual try-on request failed: {last_exc}",
                status_code=502,
            )

        for part in response.parts or []:
            if part.inline_data and part.inline_data.data:
                return part.inline_data.data, part.inline_data.mime_type or "image/png"

        raise VisionServiceError(
            "Gemini did not return a try-on image. Try another image pair or check model access.",
            status_code=502,
        )


class ColabIDMVTONService(BaseTryOnProvider):
    """Delegate IDM-VTON inference to a remote Google Colab FastAPI tunnel."""

    provider_name = "colab_idm_vton"
    model_name = "yisol/IDM-VTON (Colab)"

    def __init__(self, base_url: str | None = None, timeout_seconds: float | None = None) -> None:
        raw_url = base_url if base_url is not None else os.getenv("COLAB_TRYON_URL", "")
        self.base_url = raw_url.strip().rstrip("/")
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("COLAB_TRYON_TIMEOUT_SECONDS", "180"))
        )

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def generate_try_on(
        self,
        person_bytes: bytes,
        garment_bytes: bytes,
        person_mime_type: str = "image/jpeg",
        garment_mime_type: str = "image/jpeg",
        garment_description: str = "",
        auto_crop: bool = False,
        denoise_steps: int = 30,
        seed: int = 42,
    ) -> tuple[bytes, str]:
        if not self.base_url:
            raise VisionServiceError(
                "COLAB_TRYON_URL is not configured. Run notebooks/IDM_VTON_Colab_Server.ipynb "
                "on Google Colab, copy the printed trycloudflare URL into .env, and restart the server.",
                status_code=503,
            )

        endpoint = f"{self.base_url}/try-on"
        files = {
            "person_image": ("person.jpg", person_bytes, person_mime_type),
            "garment_image": ("garment.jpg", garment_bytes, garment_mime_type),
        }
        data = {
            "garment_des": garment_description.strip() or "a garment",
            "auto_crop": str(bool(auto_crop)).lower(),
            "denoise_steps": str(max(10, min(50, int(denoise_steps)))),
            "seed": str(int(seed)),
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(endpoint, files=files, data=data)
        except httpx.TimeoutException as exc:
            raise VisionServiceError(
                f"Colab IDM-VTON server timed out after {int(self.timeout_seconds)} seconds. "
                "Try fewer denoise steps (e.g., 20) or check the Colab tab.",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise VisionServiceError(
                f"Could not reach Colab IDM-VTON server at '{self.base_url}'. "
                "Make sure the Colab notebook is still running and the tunnel URL is up to date. "
                f"({exc})",
                status_code=503,
            ) from exc

        if response.status_code != 200:
            detail = response.text
            try:
                payload = response.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except Exception:
                pass
            raise VisionServiceError(
                f"Colab IDM-VTON error ({response.status_code}): {detail}",
                status_code=502,
            )

        content_type = response.headers.get("content-type", "image/png").split(";")[0].strip()
        if not response.content:
            raise VisionServiceError(
                "Colab IDM-VTON returned an empty image response.",
                status_code=502,
            )
        return response.content, content_type


def get_tryon_provider() -> BaseTryOnProvider:
    """Instantiate the configured virtual try-on provider."""
    provider = os.getenv("TRYON_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return GeminiTryOnService()
    if provider in {"colab_idm_vton", "idm_vton", "colab"}:
        return ColabIDMVTONService()
    raise VisionServiceError(
        f"Unsupported TRYON_PROVIDER '{provider}'. Supported values: 'gemini', 'colab_idm_vton'.",
        status_code=500,
    )
