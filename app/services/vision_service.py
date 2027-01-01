"""Decoupled vision analysis service supporting pluggable multimodal providers."""

from abc import ABC, abstractmethod
import os
import time

from google import genai
from google.genai import types
from pydantic import ValidationError

from app.schemas.garment import GarmentAttributes

GARMENT_ANALYSIS_PROMPT = """\
Analyze the primary garment shown in this image carefully and extract its visual attributes.

Guidelines:
- category: Specific clothing type (e.g., "T-shirt", "Button-down shirt", "Hoodie", "Dress", "Jeans", "Jacket", "Sweater", "Skirt", "Kurta").
- primary_color: Dominant visible color of the garment (e.g., "Black", "Navy blue", "White", "Red").
- secondary_color: Second most prominent color, or null if the garment is solid-colored.
- fabric: Frame apparent fabric/texture as a visual estimate with uncertainty (e.g., "Likely cotton-like knit (visual estimate)", "Denim-like twill", "Possibly fleece", "Possibly silk-like"). Do NOT state exact fiber percentages as fact.
- pattern: Visual pattern classification. Explicitly check for: "Solid", "Striped", "Plaid", "Checkered", "Floral", "Polka dot", "Graphic print", "Color block", "Embroidered" (raised/stitched motifs), "Woven" (visible interlaced weave, jacquard, herringbone, or tweed texture), "Textured knit", or "Tie-dye".
- sleeve_type: Sleeve style (e.g., "Sleeveless", "Cap sleeve", "Short sleeve", "Half sleeve", "Three-quarter sleeve", "Full sleeve", "Not applicable").
- neckline: Neckline shape (e.g., "Round neck", "Crew neck", "V-neck", "Collared", "Mandarin collar", "Turtleneck", "Hooded", "Off-shoulder", "Not applicable").
- length: Apparent garment length (e.g., "Cropped", "Waist length", "Hip length", "Thigh length", "Knee length", "Midi", "Full length").
- logo_or_text: Concise combined summary ("None detected", "Logo detected", "Text detected", or "Logo and text detected").
- logo_detected / logo_description: Detect logos, emblems, and graphic marks separately from text. Set logo_description to null if no logo is visible.
- text_detected / detected_text: Detect visible text/typography separately from logos. Transcribe exact legible text, or set detected_text to null if no text is visible.
- confidence: Provide honest visual confidence ratings ("low", "medium", or "high") per attribute group and overall. Use "low" or "medium" for fabric when fiber content cannot be confirmed visually, and for length on flat-lay photos without body scale.
- evidence: Provide short, concrete visual evidence and uncertainty notes for fabric, pattern, length, and logo_and_text.

Base your answers strictly on what is visually observable in the garment image.
"""


def _gemini_response_schema() -> dict[str, object]:
    """Build a Gemini-compatible JSON schema from the Pydantic model.

    Dereferences Pydantic ``$defs``/``$ref`` pointers and removes unsupported
    JSON Schema annotations (such as ``examples``) so the Gemini SDK's strict
    ``types.Schema`` validator accepts nested models cleanly.
    """
    raw_schema = GarmentAttributes.model_json_schema()
    defs = raw_schema.get("$defs", {})

    def normalize(value: object) -> object:
        if isinstance(value, dict):
            if "$ref" in value and isinstance(value["$ref"], str):
                ref_name = value["$ref"].rsplit("/", 1)[-1]
                target = defs.get(ref_name, {})
                merged = {**target, **{k: v for k, v in value.items() if k != "$ref"}}
                return normalize(merged)
            return {
                key: normalize(item)
                for key, item in value.items()
                if key not in {"examples", "$defs", "title"}
            }
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    return normalize(raw_schema)  # type: ignore[return-value]


class VisionServiceError(Exception):
    """Raised when the vision model provider cannot complete analysis."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class BaseVisionProvider(ABC):
    """Abstract interface so Gemini can be swapped with Qwen Vision or other models."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the provider has the required configuration/credentials."""

    @abstractmethod
    def analyze_garment(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> GarmentAttributes:
        """Analyze a garment image and return validated structured attributes."""


TRANSIENT_HTTP_CODES = {429, 500, 503, 504}


def _is_transient_error(exc: Exception) -> bool:
    """Return True for temporary upstream capacity, rate-limit, or timeout errors."""
    code = getattr(exc, "code", None)
    if code in TRANSIENT_HTTP_CODES:
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503 UNAVAILABLE", "429 RESOURCE_EXHAUSTED", "504 DEADLINE_EXCEEDED", "HIGH DEMAND")
    )


class GeminiVisionProvider(BaseVisionProvider):
    """Garment attribute extraction powered by Google Gemini Vision."""

    provider_name = "gemini"

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model_name = (model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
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

    def analyze_garment(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> GarmentAttributes:
        client = self._get_client()

        last_exc: Exception | None = None
        response = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        GARMENT_ANALYSIS_PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_gemini_response_schema(),
                        temperature=0.1,
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                if _is_transient_error(exc) and attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                    continue
                if _is_transient_error(exc):
                    raise VisionServiceError(
                        f"Gemini model '{self.model_name}' is temporarily busy or rate-limited "
                        f"after {attempt} attempts. Please try again in a few seconds.",
                        status_code=503,
                    ) from exc
                raise VisionServiceError(
                    f"Gemini Vision request failed: {exc}",
                    status_code=502,
                ) from exc

        if response is None:
            raise VisionServiceError(
                f"Gemini Vision request failed: {last_exc}",
                status_code=502,
            )

        if isinstance(response.parsed, GarmentAttributes):
            return response.parsed

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise VisionServiceError(
                "Gemini Vision returned an empty response.",
                status_code=502,
            )

        try:
            return GarmentAttributes.model_validate_json(raw_text)
        except ValidationError as exc:
            raise VisionServiceError(
                f"Gemini Vision output did not match the garment schema: {exc}",
                status_code=502,
            ) from exc


class QwenVisionProvider(BaseVisionProvider):
    """Placeholder provider for future Qwen Vision integration."""

    provider_name = "qwen"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or os.getenv("QWEN_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")).strip()

    def is_configured(self) -> bool:
        return False

    def analyze_garment(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> GarmentAttributes:
        raise NotImplementedError(
            "QwenVisionProvider is not implemented yet. Set VISION_PROVIDER=gemini in .env."
        )


def get_vision_provider() -> BaseVisionProvider:
    """Instantiate the configured vision provider."""
    provider = os.getenv("VISION_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return GeminiVisionProvider()
    if provider == "qwen":
        return QwenVisionProvider()
    raise VisionServiceError(
        f"Unsupported VISION_PROVIDER '{provider}'. Supported values: 'gemini', 'qwen'.",
        status_code=500,
    )
