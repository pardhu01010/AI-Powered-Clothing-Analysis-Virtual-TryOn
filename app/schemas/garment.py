"""Pydantic schemas for garment attribute extraction and API responses."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["low", "medium", "high"]


class AttributeConfidence(BaseModel):
    """Estimated visual confidence for extracted garment attributes."""

    overall: ConfidenceLevel = Field(
        ...,
        description="Overall confidence in the garment analysis ('low', 'medium', or 'high').",
    )
    category: ConfidenceLevel = Field(..., description="Confidence in garment category.")
    colors: ConfidenceLevel = Field(..., description="Confidence in primary and secondary colors.")
    fabric: ConfidenceLevel = Field(
        ...,
        description=(
            "Confidence in apparent fabric/texture. Prefer 'low' or 'medium' when exact fiber "
            "composition cannot be verified visually from a photograph."
        ),
    )
    pattern: ConfidenceLevel = Field(..., description="Confidence in pattern classification.")
    sleeve_type: ConfidenceLevel = Field(..., description="Confidence in sleeve type.")
    neckline: ConfidenceLevel = Field(..., description="Confidence in neckline shape.")
    length: ConfidenceLevel = Field(
        ...,
        description="Confidence in garment length (often 'medium' for flat-lay images without a person).",
    )
    logo_and_text: ConfidenceLevel = Field(..., description="Confidence in logo and text detection.")


class AttributeEvidence(BaseModel):
    """Short visual reasoning and uncertainty notes supporting the extracted attributes."""

    fabric: str = Field(
        ...,
        description=(
            "Visual cues supporting the fabric estimate plus explicit uncertainty "
            "(e.g., matte knit texture and ribbed collar suggest cotton-like fabric; "
            "exact fiber blend cannot be confirmed visually)."
        ),
    )
    pattern: str = Field(
        ...,
        description=(
            "Visual cues identifying the pattern (e.g., printed graphic, raised stitching for "
            "embroidery, or interlaced yarn structure for woven fabric)."
        ),
    )
    length: str = Field(
        ...,
        description=(
            "Visual cues used to estimate garment length, noting if judged from flat-lay "
            "proportions rather than worn on a body."
        ),
    )
    logo_and_text: str = Field(
        ...,
        description="Location and visual appearance of any logo or text, or confirmation that none is visible.",
    )


class GarmentAttributes(BaseModel):
    """Structured garment attributes extracted by the vision model."""

    category: str = Field(
        ...,
        description="Type of garment (e.g., T-shirt, Shirt, Hoodie, Dress, Jeans, Jacket, Sweater, Kurta).",
    )
    primary_color: str = Field(
        ...,
        description="Dominant visible color of the garment (e.g., Black, White, Navy blue).",
    )
    secondary_color: Optional[str] = Field(
        default=None,
        description="Second most prominent color (e.g., White), or null if the garment is solid-colored.",
    )
    fabric: str = Field(
        ...,
        description=(
            "Apparent fabric or texture framed as a visual estimate with uncertainty "
            "(e.g., 'Likely cotton-like knit (visual estimate)', 'Denim-like twill', "
            "'Possibly silk-like or satin-finish'). Avoid claiming exact fiber percentage."
        ),
    )
    pattern: str = Field(
        ...,
        description=(
            "Visual pattern classification. Consider: Solid, Striped, Plaid, Checkered, Floral, "
            "Polka dot, Graphic print, Color block, Embroidered, Woven, Jacquard, Textured knit, "
            "Herringbone, Tie-dye, or another accurate term."
        ),
    )
    sleeve_type: str = Field(
        ...,
        description="Sleeve style (e.g., Sleeveless, Cap sleeve, Short sleeve, Half sleeve, Three-quarter sleeve, Full sleeve, Not applicable).",
    )
    neckline: str = Field(
        ...,
        description="Neckline shape (e.g., Round neck, Crew neck, V-neck, Collared, Mandarin collar, Turtleneck, Hooded, Not applicable).",
    )
    length: str = Field(
        ...,
        description="Apparent garment length (e.g., Cropped, Waist length, Hip length, Thigh length, Knee length, Midi, Full length).",
    )
    logo_or_text: str = Field(
        ...,
        description=(
            "Concise summary of logo/text presence (e.g., 'None detected', 'Logo detected', "
            "'Text detected', or 'Logo and text detected')."
        ),
    )
    logo_detected: bool = Field(
        ...,
        description="True if a brand mark, emblem, icon, or graphic logo is visible on the garment.",
    )
    logo_description: Optional[str] = Field(
        default=None,
        description="Brief visual description and placement of detected logo, or null if no logo is visible.",
    )
    text_detected: bool = Field(
        ...,
        description="True if legible or clearly visible text/typography appears on the garment.",
    )
    detected_text: Optional[str] = Field(
        default=None,
        description="Exact visible text if legible (or brief note if partially obscured), or null if no text is visible.",
    )
    confidence: AttributeConfidence = Field(
        ...,
        description="Per-attribute visual confidence ratings ('low', 'medium', or 'high').",
    )
    evidence: AttributeEvidence = Field(
        ...,
        description="Concise visual evidence and uncertainty notes grounding key attributes.",
    )


class ImageMetadata(BaseModel):
    """Metadata describing a validated and preprocessed image."""

    original_filename: Optional[str] = Field(
        default=None,
        description="Original uploaded filename (sanitized for display only).",
    )
    content_type: str = Field(..., description="MIME type of the preprocessed image.")
    original_format: str = Field(..., description="Detected image format prior to preprocessing.")
    original_width: int = Field(..., ge=1, description="Original image width in pixels.")
    original_height: int = Field(..., ge=1, description="Original image height in pixels.")
    processed_width: int = Field(..., ge=1, description="Preprocessed image width in pixels.")
    processed_height: int = Field(..., ge=1, description="Preprocessed image height in pixels.")
    original_size_bytes: int = Field(..., ge=1, description="Uploaded file size in bytes.")
    processed_size_bytes: int = Field(..., ge=1, description="Preprocessed JPEG size in bytes.")
    saved_path: Optional[str] = Field(
        default=None,
        description="Relative path where the preprocessed image is stored, if saving is enabled.",
    )


class GarmentAnalysisResponse(BaseModel):
    """Full API response for analyzing a garment alongside a person image."""

    request_id: str = Field(..., description="Unique identifier for this analysis request.")
    analysis: GarmentAttributes = Field(..., description="Extracted garment attributes.")
    person_image: ImageMetadata = Field(..., description="Validated person image metadata.")
    garment_image: ImageMetadata = Field(..., description="Validated garment image metadata.")
    provider: str = Field(..., description="Vision model provider used (e.g., gemini).")
    model: str = Field(..., description="Model identifier used for garment analysis.")


class HealthResponse(BaseModel):
    """Service health check response."""

    status: str = Field(..., examples=["ok"])
    provider: str = Field(..., examples=["gemini"])
    model: str = Field(..., examples=["gemini-3.5-flash-lite"])
    api_key_configured: bool = Field(..., description="Whether the active provider API key is set.")
