"""REST API endpoints for fashion garment analysis."""

from uuid import uuid4

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from app.schemas.garment import GarmentAnalysisResponse, GarmentAttributes
from app.services.image_processor import preprocess_image
from app.services.tryon_service import GeminiTryOnService
from app.services.vision_service import BaseVisionProvider, get_vision_provider
from app.utils.validators import validate_image_upload

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


@router.post(
    "/try-on",
    summary="Generate a virtual try-on preview",
    description=(
        "Validates a person photo and garment reference, then returns a generated "
        "try-on image. Requires access to the configured Gemini image model."
    ),
    responses={200: {"content": {"image/png": {}}}},
)
async def virtual_try_on(
    person_image: UploadFile = File(..., description="Photograph of the person."),
    garment_image: UploadFile = File(..., description="Photograph of the garment to try on."),
) -> Response:
    validated_person = await validate_image_upload(person_image, field_name="person_image")
    validated_garment = await validate_image_upload(garment_image, field_name="garment_image")

    processed_person = await run_in_threadpool(
        preprocess_image, validated_person, uuid4().hex, "person", False
    )
    processed_garment = await run_in_threadpool(
        preprocess_image, validated_garment, uuid4().hex, "garment", False
    )

    generated_bytes, generated_mime_type = await run_in_threadpool(
        GeminiTryOnService().generate_try_on,
        processed_person.content,
        processed_garment.content,
        processed_person.mime_type,
        processed_garment.mime_type,
    )
    return Response(content=generated_bytes, media_type=generated_mime_type)


@router.post(
    "/analyze",
    response_model=GarmentAnalysisResponse,
    summary="Analyze garment with person and garment images",
    description=(
        "Validates and preprocesses both images, stores them under `uploads/` when enabled, "
        "and extracts structured garment attributes from `garment_image`. Use `/try-on` "
        "to generate an image preview."
    ),
)
async def analyze_fashion_images(
    person_image: UploadFile = File(..., description="Photograph of the person (JPEG, PNG, or WebP)."),
    garment_image: UploadFile = File(..., description="Photograph of the garment (JPEG, PNG, or WebP)."),
    vision_provider: BaseVisionProvider = Depends(get_vision_provider),
) -> GarmentAnalysisResponse:
    request_id = uuid4().hex

    validated_person = await validate_image_upload(person_image, field_name="person_image")
    validated_garment = await validate_image_upload(garment_image, field_name="garment_image")

    processed_person = await run_in_threadpool(
        preprocess_image,
        validated_person,
        request_id,
        "person",
    )
    processed_garment = await run_in_threadpool(
        preprocess_image,
        validated_garment,
        request_id,
        "garment",
    )

    attributes = await run_in_threadpool(
        vision_provider.analyze_garment,
        processed_garment.content,
        processed_garment.mime_type,
    )

    return GarmentAnalysisResponse(
        request_id=request_id,
        analysis=attributes,
        person_image=processed_person.metadata,
        garment_image=processed_garment.metadata,
        provider=vision_provider.provider_name,
        model=vision_provider.model_name,
    )


@router.post(
    "/analyze/garment",
    response_model=GarmentAttributes,
    summary="Analyze garment image only (flat JSON)",
    description=(
        "Validates and preprocesses `garment_image` and returns only the extracted "
        "9 garment attributes as a flat JSON object."
    ),
)
async def analyze_garment_only(
    garment_image: UploadFile = File(..., description="Photograph of the garment (JPEG, PNG, or WebP)."),
    vision_provider: BaseVisionProvider = Depends(get_vision_provider),
) -> GarmentAttributes:
    request_id = uuid4().hex

    validated_garment = await validate_image_upload(garment_image, field_name="garment_image")
    processed_garment = await run_in_threadpool(
        preprocess_image,
        validated_garment,
        request_id,
        "garment",
        False,
    )

    return await run_in_threadpool(
        vision_provider.analyze_garment,
        processed_garment.content,
        processed_garment.mime_type,
    )
