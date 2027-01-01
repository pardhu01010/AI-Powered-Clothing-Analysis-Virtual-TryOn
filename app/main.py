"""FastAPI application entry point for AI Fashion Analyzer."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load .env before importing modules that may inspect environment configuration.
load_dotenv()

from app.routes.analysis import router as analysis_router  # noqa: E402
from app.schemas.garment import HealthResponse  # noqa: E402
from app.services.vision_service import (  # noqa: E402
    BaseVisionProvider,
    VisionServiceError,
    get_vision_provider,
)
from app.utils.validators import ImageValidationError  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure runtime directories exist on startup."""
    uploads_dir = Path(os.getenv("UPLOADS_DIR", "uploads"))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="AI Fashion Analyzer",
    description=(
        "Computer Vision API for validating person & garment images and extracting "
        "structured garment attributes using a pluggable multimodal vision model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Restrict origins before deploying outside local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ImageValidationError)
async def image_validation_exception_handler(
    _request: Request,
    exc: ImageValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message},
    )


@app.exception_handler(VisionServiceError)
async def vision_service_exception_handler(
    _request: Request,
    exc: VisionServiceError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message},
    )


@app.exception_handler(NotImplementedError)
async def not_implemented_exception_handler(
    _request: Request,
    exc: NotImplementedError,
) -> JSONResponse:
    return JSONResponse(
        status_code=501,
        content={"detail": str(exc)},
    )


@app.get("/", tags=["General"], summary="API welcome")
async def root() -> dict[str, str]:
    return {
        "name": "AI Fashion Analyzer",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"], summary="Health check")
async def health_check(
    vision_provider: BaseVisionProvider = Depends(get_vision_provider),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        provider=vision_provider.provider_name,
        model=vision_provider.model_name,
        api_key_configured=vision_provider.is_configured(),
    )


app.include_router(analysis_router)
