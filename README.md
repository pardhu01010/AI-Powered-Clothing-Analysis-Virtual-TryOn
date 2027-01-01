# AI Fashion Analyzer

Assignment 1 (Computer Vision & Virtual Try-On) core application built with **FastAPI**, **Pillow**, **OpenCV**, **Pydantic**, and **Google Gemini Vision** (`google-genai`).

The API accepts a person image and a garment image, validates and preprocesses both, runs a pretrained multimodal vision model on the garment image, and returns structured JSON garment attributes. The vision provider is decoupled (`BaseVisionProvider`) so **Qwen Vision** can be plugged in later.

The optional virtual try-on bonus uses a Gemini image generation model to return an edited preview image from a person photo and garment reference.

## Project Structure

```plaintext
.
├── app/
│   ├── main.py                  # FastAPI app, lifespan, middleware, health check
│   ├── routes/
│   │   └── analysis.py          # REST API endpoints (/api/v1/analyze, /api/v1/analyze/garment, /api/v1/try-on)
│   ├── services/
│   │   ├── image_processor.py   # EXIF orient, RGB composite, OpenCV resize & JPEG encode
│   │   ├── tryon_service.py     # Optional Gemini image generation for virtual try-on
│   │   └── vision_service.py    # Pluggable vision providers (Gemini + Qwen hook)
│   ├── schemas/
│   │   └── garment.py           # Pydantic response models
│   └── utils/
│       └── validators.py        # Extension, size, integrity, format & dimension checks
├── tests/
│   └── test_api.py              # Offline pytest suite with mocked vision provider
├── uploads/                     # Persisted preprocessed uploads (gitignored)
├── streamlit_app.py             # Streamlit frontend UI (calls the FastAPI backend)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup (Windows)

1. **Create and activate a virtual environment**

   PowerShell:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   CMD:
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Edit `.env` (or copy from `.env.example`) and add your Google Gemini API key:
   ```env
   VISION_PROVIDER=gemini
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_IMAGE_MODEL=gemini-3.1-flash-image
   GEMINI_IMAGE_MODEL=gemini-3.1-flash-image
   ```

   Never commit `.env` to Git (it is already listed in `.gitignore`).

## Run the Server

```powershell
uvicorn app.main:app --reload
```

- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## Run the Streamlit UI

In a **second terminal** (with the same virtual environment activated while FastAPI is running):

```powershell
streamlit run streamlit_app.py
```

This opens a visual UI where you can upload `person_image` and `garment_image`, check backend health, switch between Full Analysis, Garment Only, and Virtual Try-On modes, and download analysis JSON or the generated try-on preview.

## API Endpoints

### `POST /api/v1/analyze`
Accepts multipart form-data with:
- `person_image` (JPEG, PNG, or WebP)
- `garment_image` (JPEG, PNG, or WebP)

Validates and preprocesses both images, saves them to `uploads/` (when `SAVE_UPLOADS=true`) using unique UUID filenames, analyzes `garment_image`, and returns metadata plus the 9 extracted attributes.

### `POST /api/v1/analyze/garment`
Accepts only `garment_image` and returns a structured JSON object containing the garment attributes, separate logo and text detection, visual uncertainty framing, per-attribute confidence, and visual evidence:

```json
{
  "category": "T-shirt",
  "primary_color": "Black",
  "secondary_color": "White",
  "fabric": "Likely cotton-like knit (visual estimate)",
  "pattern": "Graphic print",
  "sleeve_type": "Short sleeve",
  "neckline": "Crew neck",
  "length": "Hip length",
  "logo_or_text": "Logo and text detected",
  "logo_detected": true,
  "logo_description": "Abstract white geometric mark on center chest",
  "text_detected": true,
  "detected_text": "URBAN STUDIO",
  "confidence": {
    "overall": "high",
    "category": "high",
    "colors": "high",
    "fabric": "medium",
    "pattern": "high",
    "sleeve_type": "high",
    "neckline": "high",
    "length": "medium",
    "logo_and_text": "high"
  },
  "evidence": {
    "fabric": "Matte surface and ribbed collar suggest cotton-like knit; exact fiber blend cannot be confirmed visually.",
    "pattern": "Crisp white graphic and typography printed on the front chest.",
    "length": "Estimated as hip length from flat-lay aspect ratio without a wearer.",
    "logo_and_text": "Uppercase text 'URBAN STUDIO' appears below an abstract geometric emblem."
  }
}
```

Pattern classification explicitly checks for `Solid`, `Striped`, `Plaid`, `Checkered`, `Floral`, `Polka dot`, `Graphic print`, `Color block`, `Embroidered`, `Woven`, `Jacquard`, `Textured knit`, `Herringbone`, and `Tie-dye`.

### `POST /api/v1/try-on`
Accepts multipart form-data with `person_image` and `garment_image`. Returns the generated try-on preview as an image response. Configure `GEMINI_IMAGE_MODEL` (default: `gemini-3.1-flash-image`) and make sure the API key has access to image generation. Image generation can take longer than garment analysis.

## Run Tests & Error Handling Checks

```powershell
pytest -v
```

The automated offline suite covers valid flows and explicit error handling:

| Scenario | Expected HTTP Status | Verified By |
| --- | --- | --- |
| Empty file (`0` bytes) | `400` | `test_rejects_empty_file` |
| Unsupported extension (`.txt`) | `400` | `test_rejects_unsupported_extension` |
| Corrupt/spoofed image (`fake.jpg`) | `400` | `test_rejects_corrupt_image` |
| Image smaller than `200×200` px | `400` | `test_rejects_small_image` |
| File exceeding `MAX_FILE_SIZE_MB` | `413` | `test_rejects_oversized_file` |
| Missing `GEMINI_API_KEY` | `503` | `test_missing_api_key_returns_503` |
| Transient Gemini `503 UNAVAILABLE` | Retry, then `200` or `503` | `test_gemini_retries_transient_503_then_succeeds`, `test_gemini_exhausts_retries_and_raises_503` |
| Permanent Gemini error (`400`) | `502` (no retry) | `test_gemini_does_not_retry_permanent_error` |
| Malformed non-schema model output | `502` | `test_gemini_rejects_malformed_json_output` |
| Unimplemented provider (`qwen`) | `501` | `test_qwen_provider_returns_501` |
| Unsupported `VISION_PROVIDER` | `500` | `test_unsupported_provider_returns_500` |

## Validation & Preprocessing Defaults

| Setting | Default | Description |
| --- | --- | --- |
| `MAX_FILE_SIZE_MB` | `10` | Max upload size per image |
| `MIN_IMAGE_WIDTH` | `200` | Minimum allowed width in pixels |
| `MIN_IMAGE_HEIGHT` | `200` | Minimum allowed height in pixels |
| `MAX_IMAGE_DIMENSION` | `1024` | Longest edge after aspect-ratio-preserving resize |
| `SAVE_UPLOADS` | `true` | Persist preprocessed images to `uploads/` |
| `UPLOADS_DIR` | `uploads` | Output directory for saved images |

Supported formats: `JPEG`, `PNG`, `WEBP` (verified by decoding, not just file extension). Transparent images are composited onto a white background before JPEG encoding.

## Configurable Model Providers

| Variable | Default | Purpose |
| --- | --- | --- |
| `VISION_PROVIDER` | `gemini` | Active vision provider (`gemini` or `qwen`) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model used for garment analysis |
| `GEMINI_IMAGE_MODEL` | `gemini-3.1-flash-image` | Model used for `/api/v1/try-on` |
| `GEMINI_MAX_RETRIES` | `3` | Retry attempts for transient `429`/`500`/`503`/`504` errors |
| `GEMINI_RETRY_DELAY_SECONDS` | `1.5` | Base linear backoff delay between retries |
| `QWEN_MODEL` | `Qwen/Qwen2.5-VL-7B-Instruct` | Target model when implementing `QwenVisionProvider` |

To swap in Qwen Vision later, implement `QwenVisionProvider.analyze_garment` in `app/services/vision_service.py` and set `VISION_PROVIDER=qwen`.
