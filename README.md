# AI Fashion Analyzer & Virtual Try-On

A Python web app built with **FastAPI**, **Streamlit**, **Google Gemini Vision**, and **IDM-VTON** (running free on **Kaggle NoteBook**).

Upload a photo of a **person** and a photo of a **clothing item** to:
1. Automatically check and clean up both images.
2. Analyze the garment and return structured JSON details (category, colors, fabric estimate, pattern, sleeves, neckline, length, separate logo/text detection, confidence, and visual evidence).
3. Generate a realistic **virtual try-on preview** showing the person wearing that clothing item — with **zero large models downloaded to your laptop**.

---

## Live Screenshots

### 1. App Home & Live Health Check
The Streamlit UI connects to the FastAPI backend and shows live status for both **Gemini Vision** (garment analysis) and **IDM-VTON on Kaggle NoteBook** (virtual try-on).

![AI Fashion Analyzer Home Dashboard](docs/1.png)

### 2. Full Analysis Mode (Person + Garment)
Upload both a person photo and a garment photo. Both images are validated, resized, and saved safely under `uploads/` for reuse.

![Full Analysis Uploaded Images](docs/2.png)

![Full Analysis Extracted Attributes, Confidence, Logo/Text Detection, and Evidence](docs/3.png)

### 3. Garment Only Mode (Flat JSON Output)
Useful when you only want to analyze a clothing image quickly. Here the model separates the **stylized collar logo** from the **readable text (`judy`)** and explains its fabric estimate with honest uncertainty.

![Garment Only Analysis Results](docs/5.png) ![Garment Only Analysis Results](docs/6.png)



### 4. Virtual Try-On Bonus (IDM-VTON on Free Kaggle Tesla T4 GPU)

#### Example A: Black Graphic T-Shirt
| Input Pair | IDM-VTON Try-On Preview |
| --- | --- |
| ![T-shirt Try-On Inputs](docs/7.png) | ![T-shirt Try-On Output](docs/8.png) |
|                                      |                                      |

#### Example B: Teal Collared Jacket
| Input Pair | IDM-VTON Try-On Preview |
| --- | --- |
| ![Jacket Try-On Inputs](docs/9.png) | ![Jacket Try-On Output](docs/10.png) |
|                                     |                                      |

> **Honest observation:** Virtual try-on works best with clean, straight-on flat-lay garment photos and a filled-in **Garment Description** (for example, `"black short sleeve crew neck cotton t-shirt with white geometric graphic and URBAN STUDIO text"`). In the runs above, leaving the description box empty caused the model to soften the chest graphic on the T-shirt and slightly mute the teal color on the angled jacket photo.

---

## How Everything Works (In Simple Words)

```mermaid
flowchart LR
    U[User in Streamlit UI] --> API[FastAPI Backend]
    API --> V[Image Validation\nPillow]
    V --> P[Image Preprocessing\nPillow + OpenCV]
    P --> G[Gemini Vision\nAttribute Extraction]
    G --> J[Structured JSON\nPydantic]
    P --> T[Remote IDM-VTON\nKaggle Tesla T4 GPU]
    T --> OUT[Try-On Preview Image]
```

### 1. How the App Was Built
- **Backend (`FastAPI` + `Uvicorn`):** Receives uploaded images, runs validation and preprocessing, calls the AI models, and returns clean JSON or PNG images.
- **Data Validation (`Pydantic`):** Guarantees every analysis response always contains the exact fields we expect (no missing or malformed keys).
- **Frontend (`Streamlit`):** A simple visual web UI where users can switch between **Full Analysis**, **Garment Only**, and **Virtual Try-On**, check API health, inspect results, and download JSON or images.
- **Clean Provider Design:** Both the vision analyzer (`VISION_PROVIDER`) and the try-on engine (`TRYON_PROVIDER`) are separated behind abstract interfaces, so swapping models (for example, Gemini → Qwen Vision, or Kaggle IDM-VTON → Gemini image generation) only requires changing `.env`.

### 2. Image Validation & Processing (`validators.py` + `image_processor.py`)
Before sending any photo to an AI model, every uploaded image goes through simple safety and quality checks:
1. **Extension & size check:** Accepts only `.jpg`, `.jpeg`, `.png`, and `.webp` files up to **10 MB** (rejects empty or oversized files).
2. **Real image decoding (`Pillow`):** Opens and decodes the file twice to catch fake/corrupted files (such as a `.txt` renamed to `.jpg`) and blocks decompression bombs.
3. **Dimension check:** Requires images to be at least **200 × 200 px** and at most **10,000 × 10,000 px**.
4. **Auto-rotation (`Pillow`):** Fixes sideways phone photos using EXIF orientation tags.
5. **Transparency cleanup (`Pillow`):** Places transparent PNG/WebP cutouts onto a clean white background so dark clothing does not turn black.
6. **Resize & compress (`OpenCV`):** Shrinks large photos so the longest side is at most **1,024 px** (keeping the original aspect ratio) and encodes as a clean quality-92 JPEG. For example, an `864 × 1152` photo (`474 KB`) becomes `768 × 1024` (`93 KB`) — faster to send and cheaper to process.
7. **Safe storage:** In Full Analysis mode, preprocessed files are saved under `uploads/` using random UUID names (never trusting the user's filename).

### 3. AI Models Used
| Task | Model | Why We Used It |
| --- | --- | --- |
| **Garment Analysis** | **Google Gemini Vision** (`gemini-3.5-flash-lite`) | Understands clothing directly without training a custom dataset. Uses structured JSON output, low temperature (`0.1`), and automatic retry with backoff for temporary `429`/`503` spikes. Decoupled so **Qwen Vision** (`Qwen/Qwen2.5-VL-7B-Instruct`) can be plugged in later. |
| **Virtual Try-On (Primary)** | **IDM-VTON** (`yisol/IDM-VTON`) on **Kaggle Tesla T4 GPU** | Open-source diffusion model designed specifically for virtual try-on (includes built-in DensePose, OpenPose, and human parsing). Runs remotely on Kaggle's free **~30 GB RAM + GPU** via a temporary Cloudflare Tunnel (`cloudflared`), so **nothing is downloaded to the laptop**. |
| **Virtual Try-On (Fallback)** | **Gemini Image Generation** (`gemini-3.1-flash-image`) | Optional built-in fallback when Kaggle is offline (`TRYON_PROVIDER=gemini`). |

> **Why Kaggle instead of free Google Colab?** IDM-VTON loads **two** large SDXL UNets plus text/image encoders. Free Google Colab (~12.7 GB CPU RAM) killed the server with an out-of-memory error (`exit code -9`). Kaggle's free tier gives **~30 GB CPU RAM + Tesla T4 GPU**. To fit comfortably inside the T4's 15 GB VRAM, the notebook keeps `unet`, `unet_encoder`, and `vae` on GPU (~10.3 GB) and uses `accelerate.cpu_offload` to swap the three one-shot encoders (~3 GB) into Kaggle's 30 GB CPU RAM, alongside attention slicing, VAE slicing/tiling, and `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`.

### 4. What the Garment Analyzer Extracts
Instead of just returning bare labels, the JSON includes:
- **Core attributes:** `category`, `primary_color`, `secondary_color`, `fabric`, `pattern`, `sleeve_type`, `neckline`, `length`, and `logo_or_text`.
- **Separate logo & text detection:** `logo_detected`, `logo_description`, `text_detected`, and `detected_text`.
- **Honest fabric uncertainty:** Describes fabric as a visual estimate (e.g., *"Likely linen-like or raw silk-like woven fabric"*) because exact fiber percentages cannot be confirmed from a photo alone.
- **Expanded pattern list:** Explicitly checks for `Solid`, `Striped`, `Plaid`, `Checkered`, `Floral`, `Polka dot`, `Graphic print`, `Color block`, `Embroidered`, `Woven`, `Jacquard`, `Textured knit`, `Herringbone`, and `Tie-dye`.
- **Confidence & evidence:** Per-attribute `confidence` ratings (`low` / `medium` / `high`) and short `evidence` explanations grounding each key decision.

---

## Project Structure

```plaintext
.
├── app/
│   ├── main.py                  # FastAPI app, lifespan, middleware, health check
│   ├── routes/
│   │   └── analysis.py          # /api/v1/analyze, /api/v1/analyze/garment, /api/v1/try-on, /api/v1/try-on/status
│   ├── services/
│   │   ├── image_processor.py   # EXIF orient, white-bg composite, OpenCV resize & JPEG encode
│   │   ├── vision_service.py    # Pluggable vision providers (Gemini + retry/backoff + Qwen hook)
│   │   └── tryon_service.py     # Pluggable try-on providers (Gemini + remote Kaggle IDM-VTON)
│   ├── schemas/
│   │   └── garment.py           # Pydantic response, confidence & evidence models
│   └── utils/
│       └── validators.py        # Extension, size, integrity, format & dimension checks
├── docs/
│   └── screenshots/             # UI and result screenshots shown in this README
├── notebooks/
│   ├── AI_Fashion_Virtual_TryOn.ipynb  # Recommended free IDM-VTON server (~30 GB RAM + T4 GPU) 
├── tests/
│   └── test_api.py              # Offline pytest suite covering happy paths & error cases
├── uploads/                     # Saved preprocessed uploads (gitignored)
├── streamlit_app.py             # Streamlit frontend UI
├── .env.example                 # Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run Locally (Windows)

### 1. Set up the Python environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and add your Gemini API key (never commit `.env`):
```env
VISION_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_IMAGE_MODEL=gemini-3.1-flash-image

# Virtual try-on: "gemini" or "colab_idm_vton" (works with Kaggle too)
TRYON_PROVIDER=gemini
COLAB_TRYON_URL=
```

### 3. Start the FastAPI backend (Terminal 1)
```powershell
uvicorn app.main:app --reload
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Start the Streamlit UI (Terminal 2)
```powershell
.\venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

### 5. (Optional) Start free remote IDM-VTON on Kaggle
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** → upload [notebooks/AI_Fashion_Virtual_TryOn.ipynb](notebooks/IDM_VTON_Kaggle_Server.ipynb).
2. In the right-hand **Settings** panel (account must be phone-verified once):
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`)
   - **Internet:** `On`
3. Run **Cells 1 → 4** interactively. Cell 4 prints a temporary URL like:
   ```text
   COLAB_TRYON_URL=https://YOUR-URL.trycloudflare.com
   ```
4. Set `TRYON_PROVIDER=colab_idm_vton` and paste `COLAB_TRYON_URL` into your local `.env`, then restart FastAPI.
5. In Streamlit, click **Check API Health** → confirm `Try-on: colab_idm_vton (Ready)`.
6. *(Tip)* Run **Full Analysis** first so Streamlit auto-fills **Garment Description** before clicking **Generate try-on preview**.
7. Stop Cell 4 / power off the Kaggle session when finished to save your free weekly GPU quota.

---

## Sample JSON Output (`POST /api/v1/analyze/garment`)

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

---

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Welcome info and docs link |
| `GET` | `/health` | Active vision provider, model name, and boolean `api_key_configured` |
| `GET` | `/api/v1/try-on/status` | Active try-on provider, model name, and readiness |
| `POST` | `/api/v1/analyze` | Validates/saves both `person_image` & `garment_image`, returns metadata + analysis JSON |
| `POST` | `/api/v1/analyze/garment` | Analyzes `garment_image` only and returns structured garment JSON |
| `POST` | `/api/v1/try-on` | Generates a try-on image (`garment_description`, `auto_crop`, `denoise_steps`, `seed`) |

---

## Testing & Error Handling

Run the automated offline test suite (uses mocked providers, so it needs no API quota):
```powershell
pytest -v
```

| Error Case | HTTP Status | Test |
| --- | --- | --- |
| Empty file (`0` bytes) | `400` | `test_rejects_empty_file` |
| Unsupported extension (`.txt`) | `400` | `test_rejects_unsupported_extension` |
| Corrupt/spoofed image (`fake.jpg`) | `400` | `test_rejects_corrupt_image` |
| Image smaller than `200 × 200` px | `400` | `test_rejects_small_image` |
| File larger than `MAX_FILE_SIZE_MB` | `413` | `test_rejects_oversized_file` |
| Missing `GEMINI_API_KEY` | `503` | `test_missing_api_key_returns_503` |
| Missing `COLAB_TRYON_URL` | `503` | `test_colab_idm_vton_missing_url_returns_503` |
| Transient Gemini `503 UNAVAILABLE` | Retry, then `200` or `503` | `test_gemini_retries_transient_503_then_succeeds`, `test_gemini_exhausts_retries_and_raises_503` |
| Permanent Gemini error (`400`) | `502` (no retry) | `test_gemini_does_not_retry_permanent_error` |
| Malformed non-schema model output | `502` | `test_gemini_rejects_malformed_json_output` |
| Unimplemented provider (`qwen`) | `501` | `test_qwen_provider_returns_501` |
| Unsupported `VISION_PROVIDER` | `500` | `test_unsupported_provider_returns_500` |

---

## Configuration Reference (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VISION_PROVIDER` | `gemini` | Active vision provider (`gemini` or `qwen`) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model used for garment attribute extraction |
| `GEMINI_IMAGE_MODEL` | `gemini-3.1-flash-image` | Model used for Gemini try-on fallback |
| `GEMINI_MAX_RETRIES` | `3` | Retry count for temporary `429`/`500`/`503`/`504` errors |
| `GEMINI_RETRY_DELAY_SECONDS` | `1.5` | Base delay between retries |
| `QWEN_MODEL` | `Qwen/Qwen2.5-VL-7B-Instruct` | Target model when implementing `QwenVisionProvider` |
| `TRYON_PROVIDER` | `gemini` | Active try-on provider (`gemini` or `colab_idm_vton`) |
| `COLAB_TRYON_URL` | *(empty)* | Temporary Cloudflare Tunnel URL from Kaggle/Colab notebook |
| `COLAB_TRYON_TIMEOUT_SECONDS` | `180` | Timeout for remote try-on requests |
| `MAX_FILE_SIZE_MB` | `10` | Maximum upload size per image |
| `MIN_IMAGE_WIDTH` / `MIN_IMAGE_HEIGHT` | `200` | Minimum allowed image dimensions (px) |
| `MAX_IMAGE_DIMENSION` | `1024` | Longest side after OpenCV resize (px) |
| `SAVE_UPLOADS` | `true` | Save preprocessed images under `uploads/` |
| `UPLOADS_DIR` | `uploads` | Directory for saved uploads |

---

## Future Improvements
- Pass the auto-generated **Gemini garment description** and a body-region selector (`upper_body`, `lower_body`, `full_body`) into IDM-VTON by default.
- Implement `QwenVisionProvider.analyze_garment` in `app/services/vision_service.py` for fully open-source garment analysis.
- Add human pose / garment segmentation preview overlays on CPU (e.g., MediaPipe).

## 👤 Author
**[pardhu01010](https://github.com/pardhu01010)**

Made with ❤️ 
