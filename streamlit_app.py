"""Streamlit frontend for AI Fashion Analyzer (communicates with the FastAPI backend)."""

from io import BytesIO
import json

import httpx
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="AI Fashion Analyzer",
    page_icon="👕",
    layout="wide",
)

ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp"]
DEFAULT_API_URL = "http://127.0.0.1:8000"


def _format_kb(num_bytes: int) -> str:
    return f"{num_bytes / 1024:.1f} KB"


def _image_preview_caption(filename: str, raw_bytes: bytes) -> str:
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            w, h = img.size
            fmt = img.format or "Unknown"
        return f"{filename} • {fmt} • {w}×{h} px • {_format_kb(len(raw_bytes))}"
    except Exception:
        return f"{filename} • {_format_kb(len(raw_bytes))}"


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return response.text or f"HTTP {response.status_code}"


def _check_tryon_status(api_url: str) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            res = client.get(f"{api_url}/api/v1/try-on/status")
        if res.status_code == 200:
            return True, res.json()
        return False, _extract_error_detail(res)
    except httpx.RequestError as exc:
        return False, f"Cannot reach try-on status endpoint ({exc})"


def _build_garment_description(analysis: dict | None) -> str:
    """Create a concise IDM-VTON garment prompt from a prior garment analysis."""
    if not analysis:
        return ""
    parts = [
        analysis.get("primary_color"),
        analysis.get("pattern"),
        analysis.get("sleeve_type"),
        analysis.get("neckline"),
        analysis.get("category"),
    ]
    cleaned = [str(p).strip() for p in parts if p and str(p).strip().lower() != "not applicable"]
    return " ".join(cleaned)


def _check_health(api_url: str) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            res = client.get(f"{api_url}/health")
        if res.status_code == 200:
            return True, res.json()
        return False, _extract_error_detail(res)
    except httpx.RequestError as exc:
        return False, f"Cannot reach backend at {api_url} ({exc})"


def _confidence_badge(level: str | None) -> str:
    if not level:
        return ""
    mapping = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}
    return mapping.get(level.lower(), level)


def _render_attributes(attributes: dict) -> None:
    """Render garment attributes, separate logo/text detection, confidence, and evidence."""
    confidence = attributes.get("confidence") or {}
    evidence = attributes.get("evidence") or {}

    if confidence.get("overall"):
        st.caption(f"Overall visual confidence: **{_confidence_badge(confidence.get('overall'))}**")

    items = [
        ("Category", attributes.get("category"), confidence.get("category")),
        ("Primary Color", attributes.get("primary_color"), confidence.get("colors")),
        ("Secondary Color", attributes.get("secondary_color") or "None (solid)", confidence.get("colors")),
        ("Fabric / Texture (Visual Estimate)", attributes.get("fabric"), confidence.get("fabric")),
        ("Pattern", attributes.get("pattern"), confidence.get("pattern")),
        ("Sleeve Type", attributes.get("sleeve_type"), confidence.get("sleeve_type")),
        ("Neckline", attributes.get("neckline"), confidence.get("neckline")),
        ("Length", attributes.get("length"), confidence.get("length")),
        ("Logo / Text Summary", attributes.get("logo_or_text"), confidence.get("logo_and_text")),
    ]

    for row_start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (label, value, conf) in zip(cols, items[row_start : row_start + 3]):
            with col:
                with st.container(border=True):
                    st.caption(label)
                    st.markdown(f"**{value or '—'}**")
                    if conf:
                        st.caption(f"Confidence: {_confidence_badge(conf)}")

    # Separate logo and text detection breakdown
    if "logo_detected" in attributes or "text_detected" in attributes:
        st.markdown("#### Logo & Text Detection")
        logo_col, text_col = st.columns(2)
        with logo_col:
            with st.container(border=True):
                logo_found = bool(attributes.get("logo_detected"))
                st.caption("Logo Detection")
                st.markdown(f"**{'Detected' if logo_found else 'None detected'}**")
                if attributes.get("logo_description"):
                    st.write(attributes["logo_description"])
        with text_col:
            with st.container(border=True):
                text_found = bool(attributes.get("text_detected"))
                st.caption("Text Detection")
                st.markdown(f"**{'Detected' if text_found else 'None detected'}**")
                if attributes.get("detected_text"):
                    st.write(f"`{attributes['detected_text']}`")

    # Visual evidence and uncertainty notes
    if evidence:
        with st.expander("Visual Evidence & Uncertainty Notes", expanded=True):
            for key, title in (
                ("fabric", "Fabric / Texture Estimate"),
                ("pattern", "Pattern Classification"),
                ("length", "Garment Length"),
                ("logo_and_text", "Logo & Text"),
            ):
                if evidence.get(key):
                    st.markdown(f"- **{title}:** {evidence[key]}")


def _render_image_meta(title: str, meta: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        orig_kb = _format_kb(meta["original_size_bytes"])
        proc_kb = _format_kb(meta["processed_size_bytes"])
        st.write(
            f"Dimensions: `{meta['original_width']}×{meta['original_height']}` → "
            f"`{meta['processed_width']}×{meta['processed_height']}` px"
        )
        st.write(f"Size: `{orig_kb}` → `{proc_kb}` ({meta['content_type']})")
        if meta.get("saved_path"):
            st.caption(f"Saved: `{meta['saved_path']}`")


def main() -> None:
    st.title("AI Fashion Analyzer")
    st.caption(
        "Upload a person image and a garment image to validate, preprocess, and extract "
        "structured clothing attributes via the FastAPI backend."
    )

    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL).rstrip("/")
        mode = st.radio(
            "Mode",
            options=[
                "Full Analysis (Person + Garment)",
                "Garment Only (Flat JSON)",
                "Virtual Try-On",
            ],
            index=0,
        )

        st.divider()
        st.subheader("Backend Status")
        if st.button("Check API Health", width="stretch"):
            st.session_state["health_result"] = _check_health(api_url)
            st.session_state["tryon_status"] = _check_tryon_status(api_url)

        health_result = st.session_state.get("health_result")
        if health_result is None:
            st.info("Click **Check API Health** to verify the FastAPI server.")
        else:
            ok, info = health_result
            if ok and isinstance(info, dict):
                st.success(f"Online • `{info.get('provider')}` / `{info.get('model')}`")
                if info.get("api_key_configured"):
                    st.caption("API key configured: Yes")
                else:
                    st.warning("API key is not configured in `.env`.")
            else:
                st.error(str(info))

        tryon_status = st.session_state.get("tryon_status")
        if tryon_status is not None:
            t_ok, t_info = tryon_status
            if t_ok and isinstance(t_info, dict):
                flag = "Ready" if t_info.get("configured") else "Not configured"
                st.caption(f"Try-on: `{t_info.get('provider')}` ({flag})")
            else:
                st.caption(f"Try-on status error: {t_info}")

    is_full_mode = mode.startswith("Full")
    is_try_on_mode = mode == "Virtual Try-On"
    needs_person = is_full_mode or is_try_on_mode
    person_bytes: bytes | None = None
    person_upload = None
    garment_bytes: bytes | None = None
    garment_upload = None

    if needs_person:
        col_person, col_garment = st.columns(2)
        with col_person:
            st.subheader("Person Image")
            person_upload = st.file_uploader(
                "Upload person photo",
                type=ALLOWED_TYPES,
                key="person_uploader",
            )
            if person_upload is not None:
                person_bytes = person_upload.getvalue()
                st.image(
                    person_bytes,
                    caption=_image_preview_caption(person_upload.name, person_bytes),
                    width="stretch",
                )

        with col_garment:
            st.subheader("Garment Image")
            garment_upload = st.file_uploader(
                "Upload garment photo",
                type=ALLOWED_TYPES,
                key="garment_uploader",
            )
            if garment_upload is not None:
                garment_bytes = garment_upload.getvalue()
                st.image(
                    garment_bytes,
                    caption=_image_preview_caption(garment_upload.name, garment_bytes),
                    width="stretch",
                )
    else:
        _, center_col, _ = st.columns([1, 2, 1])
        with center_col:
            st.subheader("Garment Image")
            garment_upload = st.file_uploader(
                "Upload garment photo",
                type=ALLOWED_TYPES,
                key="garment_only_uploader",
            )
            if garment_upload is not None:
                garment_bytes = garment_upload.getvalue()
                st.image(
                    garment_bytes,
                    caption=_image_preview_caption(garment_upload.name, garment_bytes),
                    width="stretch",
                )

    st.divider()

    garment_description = ""
    auto_crop = False
    denoise_steps = 30
    seed = 42
    if is_try_on_mode:
        last_analysis = None
        last_result = st.session_state.get("last_result")
        if isinstance(last_result, dict):
            last_analysis = last_result.get("analysis") if "analysis" in last_result else last_result
        default_desc = _build_garment_description(last_analysis)
        with st.expander("Try-On Options (used by Colab IDM-VTON)", expanded=True):
            garment_description = st.text_input(
                "Garment Description",
                value=default_desc,
                placeholder="e.g., Black graphic print short sleeve crew neck T-shirt",
                help="Auto-filled if you ran garment analysis first. Passed directly to IDM-VTON.",
            )
            opt_col1, opt_col2, opt_col3 = st.columns(3)
            with opt_col1:
                auto_crop = st.checkbox("Auto-crop person photo", value=False)
            with opt_col2:
                denoise_steps = st.slider("Denoise steps", min_value=10, max_value=50, value=30)
            with opt_col3:
                seed = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)

    ready = (
        garment_upload is not None
        and garment_bytes is not None
        and (not needs_person or (person_upload is not None and person_bytes is not None))
    )

    button_label = "Generate try-on preview" if is_try_on_mode else "Analyze garment"
    if st.button(button_label, type="primary", disabled=not ready, width="stretch"):
        if is_try_on_mode:
            endpoint = f"{api_url}/api/v1/try-on"
        elif is_full_mode:
            endpoint = f"{api_url}/api/v1/analyze"
        else:
            endpoint = f"{api_url}/api/v1/analyze/garment"
        files = {
            "garment_image": (
                garment_upload.name,
                garment_bytes,
                garment_upload.type or "application/octet-stream",
            )
        }
        if needs_person and person_upload is not None and person_bytes is not None:
            files["person_image"] = (
                person_upload.name,
                person_bytes,
                person_upload.type or "application/octet-stream",
            )

        spinner_text = (
            "Generating the try-on preview..."
            if is_try_on_mode
            else "Validating, preprocessing, and analyzing garment..."
        )
        data = {}
        if is_try_on_mode:
            data = {
                "garment_description": garment_description,
                "auto_crop": str(auto_crop).lower(),
                "denoise_steps": str(int(denoise_steps)),
                "seed": str(int(seed)),
            }

        with st.spinner(spinner_text):
            try:
                with httpx.Client(timeout=210.0) as client:
                    response = client.post(endpoint, files=files, data=data)
            except httpx.ConnectError:
                st.error(
                    f"Could not connect to FastAPI at `{api_url}`. "
                    "Make sure the backend is running with `uvicorn app.main:app --reload`."
                )
                st.stop()
            except httpx.TimeoutException:
                st.error("The request timed out after 210 seconds. Please try again.")
                st.stop()
            except httpx.RequestError as exc:
                st.error(f"Request error: {exc}")
                st.stop()

        if response.status_code != 200:
            st.error(f"API Error ({response.status_code}): {_extract_error_detail(response)}")
            st.stop()

        if is_try_on_mode:
            st.session_state["last_try_on_image"] = response.content
            st.session_state["last_try_on_mime_type"] = response.headers.get(
                "content-type", "image/png"
            )
            st.session_state["last_mode"] = "try_on"
            st.session_state.pop("last_result", None)
            st.rerun()

        result = response.json()
        st.session_state["last_result"] = result
        st.session_state["last_mode"] = "full" if is_full_mode else "garment_only"

    result = st.session_state.get("last_result")
    result_mode = st.session_state.get("last_mode")
    if result_mode == "try_on":
        try_on_image = st.session_state.get("last_try_on_image")
        if try_on_image:
            st.subheader("Virtual try-on preview")
            st.image(
                try_on_image,
                caption="AI-generated preview. Garment details and fit may differ from the real item.",
                alt="Generated preview of the person wearing the selected garment",
            )
            st.download_button(
                "Download try-on image",
                data=try_on_image,
                file_name="virtual_try_on.png",
                mime=st.session_state.get("last_try_on_mime_type", "image/png"),
                width="stretch",
            )
    elif result:
        st.subheader("Extracted Garment Attributes")
        if result_mode == "full" and "analysis" in result:
            _render_attributes(result["analysis"])

            st.subheader("Image Preprocessing Summary")
            meta_col1, meta_col2 = st.columns(2)
            with meta_col1:
                _render_image_meta("Person Image", result["person_image"])
            with meta_col2:
                _render_image_meta("Garment Image", result["garment_image"])

            st.caption(
                f"Request ID: `{result.get('request_id')}` • "
                f"Provider: `{result.get('provider')}` • "
                f"Model: `{result.get('model')}`"
            )
        else:
            _render_attributes(result)

        json_text = json.dumps(result, indent=2)
        with st.expander("Raw JSON Response", expanded=False):
            st.json(result)

        st.download_button(
            label="Download JSON Result",
            data=json_text,
            file_name="garment_analysis.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
