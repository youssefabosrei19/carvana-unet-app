"""Streamlit Web Application for Carvana Vehicle Segmentation (U-Net from Scratch)."""

import io
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch

from model import UNet
from postprocess import (
    create_color_mask,
    create_cutout_rgba,
    create_overlay,
    postprocess_mask,
)

# Constants matching training configuration
INPUT_SIZE = (256, 256)  # (width, height)
MAX_FILE_SIZE_MB = 15
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR
MODEL_OPTIONS = {
    "General / Street Cars (Hybrid)": WEIGHTS_DIR / "best_unet_hybrid.pth",
    "Studio Cars Only (Carvana)": WEIGHTS_DIR / "best_unet_studio.pth",
}
FALLBACK_WEIGHTS_PATH = WEIGHTS_DIR / "best_unet.pth"
SAMPLES_DIR = BASE_DIR


st.set_page_config(
    page_title="Carvana Vehicle Segmentation | Custom U-Net",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_model(weights_path: str) -> Tuple[UNet, torch.device]:
    """Load the custom U-Net architecture and trained weights once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, out_channels=1, base_filters=32).to(device)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model weights not found at '{weights_path}'. Run training first."
        )
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model, device


def list_sample_images() -> List[Path]:
    """Return up to 5 built-in sample image paths."""
    if not SAMPLES_DIR.exists():
        return []
    files = sorted(
        [p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in ALLOWED_EXTENSIONS and p.name.startswith("sample_")]
    )
    return files[:5]


def predict_car_mask(
    model: UNet,
    device: torch.device,
    image_rgb: np.ndarray,
    threshold: float = 0.5,
    apply_morph: bool = True,
    keep_largest: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], float]:
    """Preprocess image, run U-Net inference, resize back, and compute measurements."""
    orig_h, orig_w = image_rgb.shape[:2]

    t0 = time.perf_counter()
    # Apply exact same preprocessing as training: resize to 256x256 and scale to [0, 1]
    resized = cv2.resize(image_rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()

    raw_mask, clean_mask, measurements = postprocess_mask(
        prob_map=prob_map,
        orig_w=orig_w,
        orig_h=orig_h,
        threshold=threshold,
        apply_morph=apply_morph,
        keep_largest=keep_largest,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return raw_mask, clean_mask, measurements, elapsed_ms


def image_to_png_bytes(arr: np.ndarray) -> bytes:
    """Convert an RGB, RGBA, or Grayscale numpy array to PNG bytes for download."""
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.title("🚗 Vehicle Segmentation & Background Cutout (Custom U-Net)")
    st.caption(
        "Built from scratch in PyTorch (4-stage Encoder–Decoder with Skip Connections) "
        "on the Carvana Image Masking dataset."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Model Selection")
        available_models = {
            label: path for label, path in MODEL_OPTIONS.items() if path.exists()
        }
        if not available_models and FALLBACK_WEIGHTS_PATH.exists():
            available_models = {"Custom U-Net (Carvana)": FALLBACK_WEIGHTS_PATH}

        if not available_models:
            st.error("No model weights found in 'weights/'. Run training first.")
            st.stop()

        selected_model_label = st.selectbox("Choose U-Net Model:", list(available_models.keys()))
        selected_weights_path = str(available_models[selected_model_label])
        model, device = load_model(selected_weights_path)

        st.divider()
        st.header("Image Input")
        input_mode = st.radio(
            "Select input source:",
            ["Built-in Sample Images", "Upload Image (JPG / PNG)"],
        )

        selected_image_rgb: Optional[np.ndarray] = None
        selected_name = "sample"

        if input_mode == "Built-in Sample Images":
            samples = list_sample_images()
            if not samples:
                st.warning("No built-in sample images found in 'samples/' directory.")
            else:
                sample_names = [p.name for p in samples]
                choice = st.selectbox("Choose a sample car:", sample_names)
                chosen_path = SAMPLES_DIR / choice
                selected_name = chosen_path.stem
                selected_image_rgb = np.array(Image.open(chosen_path).convert("RGB"))
        else:
            uploaded = st.file_uploader(
                "Upload a car image (JPG or PNG, max 15 MB)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                ext = Path(uploaded.name).suffix.lower()
                size_mb = uploaded.size / (1024 * 1024)
                if ext not in ALLOWED_EXTENSIONS:
                    st.error("Unsupported file type. Please upload JPG or PNG.")
                elif size_mb > MAX_FILE_SIZE_MB:
                    st.error(f"File too large ({size_mb:.1f} MB). Max allowed is {MAX_FILE_SIZE_MB} MB.")
                else:
                    selected_name = Path(uploaded.name).stem
                    selected_image_rgb = np.array(Image.open(uploaded).convert("RGB"))

        st.divider()
        st.header("Display & Post-Processing")
        opacity = st.slider("Overlay Opacity", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
        threshold = st.slider("Mask Threshold", min_value=0.1, max_value=0.9, value=0.50, step=0.05)
        apply_morph = st.checkbox("Morphological Cleanup (Close + Open)", value=True)
        keep_largest = st.checkbox("Keep Largest Car Component", value=True)
        st.info(f"Active Model: **{selected_model_label}**\n\nInference Device: **{device.type.upper()}**")

    if selected_image_rgb is None:
        st.info("Upload a JPG/PNG image or pick a built-in sample from the sidebar to run segmentation.")
        return

    raw_mask, clean_mask, metrics, elapsed_ms = predict_car_mask(
        model=model,
        device=device,
        image_rgb=selected_image_rgb,
        threshold=threshold,
        apply_morph=apply_morph,
        keep_largest=keep_largest,
    )

    # 1. Measurements Row
    st.subheader("Measurements & Inference Speed")
    m1, m2, m3, m4, m5 = st.columns(5)
    bg_pct = round(100.0 - metrics["car_coverage_pct"], 2)
    m1.metric("Car Area (%)", f"{metrics['car_coverage_pct']:.2f}%")
    m2.metric("Background (%)", f"{bg_pct:.2f}%")
    m3.metric("Vehicle Dimensions", f"{metrics['bbox_width_px']} × {metrics['bbox_height_px']} px")
    m4.metric("Object Count", f"{metrics['clean_components']} (raw: {metrics['raw_components']})")
    m5.metric("Inference Time", f"{elapsed_ms:.1f} ms")

    # 2. Original vs Colored Overlay (side-by-side)
    st.subheader("Original Image vs. Colored Overlay")
    overlay_img = create_overlay(selected_image_rgb, clean_mask, color=(0, 175, 255), opacity=opacity)
    c1, c2 = st.columns(2)
    with c1:
        st.image(selected_image_rgb, caption=f"Original Image ({selected_image_rgb.shape[1]}×{selected_image_rgb.shape[0]})", use_container_width=True)
    with c2:
        st.image(overlay_img, caption=f"Colored Overlay (Opacity = {opacity:.2f})", use_container_width=True)

    # 3. Raw Mask + Color Legend + Cutout Preview
    st.subheader("Segmentation Mask & Cutout")
    raw_mask_vis = create_color_mask(raw_mask, fg_color=(0, 175, 255), bg_color=(15, 23, 42))
    cutout_rgba = create_cutout_rgba(selected_image_rgb, clean_mask)

    c3, c4 = st.columns(2)
    with c3:
        st.image(raw_mask_vis, caption="Raw Predicted Mask (Before Cleanup)", use_container_width=True)
        st.markdown(
            """
            <div style="display:flex; gap:18px; align-items:center; padding:8px 12px; background:#f8fafc; border:1px solid #cbd5e1; border-radius:8px;">
                <span style="display:inline-flex; align-items:center; gap:6px; color:#0f172a; font-weight:600;">
                    <span style="width:16px; height:16px; background:#00AFFF; display:inline-block; border-radius:3px; border:1px solid #0284c7;"></span>
                    Car (Foreground)
                </span>
                <span style="display:inline-flex; align-items:center; gap:6px; color:#0f172a; font-weight:600;">
                    <span style="width:16px; height:16px; background:#0F172A; display:inline-block; border-radius:3px; border:1px solid #334155;"></span>
                    Background
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.image(cutout_rgba, caption="Isolated Vehicle Cutout (Transparent Background)", use_container_width=True)

    # 4. Download buttons
    st.subheader("Download Results")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Download Binary Mask as PNG",
            data=image_to_png_bytes((clean_mask * 255).astype(np.uint8)),
            file_name=f"{selected_name}_mask.png",
            mime="image/png",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="⬇️ Download Transparent Car Cutout PNG",
            data=image_to_png_bytes(cutout_rgba),
            file_name=f"{selected_name}_cutout.png",
            mime="image/png",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
