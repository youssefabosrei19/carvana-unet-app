"""Post-processing, morphological cleanup, connected components, and measurements."""

from typing import Dict, Tuple
import cv2
import numpy as np


def postprocess_mask(
    prob_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    threshold: float = 0.5,
    apply_morph: bool = True,
    keep_largest: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Resize probability map to original size, threshold, clean, and compute vehicle metrics.

    Returns:
        raw_mask: Binary uint8 mask (0/1) directly from thresholding resized probabilities.
        clean_mask: Binary uint8 mask (0/1) after morphological closing/opening and component filtering.
        measurements: Dictionary of extracted measurements.
    """
    prob_resized = cv2.resize(prob_map.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    raw_mask = (prob_resized >= threshold).astype(np.uint8)

    # Count connected components on raw mask before cleanup
    raw_num_labels, _ = cv2.connectedComponents(raw_mask)
    raw_components = max(0, raw_num_labels - 1)

    clean_mask = raw_mask.copy()
    if apply_morph:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
    clean_components = max(0, num_labels - 1)

    if keep_largest and clean_components > 1:
        # Label 0 is background; pick largest foreground component by pixel area
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        clean_mask = (labels == largest_idx).astype(np.uint8)
        clean_components = 1

    total_pixels = int(orig_w * orig_h)
    car_pixels = int(clean_mask.sum())
    car_coverage_pct = (car_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

    ys, xs = np.where(clean_mask > 0)
    if len(xs) > 0 and len(ys) > 0:
        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_h = int(ys.max() - ys.min() + 1)
        aspect_ratio = round(bbox_w / max(1, bbox_h), 2)
    else:
        bbox_w, bbox_h, aspect_ratio = 0, 0, 0.0

    measurements = {
        "car_pixels": car_pixels,
        "total_pixels": total_pixels,
        "car_coverage_pct": round(car_coverage_pct, 2),
        "raw_components": int(raw_components),
        "clean_components": int(clean_components),
        "bbox_width_px": bbox_w,
        "bbox_height_px": bbox_h,
        "aspect_ratio": aspect_ratio,
    }
    return raw_mask, clean_mask, measurements


def create_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 175, 255),
    opacity: float = 0.45,
) -> np.ndarray:
    """Blend a colored foreground mask over the original RGB image."""
    overlay = image_rgb.astype(np.float32).copy()
    fg = mask.astype(bool)
    color_arr = np.array(color, dtype=np.float32)
    overlay[fg] = (1.0 - opacity) * overlay[fg] + opacity * color_arr
    return np.clip(overlay, 0, 255).astype(np.uint8)


def create_color_mask(
    mask: np.ndarray,
    fg_color: Tuple[int, int, int] = (0, 175, 255),
    bg_color: Tuple[int, int, int] = (15, 23, 42),
) -> np.ndarray:
    """Render a 0/1 mask as a visually clear 2-color RGB image."""
    h, w = mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[:, :] = np.array(bg_color, dtype=np.uint8)
    vis[mask.astype(bool)] = np.array(fg_color, dtype=np.uint8)
    return vis


def create_cutout_rgba(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create an RGBA cutout image with transparent background outside the car mask."""
    rgba = np.zeros((image_rgb.shape[0], image_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = image_rgb
    rgba[:, :, 3] = (mask.astype(np.uint8) * 255)
    return rgba
