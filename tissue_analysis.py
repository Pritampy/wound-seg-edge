"""Fast color-based wound tissue proxy analyzer (Granulation / Slough / Necrosis).

Runs directly inside the YOLO11n-seg wound mask using HSV + CIE-LAB thresholds.
Zero extra model weights and ~1-2 ms overhead per image on CPU/mobile.
Note: This is a heuristic visual proxy, not a clinical diagnostic measurement.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# BGR overlay colors for each tissue type
TISSUE_COLORS_BGR = {
    "granulation": (60, 60, 220),   # red
    "slough": (40, 200, 235),       # yellow
    "necrosis": (35, 35, 35),       # charcoal/black
    "other": (160, 160, 160),       # gray
}


def analyze_wound_tissue(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Classify pixels inside a binary wound mask into granulation, slough, necrosis, or other.

    Args:
        image_bgr: Original BGR image (H, W, 3).
        wound_mask: Boolean or uint8 mask aligned to image_bgr (H, W).
        overlay_alpha: Blend strength for the tissue color overlay.

    Returns:
        Dictionary with percentages, severity proxy label, and blended tissue overlay BGR image.
    """
    mask_bool = wound_mask.astype(bool)
    total_pixels = int(mask_bool.sum())
    if total_pixels == 0:
        return {
            "granulation_pct": 0.0,
            "slough_pct": 0.0,
            "necrosis_pct": 0.0,
            "other_pct": 0.0,
            "severity": "No wound detected",
            "overlay_bgr": image_bgr.copy(),
        }

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    h = hsv[:, :, 0]   # 0..179
    s = hsv[:, :, 1]   # 0..255
    v = hsv[:, :, 2]   # 0..255
    l_ch = lab[:, :, 0]  # lightness 0..255
    a_ch = lab[:, :, 1]  # green..red (128 neutral)
    b_ch = lab[:, :, 2]  # blue..yellow (128 neutral)

    # 1. Necrosis (black / very dark brown eschar)
    necrosis = mask_bool & ((v < 70) | ((l_ch < 65) & (s < 140)))

    # 2. Slough (yellow / pale tan fibrous tissue)
    slough = mask_bool & ~necrosis & (
        ((h >= 14) & (h <= 42) & (s >= 45) & (v >= 85))
        | ((b_ch >= 148) & (a_ch < 152) & (l_ch >= 90))
    )

    # 3. Granulation (red / healthy pink-red tissue)
    granulation = mask_bool & ~necrosis & ~slough & (
        (((h <= 13) | (h >= 165)) & (s >= 55) & (v >= 70))
        | ((a_ch >= 145) & (v >= 70))
    )

    # 4. Remaining pixels inside the mask (glare, edges, unclassified)
    other = mask_bool & ~necrosis & ~slough & ~granulation

    gran_pct = (int(granulation.sum()) / total_pixels) * 100.0
    slough_pct = (int(slough.sum()) / total_pixels) * 100.0
    necro_pct = (int(necrosis.sum()) / total_pixels) * 100.0
    other_pct = (int(other.sum()) / total_pixels) * 100.0

    # Simple visual severity / depth-proxy label
    if necro_pct >= 15.0:
        severity = "High concern (necrotic tissue present)"
    elif slough_pct >= 30.0:
        severity = "Moderate (significant slough)"
    elif gran_pct >= 40.0:
        severity = "Superficial / Healing (mostly granulation)"
    else:
        severity = "Indeterminate (check lighting/angle)"

    overlay = image_bgr.copy()
    tissue_layer = image_bgr.copy()
    for name, region in (
        ("granulation", granulation),
        ("slough", slough),
        ("necrosis", necrosis),
        ("other", other),
    ):
        if region.any():
            tissue_layer[region] = TISSUE_COLORS_BGR[name]

    overlay[mask_bool] = cv2.addWeighted(
        image_bgr[mask_bool],
        1.0 - overlay_alpha,
        tissue_layer[mask_bool],
        overlay_alpha,
        0.0,
    )

    return {
        "granulation_pct": gran_pct,
        "slough_pct": slough_pct,
        "necrosis_pct": necro_pct,
        "other_pct": other_pct,
        "severity": severity,
        "overlay_bgr": overlay,
    }
