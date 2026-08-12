import cv2
import numpy as np
from preprocessing.constants import TARGET_COLS


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def analyze_classically(img: np.ndarray) -> dict:
    """4-Channel Classical CV Feature Extractor"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img

    # 1. Noise
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    noise_score = _clip01((float(np.std(lap)) - 8.0) / 35.0)

    # 2. Uneven Illumination
    gray_f = gray.astype(np.float32) / 255.0
    h, w = gray_f.shape
    margin = max(4, min(h, w) // 20)
    border = np.concatenate([
        gray_f[:margin, :].ravel(),
        gray_f[-margin:, :].ravel(),
        gray_f[:, :margin].ravel(),
        gray_f[:, -margin:].ravel(),
    ])
    center = gray_f[margin:-margin, margin:-margin]
    uneven_score = (
        _clip01(abs(float(np.mean(center)) - float(np.mean(border))) / 0.25)
        if center.size > 0
        else 0.0
    )

    # 3. Combined Illumination & Contrast Defects
    p5, p95 = np.percentile(gray, (5, 95))
    contrast_factor = _clip01(1.0 - float(p95 - p5) / 180.0)
    low_light_factor = _clip01(1.0 - float(np.mean(gray_f)) / 0.55)
    combined_light_score = _clip01((contrast_factor + low_light_factor) / 2.0)

    # 4. Blur
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = (
        _clip01(1.0 - (lap_var - 20.0) / 480.0)
        if 20 <= lap_var <= 500
        else (1.0 if lap_var < 20 else 0.0)
    )

    return {
        "noise": noise_score,
        "uneven_illumination": uneven_score,
        "illumination_contrast_defects": combined_light_score,
        "blur": blur_score,
    }


def build_interpretation(preds: dict) -> dict:
    return {
        "needs_denoising": bool(preds["noise"] > 0.12),
        "needs_illumination_leveling": bool(preds["uneven_illumination"] > 0.15),
        "needs_illumination_or_contrast_boost": bool(
            preds["illumination_contrast_defects"] > 0.15
        ),
        "needs_deblurring": bool(preds["blur"] > 0.12),
    }