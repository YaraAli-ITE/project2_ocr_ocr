import cv2
import numpy as np


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def analyze_classically(img: np.ndarray) -> dict:
    """5-Channel Classical CV Feature Extractor (Noise, Illumination, Contrast, Blur, Skew/Perspective)"""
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

    # 5. Skew Angle Detection (MinAreaRect) - محسّن مع معاملات ديناميكية
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # معاملات Morphology ديناميكية بناءً على حجم الصورة
    h, w = gray.shape[:2]
    kernel_width = max(10, min(h, w) // 50)   # عرض kernel ديناميكي
    kernel_height = max(2, kernel_width // 4)  # ارتفاع أقل للتأكيد على الخطوط الأفقية
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, kernel_height))
    
    # عدد iterations يعتمد على نوعية الصورة (معظم الحالات 1-2)
    dilations = 2 if np.mean(gray) > 100 else 3  # صور مظلمة تحتاج تمدد أكثر
    dilated = cv2.dilate(thresh, kernel, iterations=dilations)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    skew_angle = 0.0
    if contours:
        # فلترة العيوب الصغيرة جداً
        min_area = max(100, (h * w) // 10000)  # حد أدنى ديناميكي
        all_points = np.vstack([c for c in contours if cv2.contourArea(c) > min_area])
        if len(all_points) > 0:
            rect = cv2.minAreaRect(all_points)
            angle = rect[-1]
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = 90 - angle
            else:
                angle = -angle
            skew_angle = float(angle)

    skew_score = _clip01(abs(skew_angle) / 15.0)

    return {
        "noise": noise_score,
        "uneven_illumination": uneven_score,
        "illumination_contrast_defects": combined_light_score,
        "blur": blur_score,
        "skew_score": skew_score,
        "skew_angle": skew_angle,
    }


def build_interpretation(preds: dict) -> dict:
    return {
        "needs_denoising": bool(preds["noise"] > 0.12),
        "needs_illumination_leveling": bool(preds["uneven_illumination"] > 0.15),
        "needs_illumination_or_contrast_boost": bool(
            preds["illumination_contrast_defects"] > 0.15
        ),
        "needs_deblurring": bool(preds["blur"] > 0.12),
        "needs_deskewing": bool(abs(preds.get("skew_angle", 0.0)) > 0.8),
    }