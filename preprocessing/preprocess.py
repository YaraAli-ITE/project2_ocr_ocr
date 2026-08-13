import base64
import cv2
import numpy as np
from PIL import Image

from preprocessing. defect_analyzer import analyze_classically, build_interpretation
from preprocessing.image_corrector import MathematicalPerfectInversePipeline


class InvoiceProcessor:

    def __init__(self, device="cuda"):
        self.corrector_pipeline = MathematicalPerfectInversePipeline(device=device)

    def process_invoice(
        self,
        file_input: str | bytes | Image.Image | np.ndarray,
        save_dir: str | None = None,
        base_name: str | None = None,
        return_only_image: bool = False,
    ) -> dict | Image.Image:

        alpha_channel = None

        # 1. إعداد وقراءة الصورة (RGB / RGBA)
        if isinstance(file_input, str):
            img = cv2.imread(file_input, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"فشل قراءة الملف: {file_input}")
            if len(img.shape) == 3 and img.shape[2] == 4:
                alpha_channel = img[:, :, 3]
                # الحفاظ على الشفافية - تحويل BGR إلى RGB فقط
                opencv_img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
            elif len(img.shape) == 3:
                opencv_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                opencv_img = img

        elif isinstance(file_input, Image.Image):
            pil_img = file_input.convert("RGBA")
            np_img = np.array(pil_img)
            alpha_channel = np_img[:, :, 3]
            opencv_img = np_img[:, :, :3]

        elif isinstance(file_input, np.ndarray):
            if len(file_input.shape) == 3 and file_input.shape[2] == 4:
                alpha_channel = file_input[:, :, 3]
                opencv_img = file_input[:, :, :3]
            else:
                opencv_img = file_input.copy()
        else:
            raise ValueError("نوع المدخلات غير مدعوم.")

        # 2. تحليلات العيوب الكلاسيكية
        preds = analyze_classically(opencv_img)

        # 3. خط الترميم التسلسلي المدمج مع الحفاظ على قناة الشفافية
        # (Perspective -> MinAreaRect -> Hough -> Color/Blur/Noise) مع الشفافية المحفوظة
        restored_pil_img, alpha_channel = self.corrector_pipeline.restore(
            opencv_img, preds, alpha_channel=alpha_channel
        )

        if return_only_image:
            return restored_pil_img

        # 5. تحويل الصورة إلى Base64 وتجهيز مخرجات Dict
        restored_np = np.array(restored_pil_img)
        if len(restored_np.shape) == 3 and restored_np.shape[2] == 4:
            corrected_img_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGBA2BGRA)
        else:
            corrected_img_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGB2BGR)

        _, encoded_img = cv2.imencode(".png", corrected_img_bgr)
        b64_string = base64.b64encode(encoded_img.tobytes()).decode("utf-8")

        meta_interpreted = build_interpretation(preds)

        return {
            "status": "success",
            "predictions": {
                "noise": round(preds["noise"], 4),
                "uneven_illumination": round(preds["uneven_illumination"], 4),
                "illumination_contrast_defects": round(preds["illumination_contrast_defects"], 4),
                "blur": round(preds["blur"], 4),
                "skew_score": round(preds["skew_score"], 4),
                "skew_angle": round(preds["skew_angle"], 2),
            },
            "interpretation": meta_interpreted,
            "restored_image_base64": b64_string,
            "restored_image": restored_pil_img,
        }