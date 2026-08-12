import base64
import json
import os
import cv2
import numpy as np
from PIL import Image

from preprocessing.defect_analyzer import analyze_classically, build_interpretation
from preprocessing.image_corrector import MathematicalPerfectInversePipeline
from preprocessing.constants import TARGET_COLS


class InvoiceProcessor:

    def __init__(self):
        self.corrector_pipeline = MathematicalPerfectInversePipeline()

    def process_invoice(
        self,
        file_input: str | bytes | Image.Image | np.ndarray,
        save_dir: str | None = None,
        base_name: str | None = None,
        save_label_as_class: bool = False,
        label_value: int | None = None,
        return_only_image: bool = False,
    ) -> dict | Image.Image:

        alpha_channel = None  # لحفظ الشفافية إن وجدت

        # 1. القراءة الصحيحة لـ 4 قنوات (RGBA) بدلاً من 3
        if isinstance(file_input, str):
            # IMREAD_UNCHANGED تقرأ القناة الرابعة (Alpha)
            img = cv2.imread(file_input, cv2.IMREAD_UNCHANGED)
            if img.shape[2] == 4:
                alpha_channel = img[:, :, 3]  # عزل الشفافية
                opencv_img = cv2.cvtColor(
                    img[:, :, :3], cv2.COLOR_BGR2RGB
                )  # عزل RGB
            else:
                opencv_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        elif isinstance(file_input, Image.Image):
            pil_img = file_input.convert("RGBA")
            np_img = np.array(pil_img)
            alpha_channel = np_img[:, :, 3]
            opencv_img = np_img[:, :, :3]

        elif isinstance(file_input, np.ndarray):
            if file_input.shape[2] == 4:
                alpha_channel = file_input[:, :, 3]
                opencv_img = file_input[:, :, :3]
            else:
                opencv_img = file_input.copy()
        else:
            raise ValueError("نوع المدخلات غير مدعوم.")

        # 2. التحليل الكلاسيكي وتصحيح ألوان الفاتورة فقط
        preds = analyze_classically(opencv_img)
        restored_pil_img = self.corrector_pipeline.restore(opencv_img, preds)

        # 3. إعادة دمج قناة الشفافية (Alpha Channel) إن وجدت
        if alpha_channel is not None and restored_pil_img is not None:
            restored_np = np.array(restored_pil_img)
            # دمج RGB المعالجة مع Alpha الأصلية
            rgba_img = np.dstack((restored_np, alpha_channel))
            restored_pil_img = Image.fromarray(rgba_img, mode="RGBA")

        if return_only_image:
            return restored_pil_img

        # 4. إعداد الحفظ والـ Base64
        restored_np = np.array(restored_pil_img)
        if restored_np.shape[2] == 4:
            corrected_img_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGBA2BGRA)
        else:
            corrected_img_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGB2BGR)

        _, encoded_img = cv2.imencode(".png", corrected_img_bgr)
        b64_string = base64.b64encode(encoded_img.tobytes()).decode("utf-8")

        results_percentages = {
            col: float(round(preds[col], 4)) for col in TARGET_COLS
        }
        meta_interpreted = build_interpretation(preds)

        output = {
            "status": "success",
            "predictions": results_percentages,
            "interpretation": meta_interpreted,
            "restored_image_base64": b64_string,
            "restored_image": restored_pil_img,
        }

        if save_dir is not None:
            name = base_name if base_name is not None else "invoice"
            try:
                self.save_results(
                    output_dir=save_dir,
                    base_name=name,
                    corrected_img_bgr=corrected_img_bgr,
                    output_data=output,
                    save_label_as_class=save_label_as_class,
                    label_value=label_value,
                )
            except Exception as e:
                print(f"⚠️ فشل الحفظ إلى {save_dir}: {e}")

        return output