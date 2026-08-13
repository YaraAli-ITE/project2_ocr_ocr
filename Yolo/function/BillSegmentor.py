import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageOps
class BillSegmentor:
    def __init__(self, model_path: str, device: str = None):
        """
        تحميل نموذج YOLO11-seg بأمان
        """
        self.model = YOLO(model_path)
        self.device = device

    def process_and_save_files(self, input_folder: str, output_base_dir: str, conf: float = 0.25, transparent_bg: bool = False):
        """
        تستخرج الفواتير وتحفظ المخرجات في مجلدين فرعيين (images و labels) تحت output_base_dir.
        
        :param input_folder: مسار مجلد الصور المدخلة
        :param output_base_dir: المجلد الرئيسي للنتائج (مثل testing/test)
        :param conf: حد الثقة للمودل
        :param transparent_bg: True لحفظ صور PNG بخلفية شفافة | False لحفظ صور JPG بخلفية سوداء
        """
        # إنشاء مجلدات الصور والـ labels الفرعية
        images_dir = os.path.join(output_base_dir, 'images')
        labels_dir = os.path.join(output_base_dir, 'labels')

        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)

        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        ext = ".png" if transparent_bg else ".jpg"

        for file_name in os.listdir(input_folder):
            if not file_name.lower().endswith(valid_extensions):
                continue

            img_path = os.path.join(input_folder, file_name)
            original_image = cv2.imread(img_path)

            if original_image is None:
                continue

            # تشغيل المودل
            results = self.model(original_image, conf=conf, device=self.device)
            result = results[0]

            if result.masks is None:
                continue

            img_h, img_w = original_image.shape[:2]
            base_name = Path(file_name).stem

            # استخراج أقنعة التجزئة والصناديق والفئات
            masks = result.masks.data.cpu().numpy()
            masks_xy = result.masks.xyn  # إحداثيات الـ Polygon المطبعة (0-1)
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for idx, (mask, mask_poly, box, cls) in enumerate(zip(masks, masks_xy, boxes, classes)):
                # 1. تجهيز القناع وقص الصورة
                mask_resized = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                binary_mask = (mask_resized > 0.5).astype(np.uint8)

                # تطبيق الشفافية أو الخلفية السوداء
                if transparent_bg:
                    b, g, r = cv2.split(original_image)
                    alpha = binary_mask * 255
                    masked_img = cv2.merge((b, g, r, alpha))
                else:
                    masked_img = cv2.bitwise_and(original_image, original_image, mask=binary_mask)

                # تحديث حدود القص (Bounding Box)
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)

                crop_img = masked_img[y1:y2, x1:x2]
                crop_h, crop_w = crop_img.shape[:2]

                if crop_h == 0 or crop_w == 0:
                    continue

                # أسماء الملفات المحفوظة داخل مجلداتها الخاصة
                filename_prefix = f"{base_name}_bill_{idx + 1}_cls_{cls}"
                crop_img_path = os.path.join(images_dir, f"{filename_prefix}{ext}")
                label_txt_path = os.path.join(labels_dir, f"{filename_prefix}.txt")

                # 2. حفظ الصورة المقصوصة في مجلد images/
                cv2.imwrite(crop_img_path, crop_img)

                # 3. حساب إحداثيات الـ Polygon وحفظ ملف TXT في مجلد labels/
                poly_crop_norm = []
                for pt in mask_poly:
                    px_x = pt[0] * img_w
                    px_y = pt[1] * img_h
                    norm_x = max(0.0, min(1.0, (px_x - x1) / crop_w))
                    norm_y = max(0.0, min(1.0, (px_y - y1) / crop_h))
                    poly_crop_norm.extend([f"{norm_x:.6f}", f"{norm_y:.6f}"])

                label_line = f"{cls} " + " ".join(poly_crop_norm) + "\n"
                with open(label_txt_path, "w", encoding="utf-8") as f:
                    f.write(label_line)

        print(f"✅ تم حفظ الملفات بنجاح في {output_base_dir}:")
        print(f"🖼️  مجلد الصور: {os.path.abspath(images_dir)}")
        print(f"📝  مجلد ملفات הـ TXT: {os.path.abspath(labels_dir)}")