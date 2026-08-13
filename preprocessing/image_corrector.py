import cv2
import kornia
import numpy as np
import torch
from PIL import Image


class MathematicalPerfectInversePipeline:
    NOISE_THRESHOLD = 0.08
    BLUR_THRESHOLD = 0.08
    LIGHT_CONTRAST_THRESHOLD = 0.10
    UNEVEN_ILLUMINATION_THRESHOLD = 0.08
    SKEW_ANGLE_THRESHOLD = 0.8

    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    def restore(self, img: np.ndarray, preds: dict, alpha_channel: np.ndarray | None = None) -> tuple[Image.Image, np.ndarray | None]:
        if img is None or img.size == 0:
            return None, None

        # ----------------------------------------------------
        # مرحلة 1: التسلسل الترتيبي لتعديل الميلان والمنظور
        # مع الحفاظ على قناة الشفافية
        # ----------------------------------------------------
        img, M_transform = self._apply_hybrid_deskew(img, preds)
        
        # إذا كانت الصورة RGBA من التدوير، استخرج RGB و Alpha
        alpha_from_rotation = None
        if img.shape[2] == 4:  # RGBA من التدوير
            alpha_from_rotation = img[:, :, 3]
            img = img[:, :, :3]  # استخرج RGB فقط
        
        # تطبيق نفس التحويل على قناة الشفافية الأصلية إذا كانت موجودة
        # استخدام نفس الحجم الذي تم تطبيقه على الصورة
        if alpha_channel is not None and M_transform is not None:
            (img_h, img_w) = img.shape[:2]  # استخدام حجم الصورة المحدثة
            alpha_channel = cv2.warpAffine(
                alpha_channel, M_transform, (img_w, img_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )

        # تحويل الصورة RGB إلى Tensor للـ GPU
        img_tensor = (
            kornia.image.image_to_tensor(img, keepdim=False).to(
                self.device, dtype=torch.float32
            )
            / 255.0
        )

        # ----------------------------------------------------
        # مرحلة 2: تحسين خصائص الصورة (الإضاءة، التباين، الحدة)
        # ----------------------------------------------------
        # 2.1 إصلاح الإضاءة غير المتساوية
        img_tensor = self._fast_uneven_illumination(
            img_tensor, preds.get("uneven_illumination", 0.0)
        )

        # 2.2 إصلاح التباين والسطوع
        img_tensor = self._fast_illumination_contrast(
            img_tensor, preds.get("illumination_contrast_defects", 0.0)
        )

        # 2.3 إزالة الضبابية وزيادة الحدوية
        img_tensor = self._fast_deblur(img_tensor, preds.get("blur", 0.0))

        # إعادة الصورة إلى NumPy
        img_tensor = torch.clamp(img_tensor, 0.0, 1.0)
        out_img = kornia.image.tensor_to_image(img_tensor * 255.0).astype(
            np.uint8
        )

        # 2.4 إزالة التشويش (Denoising)
        if preds.get("noise", 0.0) > self.NOISE_THRESHOLD:
            h_param = max(3.0, 1.2 + (float(preds["noise"]) * 8.5) * 0.8)
            out_img = cv2.fastNlMeansDenoisingColored(
                out_img, None, h_param, h_param, 7, 21
            )

        # إعادة دمج قناة الشفافية
        # الأولوية: Alpha من التدوير (الشفافية الناتجة من الفراغات)
        final_alpha = alpha_from_rotation
        
        if alpha_channel is not None:
            # إذا كان هناك alpha من الصورة الأصلية، دمجها مع alpha من التدوير
            if final_alpha is not None:
                # الأماكن الشفافة من التدوير تبقى شفافة
                # الأماكن الأخرى تأخذ قيمة alpha الأصلية
                final_alpha = np.minimum(final_alpha, alpha_channel)
            else:
                final_alpha = alpha_channel
        
        if final_alpha is not None:
            # التأكد من تطابق الأبعاد
            if out_img.shape[:2] != final_alpha.shape[:2]:
                h, w = out_img.shape[:2]
                final_alpha = cv2.resize(
                    final_alpha, (w, h), interpolation=cv2.INTER_CUBIC
                )
            
            out_img_rgba = np.dstack((out_img, final_alpha))
            return Image.fromarray(out_img_rgba, mode="RGBA"), final_alpha
        
        return Image.fromarray(out_img), None


    def rotate_without_cropping(
            self, img: np.ndarray, angle: float
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            تدوير الصورة مع توسيع الإطار التلقائي دون قص
            الأماكن الفارغة الناتجة عن التدوير تكون شفافة (alpha=0)
            """
            (h, w) = img.shape[:2]
            (cX, cY) = (w // 2, h // 2)
    
            M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])
    
            nW = int((h * sin) + (w * cos))
            nH = int((h * cos) + (w * sin))
    
            M[0, 2] += (nW / 2) - cX
            M[1, 2] += (nH / 2) - cY
    
            # تدوير الصورة RGB
            rotated = cv2.warpAffine(
                img,
                M,
                (nW, nH),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0)  # أسود للفراغات
            )
            
            # إنشاء قناة alpha: 255 للأماكن الأصلية، 0 للفراغات
            alpha_channel = np.ones((h, w), dtype=np.uint8) * 255
            alpha_rotated = cv2.warpAffine(
                alpha_channel,
                M,
                (nW, nH),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0  # شفاف (0) للفراغات
            )
            
            # دمج الصورة المدورة مع قناة alpha
            rotated_rgba = np.dstack((rotated, alpha_rotated))
            
            # تحويل إلى uint8 للتأكد من الصيغة الصحيحة
            rotated_rgba = rotated_rgba.astype(np.uint8)
            
            return rotated_rgba, M
    
    def _apply_hybrid_deskew(
        self, img: np.ndarray, preds: dict
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        تعديل الميلان باستخدام دمج ذكي بين minAreaRect و Hough Lines
        يختار أو يدمج النتيجة الأفضل من كلا الطريقتين
        
        ⚠️ لا يتم القص - الفاتورة محفوظة بالكامل مع فراغات شفافة
        """

        # 1. الحصول على الزاوية من minAreaRect
        skew_angle_min_area = preds.get("skew_angle", 0.0)

        # 2. محاولة الحصول على زاوية من Hough إذا كانت minAreaRect صغيرة جداً
        # أو للتحقق من نتيجة minAreaRect
        if abs(skew_angle_min_area) <= self.SKEW_ANGLE_THRESHOLD:
            skew_angle_hough = self._get_hough_angle(img)
            # إذا كانت Hough تعطي نتيجة أقوى، استخدمها
            if abs(skew_angle_hough) > abs(skew_angle_min_area):
                skew_angle = skew_angle_hough
            else:
                skew_angle = skew_angle_min_area
        else:
            skew_angle = skew_angle_min_area

        # 3. تطبيق التدوير الخالي من القص عند وجود ميلان واضح
        if abs(skew_angle) > self.SKEW_ANGLE_THRESHOLD:
            rotated_img, M = self.rotate_without_cropping(img, skew_angle)
            return rotated_img, M

        return img, None

    def _try_perspective_transform(self, img: np.ndarray) -> np.ndarray | None:
        """
        محاولة كشف الأركان الأربعة الكبرى للفاتورة وقصها ثلاثياً
        مع تطبيق عمليات مورفولوجية لتحسين الكشف
        """
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 75, 200)

        # تطبيق العمليات المورفولوجية لربط الحروف والحدود
        # 1. التمدد (Dilation): توسيع الحدود البيضاء
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edged, dilate_kernel, iterations=2)
        
        # 2. التآكل (Erosion): تقليل الضوضاء الدقيقة
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(dilated, erode_kernel, iterations=1)
        
        # 3. الإغلاق (Closing): سد الفجوات داخل الحدود
        # = Dilation ثم Erosion
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        
        # 4. الفتح (Opening): إزالة الضوضاء الخارجية
        # = Erosion ثم Dilation
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)

        contours, _ = cv2.findContours(opened, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)

            # إذا تم كشف 4 زوايا والمساحة تشغل أكثر من 20% من الصورة
            if len(approx) == 4 and cv2.contourArea(c) > (img.shape[0] * img.shape[1] * 0.20):
                pts = approx.reshape(4, 2)
                return self._four_point_transform(img, pts)

        return None

    def _four_point_transform(self, img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        (tl, tr, br, bl) = rect
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        dst = np.array(
            [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
            dtype="float32",
        )

        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(img, M, (maxWidth, maxHeight))

    def _apply_morphological_operations(self, binary_img: np.ndarray) -> np.ndarray:
        """
        تطبيق سلسلة من العمليات المورفولوجية لتحسين الحدود والأشكال
        
        العمليات المطبقة:
        1. Dilation (التمدد): توسيع الحدود البيضاء لربط الحروف المتقطعة
        2. Erosion (التآكل): تقليل الضوضاء الدقيقة
        3. Closing (الإغلاق): سد الفجوات داخل الأشكال
        4. Opening (الفتح): إزالة الضوضاء الخارجية الصغيرة
        
        Args:
            binary_img: صورة ثنائية (مثل نتيجة Canny أو Threshold)
        
        Returns:
            الصورة بعد تطبيق العمليات المورفولوجية
        """
        # 1. التمدد (Dilation): توسيع الحدود
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(binary_img, dilate_kernel, iterations=2)
        
        # 2. التآكل (Erosion): تقليل الضوضاء
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(dilated, erode_kernel, iterations=1)
        
        # 3. الإغلاق (Closing): سد الفجوات داخل الأشكال
        # الإغلاق = Dilation ثم Erosion
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        
        # 4. الفتح (Opening): إزالة الأشياء الصغيرة
        # الفتح = Erosion ثم Dilation
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)
        
        return opened

    def _get_hough_angle(self, img: np.ndarray) -> float:
        """
        اكتشاف زاوية الميلان باستخدام Hough Lines مع معاملات ديناميكية
        تتكيف مع حجم الصورة وجودتها
        """
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape[:2]
        
        # معاملات ديناميكية بناءً على حجم الصورة
        min_line_length = max(50, min(h, w) // 6)    # 1/6 من أصغر بعد
        max_gap = max(5, min(h, w) // 20)             # 1/20 من أصغر بعد
        threshold = max(30, (h * w) // 5000)          # يعتمد على مساحة الصورة
        
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, 
            threshold=threshold,
            minLineLength=min_line_length,
            maxLineGap=max_gap
        )

        if lines is None or len(lines) < 3:  # يحتاج على الأقل 3 خطوط
            return 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line.ravel()
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # تصفية الخطوط الأفقية والعمودية فقط
            if -45 < angle < 45:
                angles.append(angle)

        return float(np.median(angles)) if angles else 0.0

    def _fast_uneven_illumination(self, tensor: torch.Tensor, prob: float):
        if prob <= self.UNEVEN_ILLUMINATION_THRESHOLD:
            return tensor
        gray = torch.mean(tensor, dim=1, keepdim=True)
        bg = kornia.filters.gaussian_blur2d(gray, (31, 31), (15.0, 15.0)) + 1e-6
        corrected = (tensor / bg) * 0.5
        strength = 0.4 + float(prob) * 0.5
        return tensor * (1.0 - strength) + corrected * strength

    def _fast_illumination_contrast(self, tensor: torch.Tensor, prob: float):
        if prob <= self.LIGHT_CONTRAST_THRESHOLD:
            return tensor
        gamma = 1.0 + (0.65 * prob)
        tensor = torch.pow(tensor, 1.0 / gamma)
        gain = 1.0 + prob * 0.45
        bias = (prob * 18.0) / 255.0
        return tensor * gain + bias

    def _fast_deblur(self, tensor: torch.Tensor, prob: float):
        if prob <= self.BLUR_THRESHOLD:
            return tensor
        blurred = kornia.filters.gaussian_blur2d(tensor, (5, 5), (1.5, 1.5))
        amount = 0.8 + float(prob) * 0.6
        return tensor + amount * (tensor - blurred)