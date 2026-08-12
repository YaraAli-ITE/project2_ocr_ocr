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

    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    def restore(self, img: np.ndarray, preds: dict) -> Image.Image:
        if img is None or img.size == 0:
            return None

        # تحويل الصورة من Numpy إلى Tensor
        img_tensor = (
            kornia.image.image_to_tensor(img, keepdim=False).to(
                self.device, dtype=torch.float32
            )
            / 255.0
        )

        # 1. إصلاح الإضاءة غير المتساوية
        img_tensor = self._fast_uneven_illumination(
            img_tensor, preds.get("uneven_illumination", 0.0)
        )

        # 2. إصلاح التباين
        img_tensor = self._fast_illumination_contrast(
            img_tensor, preds.get("illumination_contrast_defects", 0.0)
        )

        # 3. إزالة الضبابية
        img_tensor = self._fast_deblur(img_tensor, preds.get("blur", 0.0))

        # إعادة الصورة إلى صيغة Numpy
        img_tensor = torch.clamp(img_tensor, 0.0, 1.0)
        out_img = kornia.image.tensor_to_image(img_tensor * 255.0).astype(
            np.uint8
        )

        # إزالة التشويش على CPU إن لزم الأمر
        if preds.get("noise", 0.0) > self.NOISE_THRESHOLD:
            h_param = max(3.0, 1.2 + (float(preds["noise"]) * 8.5) * 0.8)
            out_img = cv2.fastNlMeansDenoisingColored(
                out_img, None, h_param, h_param, 7, 21
            )

        # 💡 التحويل إلى صورة PIL بدلاً من مصفوفة Numpy
        return Image.fromarray(out_img)

    def _fast_uneven_illumination(self, tensor: torch.Tensor, prob: float):
        if prob <= self.UNEVEN_ILLUMINATION_THRESHOLD:
            return tensor

        gray = torch.mean(tensor, dim=1, keepdim=True)
        kernel_size = (31, 31)
        sigma = (15.0, 15.0)
        bg = kornia.filters.gaussian_blur2d(gray, kernel_size, sigma) + 1e-6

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