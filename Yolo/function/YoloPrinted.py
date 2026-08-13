import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class YoloPrinted:

    def __init__(
        self,
        model_path_0: str,
        model_path_1: str,
        output_crops_dir: str = "cropped_regions",
        conf_threshold: float = 0.45,
    ):
        self.device = 0 if torch.cuda.is_available() else "cpu"

        # تحميل النموذجين مسبقاً
        self.model_0 = YOLO(model_path_0)
        self.model_1 = YOLO(model_path_1)

        self.output_crops_dir = Path(output_crops_dir)
        self.output_crops_dir.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = conf_threshold

    def _crop_obb(
        self, img: np.ndarray, pts: np.ndarray, fix_mirror: bool = True
    ) -> np.ndarray:
        pts = pts.astype(np.float32)

        w = np.linalg.norm(pts[0] - pts[1])
        h = np.linalg.norm(pts[1] - pts[2])

        max_w = int(w)
        max_h = int(h)

        if max_w <= 0 or max_h <= 0:
            x_min, y_min = np.min(pts, axis=0).astype(int)
            x_max, y_max = np.max(pts, axis=0).astype(int)
            return img[
                max(0, y_min) : max(0, y_max), max(0, x_min) : max(0, x_max)
            ]

        dst_pts = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype=np.float32,
        )

        M = cv2.getPerspectiveTransform(pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (max_w, max_h))

        if fix_mirror:
            warped = cv2.flip(warped, 1)

        # if max_h > max_w:
        #     warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

        return warped

    def process_batch(self, updated_data: list[dict]) -> list[dict]:
        final_results = []

        for item in updated_data:
            image_path = item.get("image_path")
            class_id = item.get("class_id")

            if not image_path or not os.path.exists(image_path):
                print(f"⚠️ الملف غير موجود: {image_path}")
                continue

            # اختيار النموذج بناءً على class_id
            if class_id == 0:
                selected_model = self.model_0
            elif class_id == 1:
                selected_model = self.model_1
            else:
                print(
                    f"⚠️ class_id غير مدعوم ({class_id}) للصورة: {image_path}"
                )
                continue

            img_stem = Path(image_path).stem
            save_dir = self.output_crops_dir / img_stem
            save_dir.mkdir(parents=True, exist_ok=True)

            img = cv2.imread(image_path)
            if img is None:
                continue

            # التنبؤ باستخدام النموذج المختار
            results = selected_model.predict(
                source=image_path,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )

            detections = []

            for r in results:
                if r.obb is not None and len(r.obb) > 0:
                    pts_all = r.obb.xyxyxyxy.cpu().numpy()
                    clss = r.obb.cls.cpu().numpy()

                    for pts, cls in zip(pts_all, clss):
                        cls = int(cls)
                        y_center = float(np.mean(pts[:, 1]))
                        cropped_img = self._crop_obb(img, pts)

                        detections.append(
                            {
                                "cls": cls,
                                "pts": pts,
                                "y_center": y_center,
                                "cropped": cropped_img,
                            }
                        )

            date_path = None
            total_path = None
            item_detections = []

            for idx, det in enumerate(detections):
                cls = det["cls"]
                crop_img = det["cropped"]
                crop_filename = f"crop_cls_{cls}_{idx}.png"
                crop_filepath = str(save_dir / crop_filename)

                cv2.imwrite(crop_filepath, crop_img)
                det["crop_path"] = crop_filepath

                if cls == 0:  # Date
                    date_path = crop_filepath
                elif cls == 3:  # Total
                    total_path = crop_filepath
                elif cls in [1, 2, 4, 5]:  # Items, Quantity, Total price, Unit price
                    item_detections.append(det)

            item_detections.sort(key=lambda d: d["y_center"])

            grouped_items = []
            current_row = []
            row_y_threshold = 20

            for det in item_detections:
                if not current_row:
                    current_row.append(det)
                else:
                    avg_y = sum(d["y_center"] for d in current_row) / len(
                        current_row
                    )
                    if abs(det["y_center"] - avg_y) <= row_y_threshold:
                        current_row.append(det)
                    else:
                        grouped_items.append(current_row)
                        current_row = [det]

            if current_row:
                grouped_items.append(current_row)

            items_list = []
            for row in grouped_items:
                row_dict = {1: None, 2: None, 4: None, 5: None}
                for det in row:
                    row_dict[det["cls"]] = det["crop_path"]
                items_list.append(row_dict)

            res_dict = {
                "class_id": class_id,
                "image_path": image_path,
                0: date_path,
                "items": items_list,
                3: total_path,
            }

            final_results.append(res_dict)

        return final_results