import os
import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = {
    0: "Free",
    1: "Occupied",
    2: "Partially Occupied"
}

# Professional RGB color palette
CLASS_COLORS = {
    0: (34, 197, 94),     # Emerald Green
    1: (239, 68, 68),     # Crimson Red
    2: (245, 158, 11)     # Amber Yellow
}

class ParkingDetector:
    def __init__(self, model_path="models/best.pt"):
        fallback_path = os.path.join("runs", "detect", "runs", "train", "parking_yolov8", "weights", "best.pt")
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
        elif os.path.exists(fallback_path):
            self.model = YOLO(fallback_path)
        else:
            self.model = YOLO("models/best.pt")

    def preprocess_image(self, img_bgr, auto_contrast=False):
        """
        Enhances image contrast for harsh sunlight, shadows, or night images.
        """
        if not auto_contrast:
            return img_bgr
        
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def verify_vehicle_presence(self, crop_bgr):
        """
        Calculates edge density and texture gradients inside a predicted box.
        A real parked vehicle has headlights, windshields, roof lines, and grilles
        resulting in high edge density (> 0.02).
        Flat empty asphalt, grass, or colored floor tiles have near-zero edge density (< 0.015).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return False
        
        h, w = crop_bgr.shape[:2]
        if h < 8 or w < 8:
            return False

        # Sample the interior 75% to ignore parking bay outer border lines
        margin_y = int(0.12 * h)
        margin_x = int(0.12 * w)
        inner = crop_bgr[margin_y:h - margin_y, margin_x:w - margin_x]
        if inner.size == 0:
            inner = crop_bgr

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        edge_density = float(np.sum(edges > 0)) / float(inner.shape[0] * inner.shape[1])
        
        # Returns True if genuine vehicle contours exist
        return edge_density >= 0.018

    def detect(self, image_bgr, conf_threshold=0.25, iou_threshold=0.35, imgsz=640, use_tta=False, auto_contrast=False, **kwargs):
        """
        Runs inference across the entire image with Non-Maximum Suppression and vehicle presence verification.
        """
        processed_input = self.preprocess_image(image_bgr, auto_contrast=auto_contrast)

        # Run inference through YOLOv8
        results = self.model.predict(
            source=processed_input,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            augment=use_tta,
            verbose=False
        )[0]

        annotated_bgr = image_bgr.copy()
        h_img, w_img = annotated_bgr.shape[:2]

        counts = {
            "total": 0,
            "free": 0,
            "occupied": 0,
            "partially_occupied": 0
        }

        detections = []

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            valid_indices = []
            for i in range(len(boxes)):
                box = boxes[i]
                w = box[2] - box[0]
                h = box[3] - box[1]
                # Filter out degenerate thin lines (aspect ratio sanity)
                if w < 12 or h < 12:
                    continue
                aspect = max(w / h, h / w)
                if aspect > 5.5:  # Stray painted lines
                    continue
                valid_indices.append(i)

            # Sort boxes top-to-bottom, left-to-right for clean sequential numbering
            valid_indices.sort(key=lambda i: (boxes[i][1], boxes[i][0]))

            for slot_idx, i in enumerate(valid_indices, 1):
                box = boxes[i]
                conf = confs[i]
                cls_id = classes[i]

                x1, y1, x2, y2 = map(int, box)
                x1 = max(0, min(w_img - 1, x1))
                y1 = max(0, min(h_img - 1, y1))
                x2 = max(0, min(w_img - 1, x2))
                y2 = max(0, min(h_img - 1, y2))

                # Secondary Verification:
                # If model predicted 'Occupied', check if a vehicle actually exists inside the bay.
                # If it's a completely empty flat tile/asphalt, correct it to 'Free'.
                if cls_id == 1:
                    crop = image_bgr[y1:y2, x1:x2]
                    has_vehicle = self.verify_vehicle_presence(crop)
                    if not has_vehicle:
                        cls_id = 0  # Reclassify to Free Space!

                cls_name = CLASS_NAMES.get(cls_id, f"Class {cls_id}")
                rgb_color = CLASS_COLORS.get(cls_id, (255, 255, 255))
                bgr_color = (rgb_color[2], rgb_color[1], rgb_color[0])

                counts["total"] += 1
                if cls_id == 0:
                    counts["free"] += 1
                elif cls_id == 1:
                    counts["occupied"] += 1
                elif cls_id == 2:
                    counts["partially_occupied"] += 1

                # 1. Subtle semi-transparent bounding box fill
                overlay = annotated_bgr.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr_color, -1)
                cv2.addWeighted(overlay, 0.15, annotated_bgr, 0.85, 0, annotated_bgr)

                # 2. Crisp perimeter stroke
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), bgr_color, 2, cv2.LINE_AA)

                # 3. Clean header tag
                label_text = f"#{slot_idx} {cls_name} {int(conf * 100)}%"
                font = cv2.FONT_HERSHEY_DUPLEX
                font_scale = 0.42
                thickness = 1
                (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

                tag_y1 = max(0, y1 - th - 8)
                tag_y2 = y1
                cv2.rectangle(annotated_bgr, (x1, tag_y1), (x1 + tw + 8, tag_y2), bgr_color, -1)
                cv2.putText(
                    annotated_bgr,
                    label_text,
                    (x1 + 4, y1 - 4),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA
                )

                detections.append({
                    "slot_id": slot_idx,
                    "class_name": cls_name,
                    "confidence": float(conf),
                    "box": [x1, y1, x2, y2]
                })

        occupancy_rate = 0.0
        if counts["total"] > 0:
            occupancy_rate = ((counts["occupied"] + counts["partially_occupied"]) / counts["total"]) * 100.0

        counts["occupancy_rate"] = round(occupancy_rate, 1)

        return annotated_bgr, counts, detections
