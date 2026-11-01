"""Tách từng xe ra khỏi ảnh và chiếu điểm của xe xuống mặt sàn (cm).

Hai cách, chọn theo cấu hình vùng:
- YOLO-seg (COCO có sẵn lớp motorcycle/bicycle/person): dùng cho bãi thật, không cần ảnh nền.
- Trừ nền: so với ảnh chụp lúc vùng còn trống. Hợp với mô hình thu nhỏ - xe mô hình 1:12 nhiều
  khi không được YOLO nhận là xe máy, còn nền sàn mô hình thì cố định và đủ sáng.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.services.parking.geometry import birdseye_transform, project

logger = logging.getLogger(__name__)

# Chỉ số lớp của bộ COCO mà YOLO huấn luyện sẵn
COCO_PERSON = 0
COCO_VEHICLE_CLASSES = {1: "bicycle", 3: "motorcycle"}

MAX_POINTS_PER_INSTANCE = 2500
# Mặt nạ xe bị người che quá tỉ lệ này thì không dùng mẫu đó để kết luận hướng
PERSON_OCCLUSION_RATIO = 0.2


@dataclass
class VehicleInstance:
    cls: str
    confidence: float
    bbox: tuple[int, int, int, int]  # pixel trên ảnh gốc
    ground_points: np.ndarray  # (N, 2) cm
    occluded: bool = False


class SegmenterUnavailableError(RuntimeError):
    pass


def _subsample(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    step = max(1, len(xs) // MAX_POINTS_PER_INSTANCE)
    return np.stack([xs[::step], ys[::step]], axis=1).astype(np.float64)


def _bbox_from_points(points_px: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1 = np.clip(points_px.min(axis=0), 0, [width - 1, height - 1])
    x2, y2 = np.clip(points_px.max(axis=0), 0, [width - 1, height - 1])
    return int(x1), int(y1), int(x2), int(y2)


class YoloVehicleSegmenter:
    def __init__(self, model_path: str, confidence: float = 0.35, imgsz: int = 640) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.imgsz = imgsz
        self._model = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._model is not None or Path(self.model_path).is_file()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not Path(self.model_path).is_file():
            raise SegmenterUnavailableError(
                f"Thiếu model {self.model_path} - chạy scripts/download_parking_model.py"
            )
        with self._lock:
            if self._model is None:
                from ultralytics import YOLO

                self._model = YOLO(self.model_path)
                logger.info("Parking segmenter: đã nạp %s", self.model_path)
        return self._model

    def segment(self, image: np.ndarray, homography: np.ndarray) -> list[VehicleInstance]:
        model = self._ensure_model()
        height, width = image.shape[:2]
        classes = [COCO_PERSON, *COCO_VEHICLE_CLASSES.keys()]
        with self._lock:
            results = model.predict(
                image,
                conf=self.confidence,
                classes=classes,
                retina_masks=True,
                imgsz=self.imgsz,
                verbose=False,
            )
        result = results[0]
        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return []

        masks = result.masks.data.cpu().numpy() > 0.5
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        if masks.shape[1:] != (height, width):
            masks = np.stack([cv2.resize(m.astype(np.uint8), (width, height)) > 0 for m in masks])

        person_mask = np.zeros((height, width), dtype=bool)
        for mask, cls_id in zip(masks, cls_ids):
            if cls_id == COCO_PERSON:
                person_mask |= mask

        instances: list[VehicleInstance] = []
        for mask, cls_id, conf in zip(masks, cls_ids, confs):
            if cls_id not in COCO_VEHICLE_CLASSES:
                continue
            ys, xs = np.nonzero(mask)
            if len(xs) < 30:
                continue
            points_px = _subsample(ys, xs)
            occluded_ratio = float((mask & person_mask).sum()) / float(mask.sum())
            instances.append(
                VehicleInstance(
                    cls=COCO_VEHICLE_CLASSES[cls_id],
                    confidence=float(conf),
                    bbox=_bbox_from_points(points_px, width, height),
                    ground_points=project(points_px, homography),
                    occluded=occluded_ratio > PERSON_OCCLUSION_RATIO,
                )
            )
        return instances


class BackgroundSegmenter:
    """Trừ nền trên ảnh đã nắn về mặt sàn: mỗi vùng khác biệt đủ lớn là một xe."""

    min_threshold = 28

    def segment(
        self,
        image: np.ndarray,
        reference: np.ndarray,
        homography: np.ndarray,
        length_cm: float,
        depth_cm: float,
        vehicle_area_cm2: float,
    ) -> list[VehicleInstance]:
        height, width = image.shape[:2]
        if reference.shape[:2] != (height, width):
            reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)

        s, bw, bh, scale = birdseye_transform(length_cm, depth_cm, max_width_px=700)
        warp = s @ homography
        cur = cv2.warpPerspective(image, warp, (bw, bh)).astype(np.float32)
        ref = cv2.warpPerspective(reference, warp, (bw, bh)).astype(np.float32)
        valid = cv2.warpPerspective(np.full((height, width), 255, np.uint8), warp, (bw, bh)) > 0
        if valid.sum() < 100:
            return []

        # Bù chênh sáng tổng thể giữa lúc chụp nền và hiện tại (mây, đèn) trước khi so
        gain = (ref[valid].mean(axis=0) + 1.0) / (cur[valid].mean(axis=0) + 1.0)
        cur *= gain
        cur = cv2.GaussianBlur(cur, (5, 5), 0)
        ref = cv2.GaussianBlur(ref, (5, 5), 0)
        diff = np.abs(cur - ref).max(axis=2)
        diff[~valid] = 0
        diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(diff_u8[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = (diff_u8 > max(self.min_threshold, otsu)).astype(np.uint8)

        close_k = max(3, int(0.12 * np.sqrt(vehicle_area_cm2) * scale) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area_px = 0.25 * vehicle_area_cm2 * scale * scale
        to_ground = np.linalg.inv(s)
        to_image = np.linalg.inv(homography)
        instances: list[VehicleInstance] = []
        for label in range(1, count):
            area = stats[label, cv2.CC_STAT_AREA]
            if area < min_area_px:
                continue
            ys, xs = np.nonzero(labels == label)
            ground = project(_subsample(ys, xs), to_ground)
            points_px = project(ground, to_image)
            contrast = float(diff[labels == label].mean())
            instances.append(
                VehicleInstance(
                    cls="motorcycle",
                    # Không có điểm tin cậy như model - dùng độ tương phản với nền làm thước đo
                    confidence=float(min(1.0, contrast / 80.0)),
                    bbox=_bbox_from_points(points_px, width, height),
                    ground_points=ground,
                )
            )
        return instances
