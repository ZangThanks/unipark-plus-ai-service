from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float


class YOLOv8PlateDetector:
    """Wraps a YOLOv8 model trained to detect license plate bounding boxes."""

    def __init__(self, model_path: str) -> None:
        self._model = YOLO(model_path)

    def detect(self, image: np.ndarray, confidence_threshold: float) -> Detection | None:
        """Return the highest-confidence plate detection above the threshold, or None."""
        results = self._model.predict(image, conf=confidence_threshold, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        best_index = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_index].tolist()
        confidence = float(boxes.conf[best_index])

        return Detection(bbox=(int(x1), int(y1), int(x2), int(y2)), confidence=confidence)
