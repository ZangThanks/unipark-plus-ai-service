import base64
from dataclasses import dataclass
from typing import Protocol

import cv2
import httpx
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float


class DetectorUnavailableError(Exception):
    """Raised when the detection backend fails to respond (e.g. Roboflow API errors)."""


class PlateDetector(Protocol):
    def detect(self, image: np.ndarray, confidence_threshold: float) -> Detection | None: ...


class LocalPlateDetector:
    """Wraps a local YOLO (v8/v11) .pt checkpoint trained to detect license plate bounding boxes."""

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


class RoboflowPlateDetector:
    """Calls a Roboflow-hosted model version (Hosted Inference API) to detect license plate boxes."""

    def __init__(self, api_key: str, model_id: str, api_url: str) -> None:
        # model_id may be given as "workspace/project/version" (như trong URL dashboard Roboflow)
        # hoặc "project/version" — endpoint hosted inference chỉ nhận project/version.
        project_and_version = "/".join(model_id.split("/")[-2:])
        self._api_key = api_key
        self._endpoint = f"{api_url.rstrip('/')}/{project_and_version}"

    def detect(self, image: np.ndarray, confidence_threshold: float) -> Detection | None:
        """Return the highest-confidence plate detection above the threshold, or None."""
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise DetectorUnavailableError("Không encode được ảnh để gửi Roboflow API")
        image_b64 = base64.b64encode(encoded.tobytes())

        try:
            response = httpx.post(
                self._endpoint,
                params={"api_key": self._api_key},
                content=image_b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=10.0,
            )
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPError as exc:
            raise DetectorUnavailableError(f"Không gọi được Roboflow API: {exc}") from exc

        predictions = [
            p for p in result.get("predictions", []) if p["confidence"] >= confidence_threshold
        ]
        if not predictions:
            return None

        best = max(predictions, key=lambda p: p["confidence"])
        half_w, half_h = best["width"] / 2, best["height"] / 2
        x1, y1 = best["x"] - half_w, best["y"] - half_h
        x2, y2 = best["x"] + half_w, best["y"] + half_h

        return Detection(bbox=(int(x1), int(y1), int(x2), int(y2)), confidence=float(best["confidence"]))
