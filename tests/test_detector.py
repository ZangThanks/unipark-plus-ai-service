import httpx
import numpy as np
import pytest

from app.services.detector import DetectorUnavailableError, RoboflowPlateDetector


def _fake_image() -> np.ndarray:
    return np.zeros((10, 10, 3), dtype=np.uint8)


def test_detect_converts_center_bbox_and_picks_highest_confidence(monkeypatch):
    def fake_post(url, **kwargs):
        assert url.endswith("unipark-license-plate/1")
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {"x": 100.0, "y": 80.0, "width": 40.0, "height": 20.0, "confidence": 0.55},
                    {"x": 50.0, "y": 50.0, "width": 20.0, "height": 20.0, "confidence": 0.9},
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    detector = RoboflowPlateDetector(
        api_key="key", model_id="workspace/unipark-license-plate/1", api_url="https://serverless.roboflow.com"
    )
    detection = detector.detect(_fake_image(), confidence_threshold=0.5)

    assert detection is not None
    assert detection.confidence == pytest.approx(0.9)
    assert detection.bbox == (40, 40, 60, 60)


def test_detect_filters_below_confidence_threshold(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(
            200,
            json={"predictions": [{"x": 100.0, "y": 80.0, "width": 40.0, "height": 20.0, "confidence": 0.3}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    detector = RoboflowPlateDetector(api_key="key", model_id="project/1", api_url="https://serverless.roboflow.com")
    detection = detector.detect(_fake_image(), confidence_threshold=0.5)

    assert detection is None


def test_detect_raises_detector_unavailable_on_http_error(monkeypatch):
    def fake_post(url, **kwargs):
        raise httpx.ConnectError("connection failed", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)

    detector = RoboflowPlateDetector(api_key="key", model_id="project/1", api_url="https://serverless.roboflow.com")

    with pytest.raises(DetectorUnavailableError):
        detector.detect(_fake_image(), confidence_threshold=0.5)
