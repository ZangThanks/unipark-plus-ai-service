import io
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.api.v1.deps import get_face_service
from app.services.face import FaceAnalysis, FaceService, FaceVerification

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DETECTOR = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
ARCFACE = MODELS_DIR / "arcface_w600k_r50.onnx"


class FakeFaceService:
    def __init__(self, analysis: FaceAnalysis):
        self._analysis = analysis

    def analyze(self, raw_bytes: bytes) -> FaceAnalysis:
        if raw_bytes == b"invalid":
            raise ValueError("Ảnh không hợp lệ hoặc không thể giải mã")
        return self._analysis

    def verify(self, embedding_a, embedding_b) -> FaceVerification:
        if len(embedding_a) != 128:
            raise ValueError("Vector khuôn mặt phải có 128 chiều")
        score = float(np.dot(embedding_a, embedding_b))
        return FaceVerification(score=score, threshold=0.363, matched=score >= 0.363)


def _upload(data: bytes = b"fake-image-bytes"):
    return {"image": ("face.jpg", io.BytesIO(data), "image/jpeg")}


def test_analyze_ok_returns_embedding(app, client):
    analysis = FaceAnalysis(
        ok=True,
        face_count=1,
        processing_time_ms=40,
        score=0.93,
        bbox=(10, 20, 110, 140),
        sharpness=300.0,
        brightness=120.0,
        embedding=[0.1] * 128,
        face_image="data:image/jpeg;base64,AAAA",
    )
    app.dependency_overrides[get_face_service] = lambda: FakeFaceService(analysis)

    response = client.post("/api/v1/face/analyze", files=_upload())

    app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert len(body["embedding"]) == 128
    assert body["bbox"] == [10, 20, 110, 140]


def test_analyze_not_ok_returns_reason_without_embedding(app, client):
    analysis = FaceAnalysis(ok=False, face_count=0, processing_time_ms=12, reason="Không thấy khuôn mặt")
    app.dependency_overrides[get_face_service] = lambda: FakeFaceService(analysis)

    response = client.post("/api/v1/face/analyze", files=_upload())

    app.dependency_overrides.clear()
    body = response.json()
    assert body["ok"] is False
    assert body["reason"] == "Không thấy khuôn mặt"
    assert body["embedding"] is None


def test_analyze_invalid_image_returns_400(app, client):
    app.dependency_overrides[get_face_service] = lambda: FakeFaceService(
        FaceAnalysis(ok=False, face_count=0, processing_time_ms=0)
    )

    response = client.post("/api/v1/face/analyze", files=_upload(b"invalid"))

    app.dependency_overrides.clear()
    assert response.status_code == 400


def test_verify_matched_and_wrong_size(app, client):
    app.dependency_overrides[get_face_service] = lambda: FakeFaceService(
        FaceAnalysis(ok=False, face_count=0, processing_time_ms=0)
    )
    vector = [1 / np.sqrt(128)] * 128

    ok = client.post("/api/v1/face/verify", json={"embedding_a": vector, "embedding_b": vector})
    bad = client.post("/api/v1/face/verify", json={"embedding_a": [1.0], "embedding_b": vector})

    app.dependency_overrides.clear()
    assert ok.status_code == 200
    assert ok.json()["matched"] is True
    assert bad.status_code == 400


def test_face_endpoint_503_when_service_missing(app, client):
    app.state.face_service = None
    response = client.post("/api/v1/face/analyze", files=_upload())
    assert response.status_code == 503


@pytest.mark.skipif(not (DETECTOR.is_file() and RECOGNIZER.is_file()), reason="Chưa tải model khuôn mặt")
def test_real_models_reject_image_without_face():
    service = FaceService(str(DETECTOR), str(RECOGNIZER))
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    raw = cv2.imencode(".jpg", blank)[1].tobytes()

    result = service.analyze(raw)

    assert result.ok is False
    assert result.face_count == 0
    assert result.embedding is None


@pytest.mark.skipif(not (DETECTOR.is_file() and RECOGNIZER.is_file()), reason="Chưa tải model khuôn mặt")
def test_real_models_verify_is_symmetric_cosine():
    service = FaceService(str(DETECTOR), str(RECOGNIZER))
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=128).tolist(), rng.normal(size=128).tolist()

    assert service.verify(a, a).matched is True
    assert service.verify(a, b).score == pytest.approx(service.verify(b, a).score)


@pytest.mark.skipif(
    not (DETECTOR.is_file() and RECOGNIZER.is_file() and ARCFACE.is_file()), reason="Chưa tải model ArcFace"
)
def test_arcface_uses_512_vectors_and_rejects_old_sface_vectors():
    service = FaceService(str(DETECTOR), str(RECOGNIZER), arcface_path=str(ARCFACE), match_threshold=0.45)
    rng = np.random.default_rng(1)
    a = rng.normal(size=512).tolist()

    assert service.model_name == "ArcFace r50"
    assert service.embedding_size == 512
    assert service.verify(a, a).matched is True
    # Phiên mở bằng SFace (128 chiều) không được so lẫn với vector ArcFace
    with pytest.raises(ValueError):
        service.verify(a, rng.normal(size=128).tolist())

    feature = service._extract_feature(np.full((112, 112, 3), 128, dtype=np.uint8))
    assert np.asarray(feature).size == 512
