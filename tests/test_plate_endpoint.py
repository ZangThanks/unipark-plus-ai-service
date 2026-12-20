import io

from app.api.v1.deps import get_recognition_service
from app.services.detector import Detection, DetectorUnavailableError
from app.services.recognition_service import RecognitionResult


class FakeRecognitionService:
    def __init__(self, result: RecognitionResult):
        self._result = result

    def recognize(self, raw_bytes: bytes) -> RecognitionResult:
        if raw_bytes == b"invalid":
            raise ValueError("Ảnh không hợp lệ hoặc không thể giải mã")
        if raw_bytes == b"roboflow-down":
            raise DetectorUnavailableError("Không gọi được Roboflow API")
        return self._result


def _upload_file():
    return {"image": ("car.jpg", io.BytesIO(b"fake-image-bytes"), "image/jpeg")}


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recognize_success(app, client):
    result = RecognitionResult(
        success=True,
        plate_text="51H-123.45",
        ocr_confidence=0.93,
        detection=Detection(bbox=(10, 20, 100, 60), confidence=0.97),
        processing_time_ms=120,
    )
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)

    response = client.post("/api/v1/plate/recognize", files=_upload_file())

    app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["plate_text"] == "51H-123.45"
    assert body["detection"]["bbox"] == [10, 20, 100, 60]
    assert body["validation"] == {"format_valid": True, "requires_retry": False, "reason": None}


def test_incomplete_plate_does_not_leak_as_usable_text(app, client):
    result = RecognitionResult(
        success=False, plate_text="036.58", ocr_confidence=0.999944,
        detection=Detection(bbox=(10, 20, 100, 60), confidence=0.90),
        processing_time_ms=100, reason="INCOMPLETE_PLATE",
    )
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)
    body = client.post("/api/v1/plate/recognize", files=_upload_file()).json()
    assert body["success"] is False
    assert body["plate_text"] is None
    assert body["confidence"] == 0.999944
    assert body["detection"]["confidence"] == 0.90
    assert body["validation"] == {
        "format_valid": False, "requires_retry": True, "reason": "INCOMPLETE_PLATE",
    }


def test_recognize_success_includes_annotated_image(app, client):
    result = RecognitionResult(
        success=True,
        plate_text="51H-123.45",
        ocr_confidence=0.93,
        detection=Detection(bbox=(10, 20, 100, 60), confidence=0.97),
        processing_time_ms=120,
        annotated_image="data:image/jpeg;base64,AAAA",
    )
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)

    response = client.post("/api/v1/plate/recognize", files=_upload_file())

    app.dependency_overrides.clear()
    body = response.json()
    assert body["annotated_image"] == "data:image/jpeg;base64,AAAA"


def test_recognize_no_detection(app, client):
    result = RecognitionResult(
        success=False,
        plate_text=None,
        ocr_confidence=None,
        detection=None,
        processing_time_ms=80,
        message="Không phát hiện được biển số",
    )
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)

    response = client.post("/api/v1/plate/recognize", files=_upload_file())

    app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is False
    assert body["plate_text"] is None
    assert body["annotated_image"] is None


def test_recognize_invalid_image_returns_400(app, client):
    result = RecognitionResult(success=False, plate_text=None, ocr_confidence=None, detection=None, processing_time_ms=0)
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)

    response = client.post(
        "/api/v1/plate/recognize",
        files={"image": ("bad.jpg", io.BytesIO(b"invalid"), "image/jpeg")},
    )

    app.dependency_overrides.clear()
    assert response.status_code == 400


def test_recognize_returns_502_when_detector_unavailable(app, client):
    result = RecognitionResult(success=False, plate_text=None, ocr_confidence=None, detection=None, processing_time_ms=0)
    app.dependency_overrides[get_recognition_service] = lambda: FakeRecognitionService(result)

    response = client.post(
        "/api/v1/plate/recognize",
        files={"image": ("car.jpg", io.BytesIO(b"roboflow-down"), "image/jpeg")},
    )

    app.dependency_overrides.clear()
    assert response.status_code == 502


def test_recognize_returns_503_when_model_not_loaded(app, client):
    # Giả lập trường hợp lifespan load model thất bại, bất kể môi trường máy chạy test
    # có sẵn model thật (models/plate_detector.pt) hay không.
    app.state.recognition_service = None

    response = client.post("/api/v1/plate/recognize", files=_upload_file())

    assert response.status_code == 503
