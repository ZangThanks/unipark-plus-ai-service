from fastapi import HTTPException, Request

from app.core.config import get_settings
from app.services.face import FaceService
from app.services.parking.analyzer import ParkingAnalyzer
from app.services.recognition_service import PlateRecognitionService


def get_recognition_service(request: Request) -> PlateRecognitionService:
    service = getattr(request.app.state, "recognition_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model chưa sẵn sàng, kiểm tra cấu hình detector (DETECTOR_BACKEND/ROBOFLOW_*/MODEL_PATH)",
        )
    return service


def get_face_service(request: Request) -> FaceService:
    service = getattr(request.app.state, "face_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model khuôn mặt chưa sẵn sàng - chạy scripts/download_face_models.py (FACE_DETECTOR_PATH/FACE_RECOGNIZER_PATH)",
        )
    return service


def is_face_model_loaded(request: Request) -> bool:
    return getattr(request.app.state, "face_service", None) is not None


def is_model_loaded(request: Request) -> bool:
    return getattr(request.app.state, "recognition_service", None) is not None


def create_parking_analyzer() -> ParkingAnalyzer:
    settings = get_settings()
    return ParkingAnalyzer(
        seg_model_path=settings.parking_seg_model_path,
        seg_confidence=settings.parking_seg_confidence,
        seg_imgsz=settings.parking_seg_imgsz,
        face_detector_path=settings.face_detector_path,
    )


def get_parking_analyzer(request: Request) -> ParkingAnalyzer:
    # Model YOLO-seg nạp lười ở lần phân tích đầu - thiếu model vẫn chạy được cách trừ nền
    analyzer = getattr(request.app.state, "parking_analyzer", None)
    if analyzer is None:
        analyzer = create_parking_analyzer()
        request.app.state.parking_analyzer = analyzer
    return analyzer


def is_parking_model_available(request: Request) -> bool:
    analyzer = getattr(request.app.state, "parking_analyzer", None)
    return analyzer.yolo.available if analyzer is not None else False
