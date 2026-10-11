from fastapi import HTTPException, Request

from app.services.face import FaceService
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
