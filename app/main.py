import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.deps import create_parking_analyzer
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.services.detector import LocalPlateDetector, RoboflowPlateDetector
from app.services.face import create_face_service
from app.services.ocr import PlateOCR
from app.services.recognition_service import PlateRecognitionService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        if settings.detector_backend == "roboflow":
            detector = RoboflowPlateDetector(
                api_key=settings.roboflow_api_key,
                model_id=settings.roboflow_model_id,
                api_url=settings.roboflow_api_url,
            )
            logger.info("Detector backend: roboflow (%s)", settings.roboflow_api_url)
        else:
            detector = LocalPlateDetector(settings.model_path)
            logger.info("Detector backend: local (%s)", settings.model_path)

        ocr = PlateOCR(lang=settings.ocr_lang)
        app.state.recognition_service = PlateRecognitionService(
            detector=detector,
            ocr=ocr,
            confidence_threshold=settings.detection_confidence_threshold,
        )
    except Exception:
        logger.exception(
            "Không thể khởi tạo detector (backend=%s), service sẽ trả 503 cho /api/v1/plate/recognize",
            settings.detector_backend,
        )
        app.state.recognition_service = None

    # Khởi tạo tách riêng: thiếu model khuôn mặt không được làm hỏng nhận diện biển số và ngược lại
    try:
        face_service = create_face_service(settings)
        app.state.face_service = face_service
        logger.info(
            "Face service: YuNet + %s, nguong khop %.3f",
            face_service.model_name,
            face_service.match_threshold,
        )
    except Exception:
        logger.exception("Không thể khởi tạo face service, /api/v1/face/* sẽ trả 503")
        app.state.face_service = None

    app.state.parking_analyzer = create_parking_analyzer()
    logger.info(
        "Parking analyzer: YOLO-seg %s (%s)",
        settings.parking_seg_model_path,
        "có sẵn" if app.state.parking_analyzer.yolo.available else "chưa tải - chỉ dùng được cách trừ nền",
    )

    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="UniPark+ AI Service", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    return app


app = create_app()
