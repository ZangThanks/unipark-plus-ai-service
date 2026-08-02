import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.services.detector import YOLOv8PlateDetector
from app.services.ocr import PlateOCR
from app.services.recognition_service import PlateRecognitionService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        detector = YOLOv8PlateDetector(settings.model_path)
        ocr = PlateOCR(lang=settings.ocr_lang)
        app.state.recognition_service = PlateRecognitionService(
            detector=detector,
            ocr=ocr,
            confidence_threshold=settings.detection_confidence_threshold,
        )
        logger.info("Model loaded from %s", settings.model_path)
    except Exception:
        logger.exception("Không thể load model từ %s, service sẽ trả 503 cho /api/v1/plate/recognize", settings.model_path)
        app.state.recognition_service = None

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
