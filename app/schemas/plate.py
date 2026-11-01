from pydantic import BaseModel


class DetectionInfo(BaseModel):
    bbox: tuple[int, int, int, int]
    confidence: float


class PlateRecognitionResponse(BaseModel):
    success: bool
    plate_text: str | None = None
    confidence: float | None = None
    detection: DetectionInfo | None = None
    processing_time_ms: int
    message: str | None = None
    annotated_image: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    face_model_loaded: bool = False
    parking_model_available: bool = False
