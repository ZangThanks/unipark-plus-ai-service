from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from app.services.recognition_service import RecognitionResult


class DetectionInfo(BaseModel):
    bbox: tuple[int, int, int, int]
    confidence: float


class PlateValidation(BaseModel):
    format_valid: bool
    requires_retry: bool
    reason: str | None


class PlateRecognitionResponse(BaseModel):
    success: bool
    plate_text: str | None = None
    confidence: float | None = None
    detection: DetectionInfo | None = None
    processing_time_ms: int
    message: str | None = None
    annotated_image: str | None = None
    validation: PlateValidation

    @classmethod
    def from_result(cls, result: "RecognitionResult") -> "PlateRecognitionResponse":
        detected = result.detection
        return cls(
            success=result.success,
            plate_text=result.plate_text if result.success else None,
            confidence=result.ocr_confidence,
            detection=DetectionInfo(bbox=detected.bbox, confidence=detected.confidence) if detected else None,
            processing_time_ms=result.processing_time_ms,
            message=result.message,
            annotated_image=result.annotated_image,
            validation=PlateValidation(
                format_valid=result.success,
                requires_retry=not result.success,
                reason=result.reason,
            ),
        )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    face_model_loaded: bool = False
    parking_model_available: bool = False
