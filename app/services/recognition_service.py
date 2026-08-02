import time
from dataclasses import dataclass

from app.services.detector import Detection, YOLOv8PlateDetector
from app.services.ocr import PlateOCR
from app.utils.image import crop_with_padding, decode_image, upscale_if_small
from app.utils.plate_format import normalize_plate_text


@dataclass
class RecognitionResult:
    success: bool
    plate_text: str | None
    ocr_confidence: float | None
    detection: Detection | None
    processing_time_ms: int
    message: str | None = None


class PlateRecognitionService:
    """Orchestrates detect -> crop -> preprocess -> OCR -> normalize."""

    def __init__(self, detector: YOLOv8PlateDetector, ocr: PlateOCR, confidence_threshold: float) -> None:
        self._detector = detector
        self._ocr = ocr
        self._confidence_threshold = confidence_threshold

    def recognize(self, raw_bytes: bytes) -> RecognitionResult:
        started_at = time.perf_counter()

        image = decode_image(raw_bytes)
        if image is None:
            raise ValueError("Ảnh không hợp lệ hoặc không thể giải mã")

        detection = self._detector.detect(image, self._confidence_threshold)
        if detection is None:
            return RecognitionResult(
                success=False,
                plate_text=None,
                ocr_confidence=None,
                detection=None,
                processing_time_ms=self._elapsed_ms(started_at),
                message="Không phát hiện được biển số",
            )

        cropped = crop_with_padding(image, detection.bbox)
        cropped = upscale_if_small(cropped)

        raw_text, ocr_confidence = self._ocr.recognize(cropped)
        plate_text = normalize_plate_text(raw_text)

        if not plate_text:
            return RecognitionResult(
                success=False,
                plate_text=None,
                ocr_confidence=ocr_confidence,
                detection=detection,
                processing_time_ms=self._elapsed_ms(started_at),
                message="Phát hiện được vùng biển số nhưng không đọc được ký tự",
            )

        return RecognitionResult(
            success=True,
            plate_text=plate_text,
            ocr_confidence=ocr_confidence,
            detection=detection,
            processing_time_ms=self._elapsed_ms(started_at),
        )

    @staticmethod
    def _elapsed_ms(started_at: float) -> int:
        return int((time.perf_counter() - started_at) * 1000)
