import time
from dataclasses import dataclass

from app.services.detector import Detection, PlateDetector
from app.services.ocr import PlateOCR
from app.utils.image import decode_image, draw_bbox, encode_image_base64, prepare_plate_crop
from app.utils.plate_format import normalize_plate_text, plate_error


@dataclass
class RecognitionResult:
    success: bool
    plate_text: str | None
    ocr_confidence: float | None
    detection: Detection | None
    processing_time_ms: int
    message: str | None = None
    annotated_image: str | None = None
    reason: str | None = None


class PlateRecognitionService:
    """Orchestrates detect -> crop -> preprocess -> OCR -> normalize."""

    def __init__(self, detector: PlateDetector, ocr: PlateOCR, confidence_threshold: float) -> None:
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
                reason="NO_DETECTION",
            )

        annotated_image = encode_image_base64(draw_bbox(image, detection.bbox))

        cropped = prepare_plate_crop(image, detection.bbox)
        if cropped is None:
            return RecognitionResult(
                success=False,
                plate_text=None,
                ocr_confidence=None,
                detection=detection,
                processing_time_ms=self._elapsed_ms(started_at),
                reason="INVALID_CROP",
                message="Vùng biển số quá nhỏ hoặc không hợp lệ",
                annotated_image=annotated_image,
            )

        raw_text, ocr_confidence = self._ocr.recognize(cropped)
        plate_text = normalize_plate_text(raw_text)

        error = plate_error(plate_text)
        if error:
            return RecognitionResult(
                success=False,
                plate_text=None,
                ocr_confidence=ocr_confidence,
                detection=detection,
                processing_time_ms=self._elapsed_ms(started_at),
                reason=error,
                message="Không đọc đủ biển số hoặc sai định dạng, vui lòng chụp lại",
                annotated_image=annotated_image,
            )

        return RecognitionResult(
            success=True,
            plate_text=plate_text,
            ocr_confidence=ocr_confidence,
            detection=detection,
            processing_time_ms=self._elapsed_ms(started_at),
            annotated_image=annotated_image,
        )

    @staticmethod
    def _elapsed_ms(started_at: float) -> int:
        return int((time.perf_counter() - started_at) * 1000)
