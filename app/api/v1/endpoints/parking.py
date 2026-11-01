import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import TypeAdapter, ValidationError

from app.api.v1.deps import get_parking_analyzer, get_recognition_service
from app.schemas.plate import DetectionInfo, PlateRecognitionResponse
from app.schemas.parking import (
    CalibrateConfig,
    CalibrateResponse,
    DriftResponse,
    ParkingAnalysisResponse,
    Point,
    ZoneConfig,
)
from app.services.detector import DetectorUnavailableError
from app.services.parking.analyzer import ParkingAnalyzer, crop_vehicle
from app.services.recognition_service import PlateRecognitionService

router = APIRouter()

_quad_adapter = TypeAdapter(list[Point])
_bbox_adapter = TypeAdapter(tuple[float, float, float, float])


def _parse(model, raw: str):
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json(include_url=False))) from exc


@router.post("/parking/analyze", response_model=ParkingAnalysisResponse)
def analyze_parking(
    image: UploadFile = File(..., description="Ảnh từ camera giám sát"),
    config: str = Form(..., description="ZoneConfig dạng JSON"),
    reference: UploadFile | None = File(None, description="Ảnh nền lúc vùng trống (bắt buộc với detector=background)"),
    analyzer: ParkingAnalyzer = Depends(get_parking_analyzer),
) -> ParkingAnalysisResponse:
    cfg = _parse(ZoneConfig, config)
    reference_bytes = reference.file.read() if reference is not None else None
    try:
        return analyzer.analyze(image.file.read(), cfg, reference_bytes or None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/parking/calibrate", response_model=CalibrateResponse)
def calibrate_parking(
    image: UploadFile = File(...),
    config: str = Form(..., description="CalibrateConfig dạng JSON"),
    analyzer: ParkingAnalyzer = Depends(get_parking_analyzer),
) -> CalibrateResponse:
    cfg = _parse(CalibrateConfig, config)
    try:
        return analyzer.calibrate(image.file.read(), cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/parking/drift", response_model=DriftResponse)
def detect_drift(
    image: UploadFile = File(...),
    reference: UploadFile = File(..., description="Ảnh chụp lúc hiệu chỉnh"),
    image_quad: str = Form(..., description="4 góc vùng chuẩn hoá, JSON [[u,v],...]"),
    analyzer: ParkingAnalyzer = Depends(get_parking_analyzer),
) -> DriftResponse:
    try:
        quad = _quad_adapter.validate_json(image_quad)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="image_quad phải là mảng 4 điểm [u, v]") from exc
    if len(quad) != 4:
        raise HTTPException(status_code=422, detail="image_quad phải có đúng 4 điểm")
    try:
        return analyzer.drift(image.file.read(), reference.file.read(), quad)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/parking/plate", response_model=PlateRecognitionResponse)
def recognize_vehicle_plate(
    image: UploadFile = File(..., description="Ảnh độ phân giải cao (UXGA) của vùng giám sát"),
    bbox_norm: str = Form(..., description="Khung xe chuẩn hoá 0..1 [x1, y1, x2, y2] lấy từ /parking/analyze"),
    expand: float = Form(0.2, ge=0, le=1),
    service: PlateRecognitionService = Depends(get_recognition_service),
) -> PlateRecognitionResponse:
    """Một khung hình có nhiều xe - cắt đúng xe đang vi phạm rồi mới đọc biển số."""
    try:
        box_norm = _bbox_adapter.validate_json(bbox_norm)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="bbox_norm phải là [x1, y1, x2, y2]") from exc
    try:
        result = service.recognize(crop_vehicle(image.file.read(), box_norm, expand))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return PlateRecognitionResponse(
        success=result.success,
        plate_text=result.plate_text,
        confidence=result.ocr_confidence,
        detection=DetectionInfo(bbox=result.detection.bbox, confidence=result.detection.confidence) if result.detection else None,
        processing_time_ms=result.processing_time_ms,
        message=result.message,
        annotated_image=result.annotated_image,
    )
