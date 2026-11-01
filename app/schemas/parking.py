from typing import Literal

from pydantic import BaseModel, Field, field_validator

Point = tuple[float, float]


class CellConfig(BaseModel):
    index: int
    row: int
    col: int
    polygon: list[Point] = Field(min_length=3, description="Đa giác ô trên sàn (cm)")
    heading_deg: float = Field(description="Hướng chuẩn của trục xe trong ô, đo từ trục x dọc hàng")
    disabled: bool = Field(default=False, description="Ô cấm đậu")


class ZoneGeometry(BaseModel):
    image_quad: list[Point] = Field(
        min_length=4,
        max_length=4,
        description="4 góc vùng trên ảnh, chuẩn hoá 0..1: gần-trái, gần-phải, xa-phải, xa-trái (gần = phía camera)",
    )
    length_cm: float = Field(gt=0, description="Chiều dài vùng dọc theo hàng")
    depth_cm: float = Field(gt=0, description="Chiều sâu vùng tính từ mép phía camera")

    @field_validator("image_quad")
    @classmethod
    def _normalized(cls, value: list[Point]) -> list[Point]:
        for u, v in value:
            if not (-0.5 <= u <= 1.5 and -0.5 <= v <= 1.5):
                raise ValueError("image_quad phải là toạ độ chuẩn hoá 0..1")
        return value


class ZoneConfig(ZoneGeometry):
    cells: list[CellConfig] = Field(min_length=1)
    vehicle_length_cm: float = Field(default=190, gt=0)
    vehicle_width_cm: float = Field(default=70, gt=0)
    camera_foot_cm: Point | None = Field(
        default=None, description="Chân camera trên sàn (cm) - bỏ trống thì coi như ở giữa, lùi sau mép gần 1 lần chiều sâu"
    )
    detector: Literal["auto", "yolo", "background"] = "auto"
    angle_gain: float = Field(default=1.0, gt=0, le=3, description="Hệ số hiệu chỉnh góc đo từ thực nghiệm")
    angle_tolerance_deg: float = Field(default=15, gt=0, description="Chỉ để tô màu ảnh minh hoạ")
    return_overlay: bool = True
    blur_faces: bool = True


class DeviationMetricsOut(BaseModel):
    d_theta: float
    signed_dev: float
    lateral: float
    outside: float
    neighbor: float
    aisle: float
    no_parking: bool


class VehicleOut(BaseModel):
    id: int
    cls: str
    confidence: float
    bbox: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    heading_deg: float
    elongation: float
    reliable: bool = Field(description="Đủ tin cậy để kết luận hướng (vết đủ dài, không bị người che)")
    occluded: bool
    center_cm: Point
    footprint_cm: list[Point]
    cell_index: int | None
    row: int | None
    col: int | None
    metrics: DeviationMetricsOut | None


class RowConsensusOut(BaseModel):
    row: int
    count: int
    median_dev_deg: float | None
    mad_deg: float | None


class ParkingAnalysisResponse(BaseModel):
    success: bool
    message: str | None = None
    detector_used: Literal["yolo", "background", "none"]
    image_size: tuple[int, int]
    vehicles: list[VehicleOut]
    rows: list[RowConsensusOut]
    brightness: float
    overlay_image: str | None = None
    birdseye_image: str | None = None
    processing_time_ms: int


class CheckSegment(BaseModel):
    a: Point
    b: Point
    distance_cm: float = Field(gt=0)


class CalibrateConfig(ZoneGeometry):
    cells: list[CellConfig] = Field(default_factory=list)
    check_segments: list[CheckSegment] = Field(default_factory=list, description="Đoạn có độ dài thật đã biết để đo sai số")


class CheckSegmentResult(BaseModel):
    distance_cm: float
    measured_cm: float
    error_cm: float


class CalibrateResponse(BaseModel):
    homography: list[list[float]]
    image_size: tuple[int, int]
    birdseye_image: str
    overlay_image: str
    checks: list[CheckSegmentResult]
    max_error_cm: float | None


class DriftResponse(BaseModel):
    ok: bool
    message: str | None = None
    shift_px: float | None = None
    inliers: int
    matches: int
    suggested_quad: list[Point] | None = None
