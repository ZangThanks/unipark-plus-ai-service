from pydantic import BaseModel, Field


class FaceAnalysisResponse(BaseModel):
    ok: bool = Field(description="Có đúng 1 khuôn mặt đạt chất lượng để lưu/so khớp hay không")
    face_count: int
    reason: str | None = Field(default=None, description="Lý do chưa đạt - hiện thẳng cho người dùng")
    score: float | None = Field(default=None, description="Độ tin cậy phát hiện khuôn mặt (YuNet)")
    bbox: tuple[int, int, int, int] | None = None
    sharpness: float | None = None
    brightness: float | None = None
    embedding: list[float] | None = Field(default=None, description="Vector đã chuẩn hoá L2 (ArcFace 512 chiều, SFace 128 chiều)")
    face_image: str | None = Field(default=None, description="Ảnh khuôn mặt đã căn chỉnh (data URI)")
    annotated_image: str | None = Field(default=None, description="Ảnh gốc có khung khuôn mặt (data URI)")
    processing_time_ms: int


class FaceVerifyRequest(BaseModel):
    embedding_a: list[float]
    embedding_b: list[float]


class FaceVerifyResponse(BaseModel):
    score: float = Field(description="Cosine giữa 2 vector, càng gần 1 càng giống")
    threshold: float
    matched: bool
