from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", protected_namespaces=())

    detector_backend: str = "roboflow"  # "roboflow" | "local"

    model_path: str = "models/plate_detector.pt"

    roboflow_api_key: str = ""
    roboflow_model_id: str = ""  # "workspace/project/version"
    roboflow_api_url: str = "https://serverless.roboflow.com"

    detection_confidence_threshold: float = 0.5
    ocr_lang: str = "en"

    # Khuôn mặt (luồng khách vãng lai) - tải model bằng scripts/download_face_models.py
    face_detector_path: str = "models/face_detection_yunet_2023mar.onnx"
    # SFace luôn cần (dùng để căn chỉnh khuôn mặt), kể cả khi trích vector bằng ArcFace
    face_recognizer_path: str = "models/face_recognition_sface_2021dec.onnx"
    face_recognizer_backend: str = "arcface"  # "arcface" (vector 512) | "sface" (vector 128)
    face_arcface_path: str = "models/arcface_w600k_r50.onnx"
    face_detection_score_threshold: float = 0.8
    face_min_size: int = 80
    face_blur_threshold: float = 40.0
    face_min_brightness: float = 40.0
    face_max_brightness: float = 220.0
    # Bỏ trống = ngưỡng mặc định theo model (resolved_face_match_threshold). Thang điểm cosine của
    # 2 model khác nhau nên đổi model phải đổi ngưỡng. Hiệu chỉnh bằng scripts/calibrate_face_threshold.py
    face_match_threshold: float | None = None

    # Giám sát đậu xe - YOLO-seg COCO, tải bằng scripts/download_parking_model.py. Thiếu model thì
    # vùng nào có ảnh nền vẫn phân tích được bằng cách trừ nền.
    parking_seg_model_path: str = "models/yolo11n-seg.pt"
    parking_seg_confidence: float = 0.35
    parking_seg_imgsz: int = 640

    allowed_origins: str = "http://localhost:3000"
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def resolved_face_match_threshold(self) -> float:
        if self.face_match_threshold is not None:
            return self.face_match_threshold
        # ArcFace: đo trên 224 người nổi tiếng VN, 0.45 cho FAR ~0.009% (người lạ trung bình 0.027).
        # SFace: 0.363 (ngưỡng OpenCV công bố trên LFW) nhận nhầm người lạ với ảnh ESP32-CAM
        # (cùng người 0.84-0.93, khác người 0.34-0.39) nên dùng 0.55.
        return 0.45 if self.face_recognizer_backend.lower() == "arcface" else 0.55

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
