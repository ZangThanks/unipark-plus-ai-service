"""Phát hiện + xác minh khuôn mặt cho luồng khách vãng lai.

Khách vãng lai không có ảnh từ trước nên KHÔNG có gì để train theo từng người - đây là bài toán
xác minh 1:1: khuôn mặt lúc ra có cùng người với khuôn mặt lúc vào không. Dùng model đã train sẵn:
  - YuNet (face_detection_yunet_2023mar.onnx): tìm khuôn mặt + 5 điểm mốc (mắt, mũi, miệng)
  - SFace (face_recognition_sface_2021dec.onnx): căn chỉnh khuôn mặt 112x112 theo điểm mốc
    (alignCrop) - và trích vector 128 chiều nếu chọn backend "sface"
  - ArcFace r50 (arcface_w600k_r50.onnx, InsightFace buffalo_l - mặc định): trích vector 512 chiều
    từ đúng ảnh đã căn chỉnh đó. Đo trên dataset 224 người nổi tiếng VN, ArcFace tách người lạ tốt
    hơn hẳn SFace: cosine khác người trung bình 0.027 so với 0.088, cùng FAR 0.1% thì từ chối
    nhầm 21% so với 55% (scripts/calibrate_face_threshold.py --dataset-dir dataset/faces_celeb).
Phần "train" thực tế là hiệu chỉnh ngưỡng cosine trên ảnh chụp từ chính ESP32-CAM của bãi
(scripts/calibrate_face_threshold.py).
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.utils.image import decode_image, encode_image_base64

SFACE_EMBEDDING_SIZE = 128
ARCFACE_EMBEDDING_SIZE = 512


class FaceModelUnavailableError(RuntimeError):
    pass


@dataclass
class FaceAnalysis:
    ok: bool
    face_count: int
    processing_time_ms: int
    reason: str | None = None
    score: float | None = None
    bbox: tuple[int, int, int, int] | None = None
    sharpness: float | None = None
    brightness: float | None = None
    embedding: list[float] | None = None
    face_image: str | None = None
    annotated_image: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class FaceVerification:
    score: float
    threshold: float
    matched: bool


class FaceService:
    def __init__(
        self,
        detector_path: str,
        recognizer_path: str,
        score_threshold: float = 0.8,
        min_face_size: int = 80,
        blur_threshold: float = 40.0,
        min_brightness: float = 40.0,
        max_brightness: float = 220.0,
        match_threshold: float = 0.55,
        arcface_path: str | None = None,
    ):
        for path in (detector_path, recognizer_path, arcface_path):
            if path and not Path(path).is_file():
                raise FaceModelUnavailableError(
                    f"Thiếu file model {path} - chạy scripts/download_face_models.py"
                )
        self._detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), score_threshold, 0.3, 5000)
        # SFace luôn được nạp vì alignCrop của nó căn chỉnh ảnh theo đúng mẫu 5 điểm mà ArcFace cần
        self._recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")
        self._arcface = cv2.dnn.readNetFromONNX(arcface_path) if arcface_path else None
        self.model_name = "ArcFace r50" if self._arcface is not None else "SFace"
        self.embedding_size = ARCFACE_EMBEDDING_SIZE if self._arcface is not None else SFACE_EMBEDDING_SIZE
        # setInputSize + detect của YuNet dùng chung trạng thái - request song song phải xếp hàng
        self._lock = threading.Lock()
        self.min_face_size = min_face_size
        self.blur_threshold = blur_threshold
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.match_threshold = match_threshold

    def analyze(self, raw_bytes: bytes) -> FaceAnalysis:
        """Tìm khuôn mặt rõ nhất trong ảnh, chấm chất lượng, trả vector đặc trưng nếu đạt."""
        started = time.perf_counter()
        image = decode_image(raw_bytes)
        if image is None:
            raise ValueError("Ảnh không hợp lệ hoặc không thể giải mã")

        height, width = image.shape[:2]
        with self._lock:
            self._detector.setInputSize((width, height))
            _, faces = self._detector.detect(image)

        def done(**kwargs) -> FaceAnalysis:
            elapsed = int((time.perf_counter() - started) * 1000)
            return FaceAnalysis(processing_time_ms=elapsed, **kwargs)

        if faces is None or len(faces) == 0:
            return done(ok=False, face_count=0, reason="Không thấy khuôn mặt - nhìn thẳng vào camera")

        # Mặt to nhất = người đứng sát camera nhất (khách đang làm thủ tục)
        faces = sorted(faces, key=lambda row: row[2] * row[3], reverse=True)
        face = faces[0]
        x, y, w, h = (int(v) for v in face[:4])
        bbox = (max(0, x), max(0, y), min(width, x + w), min(height, y + h))
        score = float(face[14])
        annotated = self._annotate(image, faces)

        # Mặt thứ 2 to gần bằng mặt chính = 2 người cùng đứng trước camera -> không biết ai là khách
        if len(faces) > 1 and faces[1][2] * faces[1][3] > 0.5 * w * h:
            return done(
                ok=False,
                face_count=len(faces),
                score=score,
                bbox=bbox,
                annotated_image=annotated,
                reason="Có nhiều người trong khung hình - chỉ 1 người đứng trước camera",
            )

        if min(w, h) < self.min_face_size:
            return done(
                ok=False,
                face_count=len(faces),
                score=score,
                bbox=bbox,
                annotated_image=annotated,
                reason=f"Khuôn mặt quá nhỏ ({min(w, h)}px) - lại gần camera hơn",
            )

        aligned = self._recognizer.alignCrop(image, face)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())

        reason = None
        if sharpness < self.blur_threshold:
            reason = "Ảnh bị mờ - giữ yên đầu trong 1 giây"
        elif brightness < self.min_brightness:
            reason = "Ảnh quá tối - cần thêm ánh sáng"
        elif brightness > self.max_brightness:
            reason = "Ảnh bị chói - tránh nguồn sáng chiếu thẳng"

        face_image = encode_image_base64(cv2.resize(aligned, (224, 224), interpolation=cv2.INTER_CUBIC))
        if reason:
            return done(
                ok=False,
                face_count=len(faces),
                score=score,
                bbox=bbox,
                sharpness=sharpness,
                brightness=brightness,
                face_image=face_image,
                annotated_image=annotated,
                reason=reason,
            )

        embedding = self._normalize(self._extract_feature(aligned))
        return done(
            ok=True,
            face_count=len(faces),
            score=score,
            bbox=bbox,
            sharpness=sharpness,
            brightness=brightness,
            embedding=embedding.tolist(),
            face_image=face_image,
            annotated_image=annotated,
        )

    def verify(self, embedding_a: list[float], embedding_b: list[float]) -> FaceVerification:
        """Cosine của 2 vector đã chuẩn hoá - càng gần 1 càng giống."""
        a = self._normalize(np.asarray(embedding_a, dtype=np.float32))
        b = self._normalize(np.asarray(embedding_b, dtype=np.float32))
        score = float(np.dot(a, b))
        return FaceVerification(score=score, threshold=self.match_threshold, matched=score >= self.match_threshold)

    def _extract_feature(self, aligned: np.ndarray) -> np.ndarray:
        if self._arcface is None:
            return self._recognizer.feature(aligned)
        # ArcFace InsightFace: RGB 112x112, chuẩn hoá (x - 127.5) / 127.5
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        # cv2.dnn.Net giữ trạng thái input giữa setInput và forward - request song song phải xếp hàng
        with self._lock:
            self._arcface.setInput(blob)
            return self._arcface.forward()

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        flat = np.asarray(vector, dtype=np.float32).reshape(-1)
        if flat.size != self.embedding_size:
            # Phiên gửi xe mở trước khi đổi model vẫn giữ vector của model cũ - không so được
            raise ValueError(
                f"Vector khuôn mặt phải có {self.embedding_size} chiều ({self.model_name}), nhận {flat.size}"
                " - có thể lưu bằng model khác"
            )
        norm = float(np.linalg.norm(flat))
        if norm == 0:
            raise ValueError("Vector khuôn mặt rỗng")
        return flat / norm

    @staticmethod
    def _annotate(image: np.ndarray, faces: np.ndarray) -> str:
        annotated = image.copy()
        for index, row in enumerate(faces):
            x, y, w, h = (int(v) for v in row[:4])
            color = (0, 200, 0) if index == 0 else (0, 165, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            for i in range(5):
                cv2.circle(annotated, (int(row[4 + 2 * i]), int(row[5 + 2 * i])), 2, (255, 0, 0), -1)
        return encode_image_base64(annotated)


def create_face_service(settings, base_dir: Path | None = None) -> FaceService:
    """Dựng FaceService từ Settings - dùng chung cho API và các script hiệu chỉnh."""

    def resolve(path: str) -> str:
        return str(base_dir / path) if base_dir else path

    use_arcface = settings.face_recognizer_backend.lower() == "arcface"
    return FaceService(
        detector_path=resolve(settings.face_detector_path),
        recognizer_path=resolve(settings.face_recognizer_path),
        arcface_path=resolve(settings.face_arcface_path) if use_arcface else None,
        score_threshold=settings.face_detection_score_threshold,
        min_face_size=settings.face_min_size,
        blur_threshold=settings.face_blur_threshold,
        min_brightness=settings.face_min_brightness,
        max_brightness=settings.face_max_brightness,
        match_threshold=settings.resolved_face_match_threshold,
    )
