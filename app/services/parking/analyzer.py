"""Phân tích một ảnh camera giám sát: tách xe → chiếu xuống sàn → hướng xe (PCA) → độ lệch so với ô.

Service không giữ trạng thái giữa các lần gọi: theo dõi theo thời gian, ân hạn, trừ điểm nằm ở core.
Ngưỡng nghiệp vụ (bao nhiêu độ là vi phạm) cũng do core quyết định - ở đây chỉ trả số đo thô.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import Polygon, box

from app.schemas.parking import (
    CalibrateConfig,
    CalibrateResponse,
    CheckSegmentResult,
    DeviationMetricsOut,
    DriftResponse,
    ParkingAnalysisResponse,
    RowConsensusOut,
    VehicleOut,
    ZoneConfig,
)
from app.services.parking.geometry import (
    CellGeom,
    assign_cell,
    birdseye_transform,
    build_cells,
    cells_union,
    deviation_metrics,
    fit_footprint,
    ground_homography,
    principal_axis,
    project,
    quad_to_pixels,
)
from app.services.parking.segmenters import (
    BackgroundSegmenter,
    SegmenterUnavailableError,
    VehicleInstance,
    YoloVehicleSegmenter,
)
from app.utils.image import decode_image, encode_image_base64, encode_image_webp_base64

logger = logging.getLogger(__name__)

# BGR - cùng bảng màu iOS với app
GREEN = (89, 199, 52)
ORANGE = (0, 149, 255)
RED = (48, 59, 255)
WHITE = (240, 240, 240)
DARK = (30, 30, 30)
CELL_LINE = (235, 225, 210)

MIN_ELONGATION = 1.5
MIN_EXTENT_RATIO = 0.4
DUPLICATE_IOU = 0.5


def _decode_or_raise(raw: bytes, label: str) -> np.ndarray:
    image = decode_image(raw)
    if image is None:
        raise ValueError(f"{label} không hợp lệ hoặc không thể giải mã")
    return image


def _polygon_iou(a: Polygon, b: Polygon) -> float:
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], degree: bool = False) -> None:
    """Nhãn chữ có nền tối; font Hershey không có ký tự ° nên vẽ vòng tròn nhỏ thay."""
    scale = max(0.45, img.shape[1] / 1600)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    extra = int(th * 0.6) if degree else 0
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + extra + 6, y + base + 2), DARK, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    if degree:
        cv2.circle(img, (x + tw + extra // 2 + 2, y - th + 3), max(2, extra // 3), color, max(1, thickness - 1), cv2.LINE_AA)


def _color_for(vehicle: VehicleOut, tolerance: float) -> tuple[int, int, int]:
    m = vehicle.metrics
    if m is None or m.aisle > 0.15 or m.no_parking:
        return RED
    if m.d_theta <= tolerance and m.outside <= 0.2:
        return GREEN
    if m.d_theta <= tolerance * 1.6:
        return ORANGE
    return RED


def crop_vehicle(raw: bytes, bbox_norm: tuple[float, float, float, float], expand: float = 0.2) -> bytes:
    """Cắt vùng xe (mở rộng thêm để không mất biển số ở mép), phóng to nếu nhỏ, trả JPEG."""
    image = _decode_or_raise(raw, "Ảnh")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox_norm
    w, h = (x2 - x1) * width, (y2 - y1) * height
    left = int(max(0, x1 * width - expand * w))
    top = int(max(0, y1 * height - expand * h))
    right = int(min(width, x2 * width + expand * w))
    bottom = int(min(height, y2 * height + expand * h))
    if right - left < 8 or bottom - top < 8:
        raise ValueError("Khung xe quá nhỏ để đọc biển số")
    crop = image[top:bottom, left:right]
    if crop.shape[0] < 360:
        scale = 360 / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), 360), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Không encode được ảnh cắt")
    return buf.tobytes()


class ParkingAnalyzer:
    def __init__(
        self,
        seg_model_path: str,
        seg_confidence: float = 0.35,
        seg_imgsz: int = 640,
        face_detector_path: str | None = None,
    ) -> None:
        self.yolo = YoloVehicleSegmenter(seg_model_path, seg_confidence, seg_imgsz)
        self.background = BackgroundSegmenter()
        self._face_detector_path = face_detector_path
        self._face_detector = None
        self._face_lock = threading.Lock()

    # ------------------------------------------------------------------ phân tích
    def analyze(self, raw: bytes, cfg: ZoneConfig, reference_raw: bytes | None = None) -> ParkingAnalysisResponse:
        started = time.perf_counter()
        image = _decode_or_raise(raw, "Ảnh")
        height, width = image.shape[:2]
        homography = ground_homography(quad_to_pixels(cfg.image_quad, width, height), cfg.length_cm, cfg.depth_cm)
        cells = build_cells([c.model_dump() for c in cfg.cells])
        union = cells_union(cells)

        instances, detector_used, message = self._detect(image, homography, cfg, reference_raw)
        vehicles = self._measure(instances, cfg, cells, union, width, height)
        rows = self._row_consensus(vehicles, cells)

        overlay = birdseye = None
        if cfg.return_overlay:
            base = self._blur_faces(image) if cfg.blur_faces else image
            overlay, birdseye = self._render(base, homography, cfg, cells, vehicles)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return ParkingAnalysisResponse(
            success=message is None,
            message=message,
            detector_used=detector_used,
            image_size=(width, height),
            vehicles=vehicles,
            rows=rows,
            brightness=round(float(gray.mean()) / 255.0, 3),
            overlay_image=overlay,
            birdseye_image=birdseye,
            processing_time_ms=int((time.perf_counter() - started) * 1000),
        )

    def _detect(
        self, image: np.ndarray, homography: np.ndarray, cfg: ZoneConfig, reference_raw: bytes | None
    ) -> tuple[list[VehicleInstance], str, str | None]:
        if cfg.detector in ("auto", "yolo") and self.yolo.available:
            try:
                found = self.yolo.segment(image, homography)
            except SegmenterUnavailableError as exc:
                if cfg.detector == "yolo":
                    return [], "none", str(exc)
            else:
                zone = box(0, 0, cfg.length_cm, cfg.depth_cm)
                inside = [i for i in found if zone.contains(ShapelyPoint(np.median(i.ground_points, axis=0)))]
                if inside or cfg.detector == "yolo" or not reference_raw:
                    return found, "yolo", None
        elif cfg.detector == "yolo":
            return [], "none", f"Thiếu model {self.yolo.model_path} - chạy scripts/download_parking_model.py"

        if not reference_raw:
            return [], "none", "Chưa có ảnh nền (chụp lúc vùng trống) để dùng cách trừ nền, và YOLO không dùng được"
        reference = _decode_or_raise(reference_raw, "Ảnh nền")
        found = self.background.segment(
            image,
            reference,
            homography,
            cfg.length_cm,
            cfg.depth_cm,
            cfg.vehicle_length_cm * cfg.vehicle_width_cm,
        )
        return found, "background", None

    def _measure(
        self,
        instances: list[VehicleInstance],
        cfg: ZoneConfig,
        cells: list[CellGeom],
        union: Polygon,
        width: int,
        height: int,
    ) -> list[VehicleOut]:
        margin = 0.5 * cfg.vehicle_length_cm
        bounds = box(-margin, -margin, cfg.length_cm + margin, cfg.depth_cm + margin)
        foot = cfg.camera_foot_cm or (cfg.length_cm / 2.0, -cfg.depth_cm)

        measured: list[tuple[VehicleInstance, Polygon, VehicleOut]] = []
        for inst in sorted(instances, key=lambda i: -i.confidence):
            pts = inst.ground_points
            if len(pts) < 20 or not bounds.contains(ShapelyPoint(np.median(pts, axis=0))):
                continue
            pa = principal_axis(pts)
            fp = fit_footprint(pts, pa, cfg.vehicle_length_cm, cfg.vehicle_width_cm, foot)
            poly = Polygon(fp.corners)
            # YOLO có thể trả cùng 1 xe 2 lần (motorcycle + bicycle) - giữ bản tin cậy hơn
            if any(_polygon_iou(poly, other) > DUPLICATE_IOU for _, other, _ in measured):
                continue
            cell = assign_cell(poly, cells)
            metrics = (
                deviation_metrics(fp, pa.heading_deg, cell, cells, union, cfg.angle_gain) if cell is not None else None
            )
            reliable = (
                pa.elongation >= MIN_ELONGATION
                and not inst.occluded
                and fp.measured_extent_cm >= MIN_EXTENT_RATIO * cfg.vehicle_length_cm
            )
            x1, y1, x2, y2 = inst.bbox
            out = VehicleOut(
                id=len(measured),
                cls=inst.cls,
                confidence=round(inst.confidence, 3),
                bbox=inst.bbox,
                bbox_norm=(round(x1 / width, 4), round(y1 / height, 4), round(x2 / width, 4), round(y2 / height, 4)),
                heading_deg=round(pa.heading_deg, 2),
                elongation=round(pa.elongation, 2),
                reliable=reliable,
                occluded=inst.occluded,
                center_cm=(round(float(fp.center[0]), 1), round(float(fp.center[1]), 1)),
                footprint_cm=[(round(float(x), 1), round(float(y), 1)) for x, y in fp.corners],
                cell_index=cell.index if cell else None,
                row=cell.row if cell else None,
                col=cell.col if cell else None,
                metrics=(
                    DeviationMetricsOut(
                        d_theta=round(metrics.d_theta, 2),
                        signed_dev=round(metrics.signed_dev, 2),
                        lateral=round(metrics.lateral, 3),
                        outside=round(metrics.outside, 3),
                        neighbor=round(metrics.neighbor, 3),
                        aisle=round(metrics.aisle, 3),
                        no_parking=metrics.no_parking,
                    )
                    if metrics
                    else None
                ),
            )
            measured.append((inst, poly, out))
        return [m[2] for m in measured]

    @staticmethod
    def _row_consensus(vehicles: list[VehicleOut], cells: list[CellGeom]) -> list[RowConsensusOut]:
        rows = sorted({c.row for c in cells})
        result = []
        for row in rows:
            devs = [v.metrics.signed_dev for v in vehicles if v.row == row and v.reliable and v.metrics]
            if devs:
                median = float(np.median(devs))
                mad = float(np.median(np.abs(np.asarray(devs) - median)))
                result.append(RowConsensusOut(row=row, count=len(devs), median_dev_deg=round(median, 2), mad_deg=round(mad, 2)))
            else:
                result.append(RowConsensusOut(row=row, count=0, median_dev_deg=None, mad_deg=None))
        return result

    # ------------------------------------------------------------------ ảnh minh hoạ
    def _render(
        self,
        image: np.ndarray,
        homography: np.ndarray,
        cfg: ZoneConfig,
        cells: list[CellGeom],
        vehicles: list[VehicleOut],
    ) -> tuple[str, str]:
        to_image = np.linalg.inv(homography)
        overlay = image.copy()
        line = max(1, image.shape[1] // 500)

        for cell in cells:
            pts = project(np.asarray(cell.polygon.exterior.coords[:-1]), to_image).astype(np.int32)
            cv2.polylines(overlay, [pts], True, RED if cell.disabled else CELL_LINE, line, cv2.LINE_AA)
        for v in vehicles:
            color = _color_for(v, cfg.angle_tolerance_deg)
            fp_px = project(np.asarray(v.footprint_cm), to_image).astype(np.int32)
            cv2.polylines(overlay, [fp_px], True, color, line + 1, cv2.LINE_AA)
            near = (fp_px[0] + fp_px[1]) / 2
            far = (fp_px[2] + fp_px[3]) / 2
            cv2.line(overlay, tuple(near.astype(int)), tuple(far.astype(int)), color, line + 1, cv2.LINE_AA)
            label = f"#{v.id + 1} {v.metrics.d_theta:.0f}" if v.metrics else f"#{v.id + 1}"
            _put_label(overlay, label, (int(far[0]) + 6, int(far[1])), color, degree=v.metrics is not None)

        s, bw, bh, scale = birdseye_transform(cfg.length_cm, cfg.depth_cm)
        top = cv2.warpPerspective(image, s @ homography, (bw, bh))
        top = cv2.addWeighted(top, 0.75, np.zeros_like(top), 0.25, 0)
        for cell in cells:
            pts = project(np.asarray(cell.polygon.exterior.coords[:-1]), s).astype(np.int32)
            cv2.polylines(top, [pts], True, RED if cell.disabled else CELL_LINE, 1, cv2.LINE_AA)
            c = project(np.asarray([cell.polygon.centroid.coords[0]]), s)[0].astype(int)
            cv2.putText(top, f"{cell.row + 1}-{cell.col + 1}", (int(c[0]) - 12, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.35, WHITE, 1, cv2.LINE_AA)
        for v in vehicles:
            color = _color_for(v, cfg.angle_tolerance_deg)
            fp_px = project(np.asarray(v.footprint_cm), s).astype(np.int32)
            cv2.polylines(top, [fp_px], True, color, 2, cv2.LINE_AA)
            near = (fp_px[0] + fp_px[1]) / 2
            far = (fp_px[2] + fp_px[3]) / 2
            cv2.arrowedLine(top, tuple(near.astype(int)), tuple(far.astype(int)), color, 2, cv2.LINE_AA, tipLength=0.15)
            if v.metrics:
                _put_label(top, f"{v.metrics.d_theta:.0f}", (int(far[0]) + 4, int(far[1]) - 4), color, degree=True)
        cam = project(np.asarray([cfg.camera_foot_cm or (cfg.length_cm / 2.0, -cfg.depth_cm)]), s)[0]
        cam = (int(np.clip(cam[0], 8, bw - 8)), int(np.clip(cam[1], 8, bh - 8)))
        cv2.circle(top, cam, 6, WHITE, -1, cv2.LINE_AA)

        # Gửi về mỗi lượt giám sát qua ngrok -> WebP cho nhẹ (JPEG q78 khoảng 60 KB/lượt, WebP khoảng 20 KB)
        return encode_image_webp_base64(overlay), encode_image_webp_base64(top)

    # ------------------------------------------------------------------ riêng tư
    def _blur_faces(self, image: np.ndarray) -> np.ndarray:
        """Làm mờ mặt người đi ngang trước khi ảnh thành minh chứng gửi cho người khác xem."""
        detector = self._ensure_face_detector()
        if detector is None:
            return image
        height, width = image.shape[:2]
        with self._face_lock:
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
        if faces is None:
            return image
        out = image.copy()
        for face in faces:
            x, y, w, h = face[:4]
            pad_w, pad_h = 0.2 * w, 0.2 * h
            x1, y1 = int(max(0, x - pad_w)), int(max(0, y - pad_h))
            x2, y2 = int(min(width, x + w + pad_w)), int(min(height, y + h + pad_h))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            k = max(15, ((x2 - x1) // 3) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
        return out

    def _ensure_face_detector(self):
        if self._face_detector is not None:
            return self._face_detector
        path = self._face_detector_path
        if not path or not Path(path).is_file():
            return None
        try:
            self._face_detector = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7, 0.3, 5000)
        except cv2.error:
            logger.warning("Không nạp được YuNet để làm mờ khuôn mặt (%s)", path)
            return None
        return self._face_detector

    # ------------------------------------------------------------------ hiệu chỉnh
    def calibrate(self, raw: bytes, cfg: CalibrateConfig) -> CalibrateResponse:
        image = _decode_or_raise(raw, "Ảnh")
        height, width = image.shape[:2]
        homography = ground_homography(quad_to_pixels(cfg.image_quad, width, height), cfg.length_cm, cfg.depth_cm)
        cells = build_cells([c.model_dump() for c in cfg.cells])

        checks: list[CheckSegmentResult] = []
        for seg in cfg.check_segments:
            pts = project(np.array([[seg.a[0] * width, seg.a[1] * height], [seg.b[0] * width, seg.b[1] * height]]), homography)
            measured = float(np.linalg.norm(pts[0] - pts[1]))
            checks.append(
                CheckSegmentResult(distance_cm=seg.distance_cm, measured_cm=round(measured, 1), error_cm=round(abs(measured - seg.distance_cm), 1))
            )

        to_image = np.linalg.inv(homography)
        overlay = image.copy()
        line = max(1, width // 500)
        corners = np.array([[0, 0], [cfg.length_cm, 0], [cfg.length_cm, cfg.depth_cm], [0, cfg.depth_cm]], dtype=np.float64)
        cv2.polylines(overlay, [project(corners, to_image).astype(np.int32)], True, GREEN, line + 1, cv2.LINE_AA)
        for cell in cells:
            pts = project(np.asarray(cell.polygon.exterior.coords[:-1]), to_image).astype(np.int32)
            cv2.polylines(overlay, [pts], True, RED if cell.disabled else CELL_LINE, line, cv2.LINE_AA)

        s, bw, bh, _ = birdseye_transform(cfg.length_cm, cfg.depth_cm)
        top = cv2.warpPerspective(image, s @ homography, (bw, bh))
        cv2.polylines(top, [project(corners, s).astype(np.int32)], True, GREEN, 2, cv2.LINE_AA)
        for cell in cells:
            pts = project(np.asarray(cell.polygon.exterior.coords[:-1]), s).astype(np.int32)
            cv2.polylines(top, [pts], True, RED if cell.disabled else CELL_LINE, 1, cv2.LINE_AA)

        return CalibrateResponse(
            homography=[[float(v) for v in row] for row in homography],
            image_size=(width, height),
            birdseye_image=encode_image_base64(top, quality=80),
            overlay_image=encode_image_base64(overlay, quality=80),
            checks=checks,
            max_error_cm=max((c.error_cm for c in checks), default=None),
        )

    # ------------------------------------------------------------------ camera xê dịch
    def drift(self, raw: bytes, reference_raw: bytes, quad_norm: list[tuple[float, float]]) -> DriftResponse:
        """So đặc trưng ORB giữa ảnh hiện tại và ảnh lúc hiệu chỉnh để biết camera có bị va lệch không.

        Ưu tiên điểm đặc trưng nằm NGOÀI vùng đậu (cột, tường, vạch) vì xe trong vùng thay đổi liên tục.
        """
        image = _decode_or_raise(raw, "Ảnh")
        reference = _decode_or_raise(reference_raw, "Ảnh tham chiếu")
        height, width = image.shape[:2]
        if reference.shape[:2] != (height, width):
            reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
        cur_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

        quad_px = quad_to_pixels(quad_norm, width, height)
        mask = np.full((height, width), 255, np.uint8)
        cv2.fillPoly(mask, [quad_px.astype(np.int32)], 0)

        orb = cv2.ORB_create(nfeatures=1500)
        kp_ref, des_ref = orb.detectAndCompute(ref_gray, mask)
        kp_cur, des_cur = orb.detectAndCompute(cur_gray, mask)
        if des_ref is None or des_cur is None or len(kp_ref) < 40 or len(kp_cur) < 40:
            kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
            kp_cur, des_cur = orb.detectAndCompute(cur_gray, None)
        if des_ref is None or des_cur is None or len(kp_ref) < 10 or len(kp_cur) < 10:
            return DriftResponse(ok=False, message="Ảnh quá ít chi tiết để so khớp", inliers=0, matches=0)

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        good = []
        for pair in matcher.knnMatch(des_ref, des_cur, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 12:
            return DriftResponse(ok=False, message="Không đủ điểm khớp - camera có thể bị che hoặc xoay mạnh", inliers=0, matches=len(good))

        src = np.float32([kp_ref[m.queryIdx].pt for m in good])
        dst = np.float32([kp_cur[m.trainIdx].pt for m in good])
        moved_h, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if moved_h is None:
            return DriftResponse(ok=False, message="Không ước lượng được độ dịch", inliers=0, matches=len(good))

        moved = project(quad_px, moved_h)
        shift = float(np.mean(np.linalg.norm(moved - quad_px, axis=1)))
        suggested = [(round(float(x) / width, 4), round(float(y) / height, 4)) for x, y in moved]
        return DriftResponse(
            ok=True,
            shift_px=round(shift, 2) if math.isfinite(shift) else None,
            inliers=int(inlier_mask.sum()) if inlier_mask is not None else 0,
            matches=len(good),
            suggested_quad=suggested,
        )
