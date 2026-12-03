"""Hình học mặt sàn cho giám sát đậu xe - hàm thuần, không phụ thuộc model.

Hệ toạ độ sàn (cm): x chạy dọc hàng (0 → length), y theo chiều sâu tính từ mép phía camera
(0 = mép gần camera, tức phía đuôi xe; depth = mép xa). Góc hướng xe đo từ trục +x sang +y,
là góc TRỤC nên chỉ có nghĩa trong [0, 180).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def quad_to_pixels(quad_norm: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """4 điểm chuẩn hoá 0..1 → pixel. Lưu dạng chuẩn hoá để đổi độ phân giải chụp (SVGA/UXGA) vẫn dùng được."""
    return np.array([[u * width, v * height] for u, v in quad_norm], dtype=np.float32)


def ground_homography(quad_px: np.ndarray, length_cm: float, depth_cm: float) -> np.ndarray:
    """Ma trận H (3x3) đổi pixel → cm trên sàn.

    Thứ tự điểm: gần-trái, gần-phải, xa-phải, xa-trái (gần = phía camera).
    """
    dst = np.array([[0, 0], [length_cm, 0], [length_cm, depth_cm], [0, depth_cm]], dtype=np.float32)
    return cv2.getPerspectiveTransform(quad_px.astype(np.float32), dst)


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)


def axial_signed_diff(a_deg: float, b_deg: float) -> float:
    """Hiệu có dấu giữa 2 góc trục, kết quả trong [-90, 90) - 179° và 1° chỉ lệch nhau 2°."""
    return ((a_deg - b_deg + 90.0) % 180.0) - 90.0


def axial_mean(angles_deg: list[float], weights: list[float] | None = None) -> tuple[float, float]:
    """Trung bình góc trục bằng kỹ thuật nhân đôi góc.

    Trả (góc trung bình trong [0,180), R trong [0,1]); R gần 1 = các lần đo nhất quán.
    """
    if not angles_deg:
        return 0.0, 0.0
    w = np.ones(len(angles_deg)) if weights is None else np.asarray(weights, dtype=np.float64)
    doubled = np.radians(np.asarray(angles_deg, dtype=np.float64) * 2.0)
    c = float(np.sum(w * np.cos(doubled)))
    s = float(np.sum(w * np.sin(doubled)))
    total = float(np.sum(w)) or 1.0
    mean = (math.degrees(math.atan2(s, c)) / 2.0) % 180.0
    return mean, math.hypot(c, s) / total


@dataclass
class PrincipalAxis:
    center: np.ndarray
    heading_deg: float
    axis: np.ndarray  # vector đơn vị dọc trục xe
    elongation: float  # sqrt(λ1/λ2) - gần 1 là vết tròn, không rõ hướng


def principal_axis(points: np.ndarray) -> PrincipalAxis:
    """PCA trên tập điểm vết xe: vector riêng của trị riêng lớn nhất của ma trận hiệp phương sai là trục dọc xe."""
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    values, vectors = np.linalg.eigh(cov)  # tăng dần
    major = vectors[:, 1]
    lam1, lam2 = float(values[1]), float(max(values[0], 1e-9))
    heading = math.degrees(math.atan2(major[1], major[0])) % 180.0
    return PrincipalAxis(center=center, heading_deg=heading, axis=major / np.linalg.norm(major), elongation=math.sqrt(lam1 / lam2))


@dataclass
class Footprint:
    corners: np.ndarray  # (4, 2) cm, theo chiều kim đồng hồ bắt đầu ở đầu gần camera
    center: np.ndarray
    length_cm: float
    width_cm: float
    measured_extent_cm: float


def fit_footprint(
    points: np.ndarray,
    pa: PrincipalAxis,
    vehicle_length_cm: float,
    vehicle_width_cm: float,
    camera_foot_cm: tuple[float, float],
) -> Footprint:
    """Khớp hình chữ nhật kích thước xe chuẩn vào vết đã chiếu lên sàn.

    H chỉ đúng cho điểm nằm trên sàn: phần cao của xe (yên, gương) bị chiếu kéo dài ra xa camera.
    Đầu gần camera của vết là điểm thấp nên đúng vị trí - neo hình chữ nhật vào đó, còn chiều dài
    lấy theo đo được nhưng kẹp trong [60%, 100%] kích thước chuẩn để cắt phần bị kéo dài.
    """
    foot = np.asarray(camera_foot_cm, dtype=np.float64)
    u = pa.axis.copy()
    if float(np.dot(u, pa.center - foot)) < 0:
        u = -u
    v = np.array([-u[1], u[0]])

    rel = points - pa.center
    s = rel @ u
    t = rel @ v
    s_near = float(np.percentile(s, 3))
    s_far = float(np.percentile(s, 97))
    extent = s_far - s_near
    length = float(np.clip(extent, 0.6 * vehicle_length_cm, vehicle_length_cm))
    width_measured = float(np.percentile(t, 95) - np.percentile(t, 5))
    width = float(np.clip(width_measured, 0.6 * vehicle_width_cm, vehicle_width_cm))
    t_mid = float(np.median(t))

    near_mid = pa.center + u * s_near + v * t_mid
    far_mid = near_mid + u * length
    half = v * (width / 2.0)
    corners = np.array([near_mid - half, near_mid + half, far_mid + half, far_mid - half])
    return Footprint(
        corners=corners,
        center=(near_mid + far_mid) / 2.0,
        length_cm=length,
        width_cm=width,
        measured_extent_cm=extent,
    )


@dataclass
class CellGeom:
    index: int
    row: int
    col: int
    polygon: Polygon
    heading_deg: float
    disabled: bool


@dataclass
class DeviationMetrics:
    d_theta: float  # độ lệch góc tuyệt đối (đã nhân hệ số hiệu chỉnh), 0..90
    signed_dev: float  # có dấu, dương = xoay ngược chiều kim đồng hồ so với hướng ô
    lateral: float  # lệch ngang / nửa bề rộng ô
    outside: float  # tỉ lệ vết nằm ngoài ô của mình
    neighbor: float  # tỉ lệ VẾT XE nằm trong ô kề (lớn nhất 2 bên), 0..0.5 vì ô được gán là ô giao nhiều nhất
    aisle: float  # tỉ lệ vết nằm ngoài mọi ô (lối đi, khe giữa 2 hàng)
    no_parking: bool  # đậu vào ô bị đánh dấu cấm


def build_cells(cells_cfg: list[dict]) -> list[CellGeom]:
    return [
        CellGeom(
            index=int(c["index"]),
            row=int(c["row"]),
            col=int(c["col"]),
            polygon=Polygon(c["polygon"]),
            heading_deg=float(c["heading_deg"]) % 180.0,
            disabled=bool(c.get("disabled", False)),
        )
        for c in cells_cfg
    ]


def assign_cell(footprint: Polygon, cells: list[CellGeom], min_share: float = 0.1) -> CellGeom | None:
    """Ô có diện tích giao lớn nhất; giao quá ít thì coi là xe đậu ngoài lưới."""
    best: CellGeom | None = None
    best_area = 0.0
    for cell in cells:
        area = footprint.intersection(cell.polygon).area
        if area > best_area:
            best, best_area = cell, area
    if best is None or best_area < min_share * footprint.area:
        return None
    return best


def _extent_along(polygon: Polygon, direction: np.ndarray) -> float:
    coords = np.asarray(polygon.exterior.coords)
    proj = coords @ direction
    return float(proj.max() - proj.min())


def deviation_metrics(
    footprint: Footprint,
    heading_deg: float,
    cell: CellGeom,
    cells: list[CellGeom],
    all_cells_union: Polygon,
    angle_gain: float,
) -> DeviationMetrics:
    fp = Polygon(footprint.corners)
    signed_raw = axial_signed_diff(heading_deg, cell.heading_deg)
    signed = float(np.clip(signed_raw * angle_gain, -90.0, 90.0))

    rad = math.radians(cell.heading_deg)
    normal = np.array([-math.sin(rad), math.cos(rad)])
    cell_center = np.asarray(cell.polygon.centroid.coords[0])
    half_width = max(_extent_along(cell.polygon, normal) / 2.0, 1e-6)
    lateral = abs(float(np.dot(footprint.center - cell_center, normal))) / half_width

    fp_area = max(fp.area, 1e-6)
    outside = 1.0 - fp.intersection(cell.polygon).area / fp_area
    # r_nb = max_j |F ∩ S_j| / |F|: chuẩn hoá theo diện tích VẾT XE, không theo diện tích ô kề.
    # Bản cũ chia cho |S_j| nên r_nb ≤ |F|/(2|S_j|) - với xe 190×70 cm trong ô thông thường gần như không
    # bao giờ đạt ngưỡng 0.4 "chiếm 2 ô". Chuẩn hoá theo |F| thì r_nb ∈ [0, 0.5] với mọi kích thước ô
    # (0.5 = xe nằm đúng giữa 2 ô), ngưỡng mặc định twoSlotRatio = 0.35 ở backend.
    neighbor = 0.0
    for other in cells:
        if other.row == cell.row and abs(other.col - cell.col) == 1:
            neighbor = max(neighbor, fp.intersection(other.polygon).area / fp_area)
    aisle = fp.difference(all_cells_union).area / fp_area

    return DeviationMetrics(
        d_theta=abs(signed),
        signed_dev=signed,
        lateral=lateral,
        outside=float(np.clip(outside, 0.0, 1.0)),
        neighbor=float(np.clip(neighbor, 0.0, 1.0)),
        aisle=float(np.clip(aisle, 0.0, 1.0)),
        no_parking=cell.disabled,
    )


def cells_union(cells: list[CellGeom]) -> Polygon:
    return unary_union([c.polygon for c in cells])


def birdseye_transform(length_cm: float, depth_cm: float, max_width_px: int = 900) -> tuple[np.ndarray, int, int, float]:
    """Ma trận S đổi cm → pixel ảnh nhìn từ trên xuống (camera ở mép dưới, giống góc nhìn thật).

    Chừa lề để thấy được lối đi phía camera và 2 bên hàng.
    """
    x0, x1 = -0.08 * length_cm, 1.08 * length_cm
    y0, y1 = -0.3 * depth_cm, 1.08 * depth_cm
    scale = max_width_px / (x1 - x0)
    width = int(round((x1 - x0) * scale))
    height = int(round((y1 - y0) * scale))
    s = np.array([[scale, 0, -x0 * scale], [0, -scale, y1 * scale], [0, 0, 1]], dtype=np.float64)
    return s, width, height, scale
