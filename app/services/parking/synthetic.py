"""Sinh ảnh camera tổng hợp có góc lệch biết trước - dùng cho unit test và script đánh giá E1.

Vẽ cảnh nhìn từ trên xuống (sàn có vân + xe là hình chữ nhật xoay), rồi nắn sang góc nhìn camera
bằng một homography. `smear_cm` giả lập phần cao của xe bị chiếu kéo dài ra xa camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.services.parking.geometry import birdseye_transform, quad_to_pixels

DEFAULT_QUAD = [(0.1, 0.93), (0.9, 0.93), (0.74, 0.22), (0.26, 0.22)]


@dataclass
class SynthVehicle:
    center_cm: tuple[float, float]
    heading_deg: float
    length_cm: float = 190
    width_cm: float = 70


def make_grid_cells(length_cm: float, depth_cm: float, rows: int, cols: int, heading_deg: float = 90.0) -> list[dict]:
    cell_w = length_cm / cols
    row_d = depth_cm / rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell_w, r * row_d
            cells.append(
                {
                    "index": r * cols + c,
                    "row": r,
                    "col": c,
                    "polygon": [(x0, y0), (x0 + cell_w, y0), (x0 + cell_w, y0 + row_d), (x0, y0 + row_d)],
                    "heading_deg": heading_deg,
                    "disabled": False,
                }
            )
    return cells


def _rect_corners(center: np.ndarray, heading_deg: float, length: float, width: float) -> np.ndarray:
    rad = math.radians(heading_deg)
    u = np.array([math.cos(rad), math.sin(rad)])
    v = np.array([-u[1], u[0]])
    hl, hw = length / 2.0, width / 2.0
    return np.array([center - u * hl - v * hw, center + u * hl - v * hw, center + u * hl + v * hw, center - u * hl + v * hw])


def render_scene(
    length_cm: float,
    depth_cm: float,
    vehicles: list[SynthVehicle],
    image_size: tuple[int, int] = (800, 600),
    quad_norm: list[tuple[float, float]] | None = None,
    smear_cm: float = 0.0,
    camera_foot_cm: tuple[float, float] | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Trả (ảnh có xe, ảnh nền trống, quad chuẩn hoá)."""
    quad_norm = quad_norm or DEFAULT_QUAD
    rng = np.random.default_rng(seed)
    s, bw, bh, _ = birdseye_transform(length_cm, depth_cm, max_width_px=1400)

    floor = np.full((bh, bw, 3), 150, np.uint8)
    noise = rng.normal(0, 6, (bh, bw, 1)).astype(np.int16)
    floor = np.clip(floor.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Chi tiết nền cố định (vết bẩn, gạch) để ORB có điểm bám khi kiểm tra camera xê dịch
    for _ in range(260):
        x, y = int(rng.integers(0, bw)), int(rng.integers(0, bh))
        r = int(rng.integers(2, 9))
        tone = int(rng.integers(60, 230))
        cv2.circle(floor, (x, y), r, (tone, tone, tone), -1)
    for _ in range(40):
        p1 = (int(rng.integers(0, bw)), int(rng.integers(0, bh)))
        p2 = (p1[0] + int(rng.integers(-80, 80)), p1[1] + int(rng.integers(-80, 80)))
        cv2.line(floor, p1, p2, (90, 90, 90), 2)

    scene = floor.copy()
    foot = np.asarray(camera_foot_cm or (length_cm / 2.0, -depth_cm), dtype=np.float64)
    for veh in vehicles:
        center = np.asarray(veh.center_cm, dtype=np.float64)
        shapes = [_rect_corners(center, veh.heading_deg, veh.length_cm, veh.width_cm)]
        if smear_cm > 0:
            radial = center - foot
            radial /= max(np.linalg.norm(radial), 1e-6)
            for k in range(1, 5):
                shapes.append(
                    _rect_corners(center + radial * smear_cm * k / 4, veh.heading_deg, veh.length_cm * 0.7, veh.width_cm * 0.8)
                )
        for corners in shapes:
            px = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), s).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(scene, [px], (40, 30, 25))
        seat = _rect_corners(center, veh.heading_deg, veh.length_cm * 0.35, veh.width_cm * 0.4)
        px = cv2.perspectiveTransform(seat.reshape(-1, 1, 2), s).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(scene, [px], (70, 60, 200))

    width, height = image_size
    ground = np.array([[0, 0], [length_cm, 0], [length_cm, depth_cm], [0, depth_cm]], dtype=np.float32)
    ground_to_image = cv2.getPerspectiveTransform(ground, quad_to_pixels(quad_norm, width, height))
    canvas_to_image = ground_to_image @ np.linalg.inv(s)
    image = cv2.warpPerspective(scene, canvas_to_image, (width, height), borderMode=cv2.BORDER_REPLICATE)
    reference = cv2.warpPerspective(floor, canvas_to_image, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return image, reference, quad_norm


def encode_jpeg(image: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Không encode được ảnh")
    return buf.tobytes()
