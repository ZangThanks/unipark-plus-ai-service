import io
import json
import math

import cv2
import numpy as np
import pytest

from app.schemas.parking import ZoneConfig
from app.services.parking.analyzer import ParkingAnalyzer
from app.services.parking.geometry import (
    axial_mean,
    axial_signed_diff,
    ground_homography,
    principal_axis,
    project,
    quad_to_pixels,
)
from app.services.parking.synthetic import SynthVehicle, encode_jpeg, make_grid_cells, render_scene

LENGTH, DEPTH = 300.0, 200.0


def _zone(quad, cells, **extra) -> ZoneConfig:
    return ZoneConfig(
        image_quad=quad,
        length_cm=LENGTH,
        depth_cm=DEPTH,
        cells=cells,
        detector="background",
        blur_faces=False,
        **extra,
    )


def test_axial_diff_wraps_around_180():
    assert axial_signed_diff(179, 1) == pytest.approx(-2)
    assert axial_signed_diff(1, 179) == pytest.approx(2)
    assert axial_signed_diff(120, 90) == pytest.approx(30)


def test_axial_mean_handles_wrap():
    mean, resultant = axial_mean([178, 2, 179, 1])
    assert min(mean, 180 - mean) < 1
    assert resultant > 0.99


def test_principal_axis_of_rotated_rectangle():
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(-95, 95, 4000), rng.uniform(-35, 35, 4000)], axis=1)
    rad = math.radians(30)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    pa = principal_axis(pts @ rot.T)
    assert pa.heading_deg == pytest.approx(30, abs=0.5)
    assert pa.elongation > 2


def test_homography_maps_quad_to_ground_corners():
    quad = quad_to_pixels([(0.1, 0.9), (0.9, 0.9), (0.7, 0.2), (0.3, 0.2)], 800, 600)
    h = ground_homography(quad, LENGTH, DEPTH)
    mapped = project(quad, h)
    assert np.allclose(mapped, [[0, 0], [LENGTH, 0], [LENGTH, DEPTH], [0, DEPTH]], atol=1e-3)


def test_background_analysis_measures_known_angles():
    cells = make_grid_cells(LENGTH, DEPTH, rows=1, cols=4)
    vehicles = [
        SynthVehicle(center_cm=(37.5, 100), heading_deg=90, length_cm=150, width_cm=55),
        SynthVehicle(center_cm=(187.5, 100), heading_deg=118, length_cm=150, width_cm=55),
    ]
    image, reference, quad = render_scene(LENGTH, DEPTH, vehicles)
    cfg = _zone(quad, cells, vehicle_length_cm=150, vehicle_width_cm=55)

    result = ParkingAnalyzer(seg_model_path="__missing__.pt").analyze(encode_jpeg(image), cfg, encode_jpeg(reference))

    assert result.success
    assert result.detector_used == "background"
    by_cell = {v.cell_index: v for v in result.vehicles}
    assert set(by_cell) == {0, 2}
    assert by_cell[0].metrics.d_theta < 3
    assert by_cell[2].metrics.d_theta == pytest.approx(28, abs=3)
    assert by_cell[2].metrics.signed_dev > 0
    assert result.overlay_image.startswith("data:image/webp;base64,")


def test_vehicle_across_two_cells_reports_neighbor_overlap():
    cells = make_grid_cells(LENGTH, DEPTH, rows=1, cols=4)
    vehicles = [SynthVehicle(center_cm=(150, 100), heading_deg=90, length_cm=150, width_cm=55)]
    image, reference, quad = render_scene(LENGTH, DEPTH, vehicles)
    cfg = _zone(quad, cells, vehicle_length_cm=150, vehicle_width_cm=55)

    result = ParkingAnalyzer(seg_model_path="__missing__.pt").analyze(encode_jpeg(image), cfg, encode_jpeg(reference))

    assert len(result.vehicles) == 1
    metrics = result.vehicles[0].metrics
    assert metrics.lateral > 0.8
    assert metrics.outside == pytest.approx(0.5, abs=0.1)
    # r_nb chuẩn hoá theo vết xe: xe nằm giữa 2 ô → khoảng 0.5, vượt ngưỡng chiếm 2 ô 0.35
    assert metrics.neighbor == pytest.approx(0.5, abs=0.1)
    assert metrics.neighbor >= 0.35


@pytest.mark.parametrize(
    ("center_x", "expect_two_slots"),
    [
        (112.5, False),  # đúng giữa ô 1 (75..150): không lấn
        (130.0, False),  # lệch 17.5 cm: lấn ô kề ~10 cm / 55 cm ≈ 0.18 vết xe
        (145.0, True),  # gần như nằm giữa 2 ô: ~0.45 vết xe trong ô kề
    ],
)
def test_two_slot_condition_is_reachable_for_realistic_sizes(center_x, expect_two_slots):
    """R2-11: điều kiện chiếm 2 ô phải đạt được với kích thước thật (xe 150×55 cm, ô 75×200 cm)."""
    cells = make_grid_cells(LENGTH, DEPTH, rows=1, cols=4)
    vehicles = [SynthVehicle(center_cm=(center_x, 100), heading_deg=90, length_cm=150, width_cm=55)]
    image, reference, quad = render_scene(LENGTH, DEPTH, vehicles)
    cfg = _zone(quad, cells, vehicle_length_cm=150, vehicle_width_cm=55)

    result = ParkingAnalyzer(seg_model_path="__missing__.pt").analyze(encode_jpeg(image), cfg, encode_jpeg(reference))

    assert len(result.vehicles) == 1
    metrics = result.vehicles[0].metrics
    assert 0.0 <= metrics.neighbor <= 0.55
    assert (metrics.neighbor >= 0.35) is expect_two_slots


def test_background_without_reference_reports_reason():
    cells = make_grid_cells(LENGTH, DEPTH, rows=1, cols=4)
    image, _, quad = render_scene(LENGTH, DEPTH, [])
    result = ParkingAnalyzer(seg_model_path="__missing__.pt").analyze(encode_jpeg(image), _zone(quad, cells))
    assert not result.success
    assert result.vehicles == []
    assert "ảnh nền" in result.message


def test_drift_detects_camera_shift():
    image, reference, quad = render_scene(LENGTH, DEPTH, [])
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 12], [0, 1, 0]]), (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    analyzer = ParkingAnalyzer(seg_model_path="__missing__.pt")

    still = analyzer.drift(encode_jpeg(image), encode_jpeg(reference), quad)
    moved = analyzer.drift(encode_jpeg(shifted), encode_jpeg(reference), quad)

    assert still.ok and still.shift_px < 2
    assert moved.ok and moved.shift_px == pytest.approx(12, abs=2.5)


def test_analyze_endpoint_round_trip(client):
    cells = make_grid_cells(LENGTH, DEPTH, rows=2, cols=4)
    vehicles = [SynthVehicle(center_cm=(112.5, 50), heading_deg=90, length_cm=90, width_cm=45)]
    image, reference, quad = render_scene(LENGTH, DEPTH, vehicles)
    cfg = _zone(quad, cells, vehicle_length_cm=90, vehicle_width_cm=45, return_overlay=False)

    response = client.post(
        "/api/v1/parking/analyze",
        files={
            "image": ("cam.jpg", io.BytesIO(encode_jpeg(image)), "image/jpeg"),
            "reference": ("ref.jpg", io.BytesIO(encode_jpeg(reference)), "image/jpeg"),
        },
        data={"config": cfg.model_dump_json()},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["detector_used"] == "background"
    assert [v["cell_index"] for v in body["vehicles"]] == [1]
    assert body["vehicles"][0]["row"] == 0
    assert body["overlay_image"] is None


def test_analyze_endpoint_rejects_bad_config(client):
    response = client.post(
        "/api/v1/parking/analyze",
        files={"image": ("cam.jpg", io.BytesIO(b"x"), "image/jpeg")},
        data={"config": json.dumps({"image_quad": [[0, 0]], "length_cm": 1, "depth_cm": 1, "cells": []})},
    )
    assert response.status_code == 422


def test_calibrate_endpoint_measures_check_segment(client):
    cells = make_grid_cells(LENGTH, DEPTH, rows=1, cols=4)
    image, _, quad = render_scene(LENGTH, DEPTH, [])
    config = {
        "image_quad": quad,
        "length_cm": LENGTH,
        "depth_cm": DEPTH,
        "cells": cells,
        "check_segments": [{"a": quad[0], "b": quad[1], "distance_cm": LENGTH}],
    }
    response = client.post(
        "/api/v1/parking/calibrate",
        files={"image": ("cam.jpg", io.BytesIO(encode_jpeg(image)), "image/jpeg")},
        data={"config": json.dumps(config)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["max_error_cm"] < 1
    assert len(body["homography"]) == 3


def test_plate_endpoint_crops_vehicle_before_ocr(app, client):
    from app.api.v1.deps import get_recognition_service
    from app.services.recognition_service import RecognitionResult

    seen: dict = {}

    class FakeService:
        def recognize(self, raw_bytes: bytes) -> RecognitionResult:
            seen["shape"] = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR).shape
            return RecognitionResult(success=True, plate_text="59B1-23456", ocr_confidence=0.9, detection=None, processing_time_ms=5)

    image, _, _ = render_scene(LENGTH, DEPTH, [])
    app.dependency_overrides[get_recognition_service] = lambda: FakeService()
    response = client.post(
        "/api/v1/parking/plate",
        files={"image": ("cam.jpg", io.BytesIO(encode_jpeg(image)), "image/jpeg")},
        data={"bbox_norm": json.dumps([0.4, 0.4, 0.5, 0.6]), "expand": "0"},
    )
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["plate_text"] == "59B1-23456"
    height, width = seen["shape"][:2]
    assert height == 360 and width == 240
