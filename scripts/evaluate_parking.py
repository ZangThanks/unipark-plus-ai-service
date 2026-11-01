"""Đánh giá độ chính xác đo góc lệch (thí nghiệm E1 của khóa luận).

Hai chế độ:

1) Ảnh tổng hợp - không cần phần cứng, quét góc lệch 0..45° và mức "kéo dài do chiều cao" của xe:
   .venv\\Scripts\\python.exe scripts\\evaluate_parking.py synthetic

2) Bộ ảnh thật chụp từ ESP32-CAM (mô hình thu nhỏ hoặc bãi thật):
   .venv\\Scripts\\python.exe scripts\\evaluate_parking.py dataset <thư-mục>
   Thư mục gồm:
     zone.json      ZoneConfig (copy từ nút "Xuất cấu hình" trên web, hoặc tự viết)
     reference.jpg  ảnh nền lúc vùng trống (bắt buộc nếu detector=background)
     labels.csv     file,cell_index,true_heading_deg   (mỗi dòng 1 xe; đo góc thật bằng thước đo góc)
     *.jpg          ảnh cần đánh giá

Kết quả in ra bảng và ghi CSV vào runs/parking_eval/.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.schemas.parking import ZoneConfig  # noqa: E402
from app.services.parking.analyzer import ParkingAnalyzer  # noqa: E402
from app.services.parking.geometry import axial_signed_diff  # noqa: E402
from app.services.parking.synthetic import SynthVehicle, encode_jpeg, make_grid_cells, render_scene  # noqa: E402

OUT_DIR = ROOT / "runs" / "parking_eval"


def _write_csv(name: str, rows: list[dict]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_synthetic() -> None:
    length, depth, cols = 600.0, 220.0, 8
    cell_w = length / cols
    cells = make_grid_cells(length, depth, rows=1, cols=cols)
    analyzer = ParkingAnalyzer(seg_model_path="__none__.pt")
    rows: list[dict] = []
    for smear in (0, 30, 60):
        for dev in range(0, 46, 5):
            for sign in (1, -1):
                if dev == 0 and sign < 0:
                    continue
                # Xe đặt ở các ô cách nhau 1 ô để không chạm nhau; ô xa camera và gần camera đều có
                vehicles = [
                    SynthVehicle(center_cm=((c + 0.5) * cell_w, 110), heading_deg=90 + sign * dev, length_cm=150, width_cm=55)
                    for c in (0, 2, 4, 6)
                ]
                image, reference, quad = render_scene(length, depth, vehicles, smear_cm=smear, seed=dev + smear)
                cfg = ZoneConfig(
                    image_quad=quad,
                    length_cm=length,
                    depth_cm=depth,
                    cells=cells,
                    vehicle_length_cm=150,
                    vehicle_width_cm=55,
                    detector="background",
                    return_overlay=False,
                    blur_faces=False,
                )
                started = time.perf_counter()
                result = analyzer.analyze(encode_jpeg(image), cfg, encode_jpeg(reference))
                elapsed = (time.perf_counter() - started) * 1000
                by_cell = {v.cell_index: v for v in result.vehicles}
                for veh, col in zip(vehicles, (0, 2, 4, 6)):
                    got = by_cell.get(col)
                    err = abs(axial_signed_diff(got.heading_deg, veh.heading_deg)) if got else None
                    center_err = (
                        float(np.hypot(got.center_cm[0] - veh.center_cm[0], got.center_cm[1] - veh.center_cm[1])) if got else None
                    )
                    rows.append(
                        {
                            "smear_cm": smear,
                            "true_dev_deg": sign * dev,
                            "cell": col,
                            "detected": got is not None,
                            "measured_dev_deg": round(got.metrics.signed_dev, 2) if got and got.metrics else "",
                            "abs_error_deg": round(err, 2) if err is not None else "",
                            "center_error_cm": round(center_err, 1) if center_err is not None else "",
                            "latency_ms": round(elapsed, 1),
                        }
                    )

    path = _write_csv("synthetic.csv", rows)
    print(f"{'kéo dài (cm)':>12} | {'số xe':>5} | {'phát hiện':>9} | {'MAE góc (°)':>11} | {'max (°)':>7} | {'lệch tâm TB (cm)':>16}")
    for smear in (0, 30, 60):
        subset = [r for r in rows if r["smear_cm"] == smear]
        found = [r for r in subset if r["detected"]]
        errs = [r["abs_error_deg"] for r in found]
        centers = [r["center_error_cm"] for r in found]
        print(
            f"{smear:>12} | {len(subset):>5} | {len(found) / len(subset):>8.0%} | "
            f"{statistics.mean(errs):>11.2f} | {max(errs):>7.2f} | {statistics.mean(centers):>16.1f}"
        )
    print(f"\nChi tiết: {path}")


def run_dataset(folder: Path) -> None:
    cfg = ZoneConfig.model_validate_json((folder / "zone.json").read_text(encoding="utf-8"))
    cfg = cfg.model_copy(update={"return_overlay": False, "blur_faces": False})
    reference_path = folder / "reference.jpg"
    reference = reference_path.read_bytes() if reference_path.is_file() else None

    labels: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with (folder / "labels.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["file"]].append((int(row["cell_index"]), float(row["true_heading_deg"])))

    cell_heading = {c.index: c.heading_deg for c in cfg.cells}
    tolerance = cfg.angle_tolerance_deg
    analyzer = ParkingAnalyzer(seg_model_path=str(ROOT / "models" / "yolo11n-seg.pt"))
    rows: list[dict] = []
    tp = fp = fn = tn = 0
    for name, truths in sorted(labels.items()):
        started = time.perf_counter()
        result = analyzer.analyze((folder / name).read_bytes(), cfg, reference)
        elapsed = (time.perf_counter() - started) * 1000
        by_cell = {v.cell_index: v for v in result.vehicles}
        for cell_index, true_heading in truths:
            got = by_cell.get(cell_index)
            true_dev = abs(axial_signed_diff(true_heading, cell_heading[cell_index]))
            measured_dev = got.metrics.d_theta if got and got.metrics else None
            truth_violation = true_dev > tolerance
            predicted_violation = measured_dev is not None and measured_dev > tolerance
            tp += truth_violation and predicted_violation
            fn += truth_violation and not predicted_violation
            fp += predicted_violation and not truth_violation
            tn += not truth_violation and not predicted_violation
            rows.append(
                {
                    "file": name,
                    "cell_index": cell_index,
                    "detector": result.detector_used,
                    "true_dev_deg": round(true_dev, 2),
                    "measured_dev_deg": round(measured_dev, 2) if measured_dev is not None else "",
                    "abs_error_deg": round(abs(measured_dev - true_dev), 2) if measured_dev is not None else "",
                    "latency_ms": round(elapsed, 1),
                }
            )

    path = _write_csv(f"dataset_{folder.name}.csv", rows)
    errs = [r["abs_error_deg"] for r in rows if r["abs_error_deg"] != ""]
    detected = len(errs) / len(rows) if rows else 0
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"Số xe gán nhãn: {len(rows)}  |  phát hiện được: {detected:.0%}")
    if errs:
        print(f"MAE góc lệch: {statistics.mean(errs):.2f}°  |  trung vị: {statistics.median(errs):.2f}°  |  max: {max(errs):.2f}°")
    print(f"Vi phạm (ngưỡng {tolerance:.0f}°): precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}  (TP {tp}, FP {fp}, FN {fn}, TN {tn})")
    print(f"Chi tiết: {path}")


def main() -> None:
    # Console Windows mặc định cp1252 không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2 or sys.argv[1] not in ("synthetic", "dataset"):
        sys.exit(__doc__)
    if sys.argv[1] == "synthetic":
        run_synthetic()
    else:
        if len(sys.argv) < 3:
            sys.exit("Thiếu đường dẫn thư mục dataset")
        run_dataset(Path(sys.argv[2]))


if __name__ == "__main__":
    main()
