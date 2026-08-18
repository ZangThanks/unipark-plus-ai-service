"""Train YOLOv11 cục bộ để detect biển số xe, dùng dataset đã export từ Roboflow tại
../dataset-downloaded (2 class: car_license_plate, motorcycle_license_plate).

Sau khi train xong, tự động copy weight tốt nhất vào models/plate_detector.pt (đúng đường dẫn
MODEL_PATH mặc định trong .env) — chỉ cần đổi DETECTOR_BACKEND=local trong .env để dùng, không
cần sửa code.

Chạy: python scripts/train_local_model.py [--epochs N] [--model yolo11n.pt] [--device 0|cpu]
"""

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT.parent / "dataset-downloaded" / "data.yaml"
DEST_PATH = ROOT / "models" / "plate_detector.pt"
BACKUP_PATH = DEST_PATH.with_suffix(".pt.bak")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt", help="Checkpoint khởi điểm (COCO-pretrained, Ultralytics tự tải)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=30, help="Số epoch không cải thiện trước khi early-stop")
    parser.add_argument("--device", default=None, help="'0' để ép dùng GPU đầu tiên, 'cpu' để ép CPU (mặc định: Ultralytics tự chọn)")
    parser.add_argument("--name", default="unipark_plate", help="Tên thư mục kết quả trong runs/detect/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not DATA_YAML.exists():
        sys.exit(f"Không tìm thấy {DATA_YAML} — kiểm tra dataset-downloaded/ đã tải về đúng vị trí chưa.")

    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        patience=args.patience,
        device=args.device,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        sys.exit(f"Train xong nhưng không thấy weight tại {best_path}")

    DEST_PATH.parent.mkdir(exist_ok=True)
    if DEST_PATH.exists():
        shutil.copy(DEST_PATH, BACKUP_PATH)

    shutil.copy(best_path, DEST_PATH)

    print("\n=== Train xong ===")
    print(f"Weight tốt nhất: {best_path}")
    print(f"Đã copy vào:     {DEST_PATH}")
    if BACKUP_PATH.exists():
        print(f"Model trước đó đã backup tại: {BACKUP_PATH}")
        print("(muốn khôi phục: xoá plate_detector.pt rồi đổi tên .pt.bak thành plate_detector.pt)")

    metrics = getattr(results, "results_dict", None) or {}
    if metrics:
        print(f"precision: {metrics.get('metrics/precision(B)', 'n/a')}")
        print(f"recall:    {metrics.get('metrics/recall(B)', 'n/a')}")
        print(f"mAP50:     {metrics.get('metrics/mAP50(B)', 'n/a')}")
    else:
        print(f"(Xem chi tiết precision/recall/mAP50 tại {Path(results.save_dir) / 'results.csv'})")

    print("\nĐể dùng model này: đặt DETECTOR_BACKEND=local trong .env rồi khởi động lại service.")


if __name__ == "__main__":
    main()
