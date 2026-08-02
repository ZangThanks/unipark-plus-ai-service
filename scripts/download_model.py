"""Tải model YOLOv8 pretrained detect biển số xe từ Hugging Face Hub về models/.

Model nguồn: Koushim/yolov8-license-plate-detection (YOLOv8n, 1 class "license_plate").
Đây là model pretrained công khai để chạy được ngay; nên fine-tune lại bằng dữ liệu
thực tế tại bãi xe (biển số VN) để tăng độ chính xác trước khi dùng production.

Chạy: python scripts/download_model.py
"""

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ID = "Koushim/yolov8-license-plate-detection"
FILENAME = "best.pt"
DEST_DIR = Path(__file__).resolve().parent.parent / "models"
DEST_PATH = DEST_DIR / "plate_detector.pt"


def main() -> None:
    DEST_DIR.mkdir(exist_ok=True)

    downloaded_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    shutil.copy(downloaded_path, DEST_PATH)

    print(f"Đã tải model về: {DEST_PATH}")


if __name__ == "__main__":
    main()
