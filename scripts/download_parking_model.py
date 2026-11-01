"""Tải model YOLO-seg (huấn luyện sẵn trên COCO) cho giám sát đậu xe vào models/.

Chạy:  .venv\\Scripts\\python.exe scripts\\download_parking_model.py [tên-model]
Mặc định yolo11n-seg.pt (~6 MB, chạy CPU được). Muốn chính xác hơn: yolo11s-seg.pt.
Đổi model thì sửa PARKING_SEG_MODEL_PATH trong .env cho khớp.
"""

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "yolo11n-seg.pt"
    target = MODELS_DIR / name
    if target.is_file():
        print(f"Đã có {target}")
        return

    MODELS_DIR.mkdir(exist_ok=True)
    # Ultralytics tải checkpoint chính thức về thư mục hiện tại khi tên file chưa tồn tại
    cwd = os.getcwd()
    os.chdir(MODELS_DIR)
    try:
        from ultralytics import YOLO

        YOLO(name)
    finally:
        os.chdir(cwd)

    if not target.is_file():
        downloaded = Path(cwd) / name
        if downloaded.is_file():
            shutil.move(str(downloaded), target)
    if not target.is_file():
        sys.exit(f"Không tải được {name}")
    print(f"Đã lưu {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
