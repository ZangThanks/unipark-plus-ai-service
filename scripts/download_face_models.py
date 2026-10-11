"""Tải các model khuôn mặt về models/ (đã nằm trong .gitignore, không commit).

  - face_detection_yunet_2023mar.onnx   (~230KB) - YuNet: phát hiện khuôn mặt + 5 điểm mốc
  - face_recognition_sface_2021dec.onnx (~37MB)  - SFace: căn chỉnh khuôn mặt (+ vector 128 chiều)
  - arcface_w600k_r50.onnx              (~174MB) - ArcFace r50 (InsightFace buffalo_l): vector 512
    chiều, model mặc định. Giấy phép InsightFace: chỉ dùng phi thương mại / nghiên cứu.

Chạy: .venv\\Scripts\\python.exe scripts\\download_face_models.py
"""

import sys
import urllib.request
from pathlib import Path

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "arcface_w600k_r50.onnx": "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
}
DEST_DIR = Path(__file__).resolve().parent.parent / "models"
# File LFS chưa tải đúng chỉ là con trỏ vài trăm byte - nhỏ hơn mức này là tải hỏng
MIN_SIZE_BYTES = 100_000


def main() -> None:
    DEST_DIR.mkdir(exist_ok=True)
    for filename, url in MODELS.items():
        dest = DEST_DIR / filename
        if dest.is_file() and dest.stat().st_size >= MIN_SIZE_BYTES:
            print(f"Đã có sẵn: {dest}")
            continue
        print(f"Đang tải {url}")
        urllib.request.urlretrieve(url, dest)
        if dest.stat().st_size < MIN_SIZE_BYTES:
            raise SystemExit(f"File tải về quá nhỏ ({dest.stat().st_size} byte) - kiểm tra lại mạng/URL")
        print(f"Đã tải về: {dest}")


if __name__ == "__main__":
    main()
