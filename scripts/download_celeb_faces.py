"""Tải dataset khuôn mặt người nổi tiếng Việt Nam (fptudsc/face-celeb-vietnamese, 224 người,
~8.5k ảnh) về dataset/faces_celeb/<nguoi>/*.jpg để đo FAR/FRR của model khuôn mặt.

Dùng để HIỆU CHỈNH NGƯỠNG / so sánh model (scripts/calibrate_face_threshold.py --dataset-dir
dataset/faces_celeb), không train lại mạng. Ảnh ở đây là ảnh báo chí chất lượng cao - ngưỡng cuối
cùng vẫn nên kiểm lại bằng ảnh chụp từ chính ESP32-CAM ở cổng (scripts/collect_faces.py).

Chạy: .venv\\Scripts\\python.exe scripts\\download_celeb_faces.py
Cần: pip install pyarrow
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "fptudsc/face-celeb-vietnamese"

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def to_folder_name(label: str) -> str:
    # Tên thư mục ASCII để tránh lỗi đường dẫn có dấu trên Windows/OpenCV
    text = unicodedata.normalize("NFKD", label.replace("đ", "d").replace("Đ", "D"))
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "unknown"


def find_parquet() -> str:
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".parquet")]
    if not files:
        raise SystemExit(f"Không tìm thấy file parquet trong {REPO_ID}")
    return hf_hub_download(REPO_ID, files[0], repo_type="dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "dataset" / "faces_celeb"))
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet_path = find_parquet()
    print(f"Đã tải {parquet_path}")
    table = pq.read_table(parquet_path)
    print(f"{table.num_rows} ảnh, cột: {table.column_names}")

    out_dir = Path(args.out)
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    counts: dict[str, int] = {}
    for image, label in zip(images, labels):
        folder = to_folder_name(str(label))
        counts[folder] = counts.get(folder, 0) + 1
        person_dir = out_dir / folder
        person_dir.mkdir(parents=True, exist_ok=True)
        # Cột Image của HF lưu {"bytes": ..., "path": ...} - ghi thẳng bytes gốc, không nén lại
        suffix = Path(image.get("path") or "x.jpg").suffix.lower() or ".jpg"
        (person_dir / f"{counts[folder]:03d}{suffix}").write_bytes(image["bytes"])

    print(f"Xong: {len(counts)} người, {sum(counts.values())} ảnh -> {out_dir}")


if __name__ == "__main__":
    main()
