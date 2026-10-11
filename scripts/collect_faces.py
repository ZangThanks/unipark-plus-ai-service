"""Thu ảnh khuôn mặt từ ESP32-CAM vào dataset/faces/<nguoi>/ để hiệu chỉnh ngưỡng so khớp.

Chỉ giữ khung hình có đúng 1 khuôn mặt đạt chất lượng (cùng tiêu chí với luồng thật), nên ảnh
thu được phản ánh đúng ánh sáng/góc máy/độ phân giải tại cổng.

Ví dụ (mỗi người ~20-30 ảnh, xoay đầu nhẹ, đổi biểu cảm, có/không đeo kính):
  .venv\\Scripts\\python.exe scripts\\collect_faces.py --url http://192.168.1.50/capture --person hiep
  .venv\\Scripts\\python.exe scripts\\collect_faces.py --url http://192.168.1.50/capture --person giang --count 30
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.face import FaceService, create_face_service  # noqa: E402

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def build_service() -> FaceService:
    return create_face_service(get_settings(), base_dir=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="URL chụp ảnh của ESP32-CAM, vd http://<ip>/capture")
    parser.add_argument("--person", required=True, help="Mã người (tên thư mục), vd hiep")
    parser.add_argument("--count", type=int, default=25, help="Số ảnh đạt cần thu (mặc định 25)")
    parser.add_argument("--interval", type=float, default=0.7, help="Giây giữa 2 lần chụp")
    args = parser.parse_args()

    service = build_service()
    out_dir = ROOT / "dataset" / "faces" / args.person
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = len(list(out_dir.glob("*.jpg")))
    target = saved + args.count
    print(f"Thu ảnh cho '{args.person}' -> {out_dir} (đang có {saved}, cần thêm {args.count})")

    while saved < target:
        try:
            with urllib.request.urlopen(args.url, timeout=8) as response:
                raw = response.read()
        except OSError as exc:
            print(f"  Không chụp được ảnh: {exc}")
            time.sleep(1.5)
            continue

        result = service.analyze(raw)
        if result.ok:
            saved += 1
            (out_dir / f"{args.person}_{saved:03d}.jpg").write_bytes(raw)
            print(f"  [{saved}/{target}] đạt - nét {result.sharpness:.0f}, sáng {result.brightness:.0f}")
        else:
            print(f"  bỏ qua: {result.reason}")
        time.sleep(args.interval)

    print("Xong. Thu thêm ít nhất 1 người khác rồi chạy scripts\\calibrate_face_threshold.py")


if __name__ == "__main__":
    main()
